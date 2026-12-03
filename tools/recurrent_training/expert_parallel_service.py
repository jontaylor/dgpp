"""Serve split expert banks through the existing trainer's peer protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time

import mlx.core as mx

from expert_parallel import ExpertParallelBank, load_bank
from expert_peer import binding, gpu, receive, send, send_arrays
from spark_trainer import mapped_tensor


def listen(address, port):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((address, port))
    listener.listen()
    return listener


def configure(connection, timeout=None):
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    connection.settimeout(timeout)


def execute(banks, request, arrays):
    layer, kind, rows = (request[k] for k in ("layer", "kind", "n"))
    if (layer not in banks or kind not in ("forward", "backward") or not 0 < rows <= 32
            or len(arrays) != rows * (3 + (kind == "backward"))):
        raise ValueError("Invalid expert request")
    values = gpu(arrays)
    bank = banks[layer]
    xs, ids, ws = values[:rows], values[rows:2 * rows], values[2 * rows:3 * rows]
    limit = request["limit"]
    if kind == "forward":
        out = bank.forward(xs, ids, ws, limit)
    else:
        dx, dw = bank.backward(xs, ids, ws, values[3 * rows:], limit)
        out = dx + dw
    mx.eval(*out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--addresses", nargs=2, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--worker-port", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    a = parser.parse_args()
    sys.path.insert(0, str(a.upstream.resolve() / "src"))
    from exl3_mlx import qmm_moe as qmm

    qmm._SafetensorIndex.read_raw = mapped_tensor
    index = qmm._SafetensorIndex(a.pack)
    cfg = json.loads((a.pack / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    layers = sorted(set(a.layers))
    if len(layers) != len(a.layers) or any(not 0 <= layer < cfg["num_hidden_layers"] for layer in layers):
        parser.error("Layers must be unique and within the model")
    identity = binding(index)
    hello = {"binding": identity, "layers": layers}

    def initialize():
        group = mx.distributed.init(backend="nccl", strict=True)
        if group.size() != 2:
            raise ValueError("Expected a two-rank NCCL world")
        rank = group.rank()
        mx.set_cache_limit(1 << 30)
        banks = {}
        for layer in layers:
            shard = load_bank(qmm, index, layer, cfg["n_routed_experts"], rank)
            banks[layer] = ExpertParallelBank(shard, group)
            index._dgpp_maps.clear()
            print(f"Rank {rank} loaded layer {layer}", flush=True)
        mx.eval(mx.distributed.all_sum(mx.array([1]), group=group))
        return rank, banks

    if int(os.environ["MLX_RANK"]) == 1:
        with listen(a.addresses[1], a.worker_port) as server:
            rank, banks = initialize()
            connection, remote = server.accept()
            with connection:
                if remote[0] != a.addresses[0]:
                    raise ValueError("Unexpected expert coordinator address")
                configure(connection)
                peer_hello, arrays = receive(connection)
                if arrays or peer_hello != hello or rank != 1:
                    raise ValueError("Split peer has a different binding or layer list")
                send(connection, hello, [])
                a.ready.write_text(json.dumps(hello) + "\n")
                while True:
                    request, arrays = receive(connection)
                    execute(banks, request, arrays)
                    send(connection, {"ok": True}, [])
        return

    with ThreadPoolExecutor(max_workers=1) as executor:
        rank, banks = executor.submit(initialize).result()
        if rank != 0:
            raise ValueError("Expected coordinator on rank zero")
        with socket.create_connection((a.addresses[1], a.worker_port), timeout=15,
                                      source_address=(a.addresses[0], 0)) as worker:
            configure(worker, timeout=180)
            send(worker, hello, [])
            if receive(worker) != (hello, []):
                raise ValueError("Split worker has a different binding or layer list")

            def run(request, arrays, queued):
                start = time.perf_counter()
                try:
                    send_arrays(worker, request, arrays)
                    out = execute(banks, request, arrays)
                    if receive(worker) != ({"ok": True}, []):
                        raise RuntimeError("Split worker did not complete")
                except Exception as exc:
                    # A failed collective leaves the world unsafe for further use.
                    print(f"Split expert service failed: {exc!r}", flush=True)
                    os._exit(1)
                return {"ok": True, "queue_s": start - queued,
                        "compute_s": time.perf_counter() - start}, out

            def client(connection):
                with connection:
                    configure(connection)
                    try:
                        request, arrays = receive(connection)
                        if arrays or request != {"binding": identity}:
                            return
                        send(connection, hello, [])
                        while True:
                            request, arrays = receive(connection)
                            result, out = executor.submit(run, request, arrays, time.perf_counter()).result()
                            send(connection, result, out)
                    except (EOFError, ConnectionResetError, BrokenPipeError):
                        return
                    except Exception as exc:
                        print(f"Split expert client failed: {exc!r}", flush=True)

            with listen(a.addresses[0], a.port) as server:
                a.ready.write_text(json.dumps(hello) + "\n")
                while True:
                    connection, remote = server.accept()
                    if remote[0] not in a.addresses:
                        connection.close()
                        continue
                    threading.Thread(target=client, args=(connection,), daemon=True).start()


if __name__ == "__main__":
    main()
