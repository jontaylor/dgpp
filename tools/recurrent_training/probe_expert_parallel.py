"""Measure a matched layer replay against a two-rank whole-expert split."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import diagnostic_tensors as tensors
from expert_parallel import ExpertParallelBank, load_bank, slot_plan
from expert_peer import Peer, ResidentSelection, binding
from spark_trainer import mapped_tensor


def timed(run, repeat):
    result = []
    for _ in range(repeat):
        start = time.perf_counter()
        y, dx, dw = run()
        mx.eval(*y, *dx, *dw)
        result.append(time.perf_counter() - start)
    return (y, dx, dw), result


def load_inputs(path):
    args, kwargs = tensors.load(path)
    slots, xs, ws, cots, lora = args
    if slots is not None or lora is not None:
        raise ValueError("Expected a captured frozen QMM expert call")
    indices = kwargs["idxs"]
    mx.eval(*xs, *indices, *ws, *cots)
    return xs, indices, ws, cots


def operation(bank, xs, indices, ws, cots, limit):
    y = bank.forward(xs, indices, ws, limit)
    dx, dw = bank.backward(xs, indices, ws, cots, limit)
    return y, dx, dw


def metric(a, b):
    a, b = np.asarray(a), np.asarray(b)
    delta = a.astype(np.float64) - b
    base = np.linalg.norm(a.astype(np.float64))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite expert outputs")
    return dict(bitwise_equal=a.tobytes() == b.tobytes(),
                max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta) / max(base, 1e-30)))


def synthetic(qmm, group):
    """Check collective order, padding, masked slots and an idle rank."""
    rng = np.random.default_rng(12345)
    width = 2048
    def random(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    tris = [(*mx.quantize(random((4, width, width)), group_size=32, bits=4, mode="mxfp4"), None)
            for _ in range(3)]
    stock = qmm.QMMExpertBank(*tris, "mxfp4")
    rank = group.rank()
    local = [tuple(mx.contiguous(t[rank::2]) if t is not None else None for t in tri) for tri in tris]
    split = ExpertParallelBank(qmm.QMMExpertBank(*local, "mxfp4"), group)
    for routes in ([[0, 1], [0, 2], [3, -1]], [[0, 2], [0, -1], [2, 0]]):
        x, cot = random((3, width)), random((3, width))
        inputs = [x], [mx.array(routes)], [mx.full((3, 2), 0.5)], [cot], 10.0
        reference, _ = timed(lambda: operation(stock, *inputs), 1)
        candidate, _ = timed(lambda: operation(split, *inputs), 1)
        values = [metric(a[0], b[0]) for a, b in zip(reference, candidate, strict=True)]
        if not (values[0]["bitwise_equal"] and values[2]["bitwise_equal"]
                and values[1]["relative_l2"] <= 0.003):
            raise ValueError((routes, values))
    print(f"Rank {rank} passed two-rank synthetic forward/backward", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--capture", type=Path, action="append")
    p.add_argument("--output", type=Path)
    p.add_argument("--layer", type=int, default=39)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--collective-only", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--peer", help="Optional running stock bank address (measured from rank 1)")
    p.add_argument("--peer-port", type=int, default=31855)
    a = p.parse_args()

    group = mx.distributed.init(backend="nccl", strict=True)
    rank = group.rank()
    if group.size() != 2:
        raise ValueError("Expected two ranks")
    check = mx.distributed.all_gather(mx.array([rank], dtype=mx.bfloat16), group=group)
    if list(np.asarray(check.astype(mx.float32))) != [0, 1]:
        raise ValueError("Unexpected rank order from NCCL all_gather")
    if a.collective_only:
        print(f"Rank {rank} passed BF16 all-gather", flush=True)
        return

    if not a.upstream or (not a.synthetic and (a.repeat < 2 or not (a.pack and a.capture and a.output))):
        p.error("Layer replay requires upstream, pack, at least one capture, output and repeat >= 2")
    sys.path.insert(0, str(a.upstream.resolve() / "src"))
    from exl3_mlx import qmm_moe as qmm
    if a.synthetic:
        synthetic(qmm, group)
        return
    qmm._SafetensorIndex.read_raw = mapped_tensor
    index = qmm._SafetensorIndex(a.pack)
    cfg = json.loads((a.pack / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    count, limit = cfg["n_routed_experts"], cfg["swiglu_limit"]
    mx.set_cache_limit(1 << 30)
    split = ExpertParallelBank(load_bank(qmm, index, a.layer, count, rank), group)
    stock = (ResidentSelection(load_bank(qmm, index, a.layer, count), qmm.QMMExpertBank)
             if rank == 0 else None)
    identity = binding(index)
    index._dgpp_maps.clear()
    peer = Peer(a.peer, a.peer_port, identity) if a.peer and rank == 1 else None

    def synchronize():
        mx.eval(mx.distributed.all_sum(mx.array([1]), group=group))

    report = {"rank": rank, "layer": a.layer, "binding": identity, "captures": []}
    for path in a.capture:
        xs, indices, ws, cots = load_inputs(path)
        counts = [slot_plan(split.bank, idx[s], rank).rank_rows for idx in indices for s in split._slices(idx)]
        record = dict(capture=path.parent.name + "/" + path.name, tokens=sum(map(len, xs)),
                      capture_sha256=hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest(),
                      slots_by_rank=counts)
        synchronize()
        if stock is not None:
            ref = lambda: operation(stock, xs, indices, ws, cots, limit)
            reference, record["stock_seconds"] = timed(ref, a.repeat)
            repeat, _ = timed(ref, 1)
            record["stock_repeat"] = [metric(x[0], y[0]) for x, y in zip(reference, repeat, strict=True)]
        synchronize()
        if peer is not None:
            def remote():
                y = peer.call(a.layer, "forward", xs, indices, ws, limit)
                dx, dw = peer.call(a.layer, "backward", xs, indices, ws, limit, cots)
                return y, dx, dw
            _, record["peer_seconds"] = timed(remote, a.repeat)
        synchronize()
        candidate, record["split_seconds"] = timed(
            lambda: operation(split, xs, indices, ws, cots, limit), a.repeat,
        )
        # Both ranks consume the same reconstructed projections and reduction.
        record["split_outputs"] = tensors.snapshot(candidate, {})
        if stock is not None:
            record["split_vs_stock"] = [metric(x[0], y[0]) for x, y in zip(reference, candidate, strict=True)]
        report["captures"].append(record)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        synchronize()


if __name__ == "__main__":
    main()
