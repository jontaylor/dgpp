"""Train the frozen-stem control and recurrent arms over two resident layer stages."""

import argparse
import copy
import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np
from pipeline_transport import Connection, receive_message, send_message


def serve(args, records, signature):
    from exl3_mlx import block
    from expert_activation_tape import tile_delta, tile_snapshot
    from pipeline_stage import UpperStage, configure_banks

    configure_banks(range(args.split_layer, 40), args.bank_address)
    stage = UpperStage(
        args.pack,
        args.rows,
        records[0],
        args.side_tokens,
        args.split_layer,
        args.ffn_side_tokens,
        args.expert_tape_tokens,
        args.expert_tile_rows,
    )
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.address, args.port))
        listener.listen(1)
        print("Upper stage ready", flush=True)
        while True:
            sock, addr = listener.accept()
            with sock:
                if addr[0] != args.peer:
                    continue
                sock.settimeout(1200)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    hello, values = receive_message(sock)
                    if hello != {"op": "hello", "signature": signature} or values:
                        raise ValueError("Campaign identity mismatch")
                    send_message(sock, {"signature": signature}, {})
                    while True:
                        meta, values = receive_message(sock)
                        if meta["op"] == "close":
                            send_message(sock, {}, {})
                            break
                        begin = time.monotonic()
                        before = dict(block.PROF)
                        tiles_before = tile_snapshot()
                        response, out = stage.execute(meta, values)
                        response["segments_s"] = {
                            k: v - before.get(k, 0.0)
                            for k, v in block.PROF.items()
                            if v != before.get(k, 0.0)
                        }
                        response["expert_tiles"] = tile_delta(tiles_before)
                        response["stage_s"] = time.monotonic() - begin
                        send_message(sock, response, out)
                        del values, out
                except (EOFError, ConnectionError):
                    pass
                except (
                    ArithmeticError,
                    KeyError,
                    TypeError,
                    ValueError,
                    RuntimeError,
                    OSError,
                ) as exc:
                    traceback.print_exc()
                    try:
                        send_message(sock, {"error": str(exc)}, {})
                    except OSError:
                        pass
                finally:
                    stage.adapters.clear()
                    stage.frozen.clear()
                    mx.clear_cache()


class LowerStage:
    def __init__(
        self,
        model,
        conn,
        side_tokens,
        split_layer,
        ffn_side_tokens,
        expert_tape_tokens,
        tile_rows,
    ):
        self.split_layer = split_layer
        self.model, self.conn = model, conn
        self.side_tokens = side_tokens
        self.ffn_side_tokens = ffn_side_tokens
        self.expert_tape_tokens = expert_tape_tokens
        self.tile_rows = tile_rows
        self.network = ThreadPoolExecutor(1)

    def anchor(self, row, scale):
        from pipeline_stage import forward

        m = self.model
        n = len(row["input_ids"]) - 1
        h, pre, state = m.load_row(row["entry"], n)
        h, pre, _ = forward(
            m.weights, range(21, 24), h, pre, state, {}, scale, tile_rows=self.tile_rows
        )
        return h, pre, state

    def prepare(
        self, row, scale, validation=False, stock_output=False, return_stock=True
    ):
        from pipeline_stage import forward

        m = self.model
        h, pre, state = self.anchor(row, scale)
        anchor = (h, pre, dict(state, selected=list(state["selected"])))
        h, pre, _ = forward(
            m.weights,
            range(24, self.split_layer),
            h,
            pre,
            state,
            {},
            scale,
            tile_rows=self.tile_rows,
        )
        tensors = {k: v[0] for k, v in state.items()}
        future = self.conn.submit(
            self.network,
            "frozen",
            dict(tensors, h=h, pre=pre),
            row=row["number"],
            validation=validation,
            stock_output=stock_output,
            return_stock=return_stock,
        )
        return anchor, future

    def train_forward(self, trainer, row, frozen, arm):
        from exl3_mlx import loop
        from pipeline_stage import forward

        m = trainer.m
        (anchor, pre, state), stock_future = frozen
        stock = None if m.control else stock_future.result()[1]["stock_h"]
        h = (
            anchor
            if m.control
            else loop.entry_forward(
                anchor,
                stock,
                m.loop["entry"][1],
                zero=m._zero[1],
                delta_rms_match=m.spec.delta_rms_match,
            )
        )
        state = dict(state, selected=list(state["selected"]))
        h, pre, tape = forward(
            m.weights,
            range(24, self.split_layer),
            h,
            pre,
            state,
            m.loop["core_lora"],
            trainer.cfg.scale,
            keep=True,
            retain_side=len(row["input_ids"]) - 1 <= self.side_tokens,
            retain_ffn=len(row["input_ids"]) - 1 <= self.ffn_side_tokens,
            retain_experts=len(row["input_ids"]) - 1 <= self.expert_tape_tokens,
            tile_rows=self.tile_rows,
        )
        arrays = {"h": h, "pre": pre, "selected": state["selected"][0]}
        upper = self.conn.submit(
            self.network, "train", arrays, row=row["number"], arm=arm
        )
        return row, anchor, stock, state, tape, upper

    def finish(self, trainer, work):
        from exl3_mlx import loop
        from pipeline_stage import backward, unpack_sites

        _row, anchor, stock, state, tape, upper = work
        reply, values = upper.result()
        routes = {
            n: np.asarray(store["idx"][0]).astype(np.int16)
            for n, _, _, _, store, _ in tape
        }
        for name in list(values):
            if name.startswith("route/"):
                routes[int(name.split("/")[1])] = np.asarray(values.pop(name)).astype(
                    np.int16
                )
        dh, _, lower = backward(tape, values.pop("dh"), values.pop("dp"), state)
        combined = lower | unpack_sites(values)
        grad = {
            "entry": {},
            "lora": {},
            "core": {n: g for n, g in combined.items() if n < 36},
            "coda": {n: g for n, g in combined.items() if n >= 36},
        }
        if not trainer.m.control:
            _, _, entry = loop.entry_vjp(
                anchor,
                stock,
                trainer.m.loop["entry"][1],
                dh,
                delta_rms_match=trainer.m.spec.delta_rms_match,
            )
            grad["entry"][1] = entry
        return reply["metrics"], {
            "loop_grads": trainer.m._loop_grads_np(grad),
            "route_idx": routes,
            "route_flips_recompute": 0,
        }

    def upload(self, m, arm):
        from pipeline_stage import pack_sites

        adapters = {
            n: g for n, g in m.loop["core_lora"].items() if n >= self.split_layer
        } | m.loop["coda_lora"]
        self.conn.submit(
            self.network, "weights", pack_sites(adapters), arm=arm
        ).result()

    def predict(self, m, rows, scale):
        from exl3_mlx import loop
        from pipeline_stage import forward

        self.upload(m, "validation")
        result = []
        for row in rows:
            if m.control:
                anchor, anchor_pre, anchor_state = self.anchor(row, scale)
                self.conn.call(
                    "context",
                    {k: v[0] for k, v in anchor_state.items()},
                    row=row["number"],
                )
            else:
                (anchor, anchor_pre, anchor_state), future = self.prepare(
                    row, scale, validation=True, stock_output=m.passes == 1
                )
                stock = future.result()[1]["stock_h"]
            data = {}
            if m.control or m.passes > 1:
                if m.control and m.passes == 2:
                    initial_state = dict(
                        anchor_state, selected=list(anchor_state["selected"])
                    )
                    h, pre, _ = forward(
                        m.weights,
                        range(24, self.split_layer),
                        anchor,
                        anchor_pre,
                        initial_state,
                        m.loop["core_lora"],
                        scale,
                        tile_rows=self.tile_rows,
                    )
                    _, mid = self.conn.call(
                        "mid",
                        {"h": h, "pre": pre, "selected": initial_state["selected"][0]},
                        row=row["number"],
                        arm="validation",
                    )
                    stock = mid["stock_h"]
                h = (
                    anchor
                    if m.passes == 1
                    else loop.entry_forward(
                        anchor,
                        stock,
                        m.loop["entry"][1],
                        zero=m._zero[1],
                        delta_rms_match=m.spec.delta_rms_match,
                    )
                )
                h, pre, _ = forward(
                    m.weights,
                    range(24, self.split_layer),
                    h,
                    anchor_pre,
                    anchor_state,
                    m.loop["core_lora"],
                    scale,
                    tile_rows=self.tile_rows,
                )
                data = {"h": h, "pre": pre, "selected": anchor_state["selected"][0]}
            _, out = self.conn.call(
                "predict", data, arm="validation", row=row["number"]
            )
            result.append(np.asarray(out["lp"]))
            self.conn.call("release")
        return result


@contextmanager
def prepared_step(trainer, results):
    """Reuse upstream row order, FP32 reduction, clipping, Adam and checkpoint schema."""
    m = trainer.m
    old_head, old_grads = trainer._head, m.rows_grads_fn
    trainer._head = lambda rows, metrics: metrics

    def deliver(rows, lora, scale, metrics, *, teacher, force_carry):
        if len(rows) != 1 or force_carry:
            raise ValueError("Unexpected optimizer microbatch")
        metric, info = results.pop(rows[0]["number"])
        metrics.append(metric)
        return [({}, info)]

    m.rows_grads_fn = deliver
    try:
        yield
        if results:
            raise ValueError("Optimizer omitted a prepared row")
    finally:
        m.rows_grads_fn, trainer._head = old_grads, old_head


def log_record(out, record):
    rec = dict(record, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    line = json.dumps(rec, default=float)
    with (out / "log.jsonl").open("a") as log:
        log.write(line + "\n")
    print(out.name, line, flush=True)


@contextmanager
def training_session(args, records, signature):
    from exl3_mlx import loop, loop_sft, stqtrain
    from loop_sft_train import load_rows
    from pipeline_stage import configure_banks, load_lower_model
    from stream_entries import install

    configure_banks(range(20, args.split_layer), args.bank_address)
    prefetch_rows = install(args.rows, args.entries, prefetch=True)
    rows, missing = load_rows([args.rows], stqtrain.index_entries(args.entries))
    if missing:
        raise ValueError(f"{missing} frozen entries missing")
    for i, row in enumerate(rows):
        row["number"] = i
    count = records[0]["args"]["val_rows"]
    val, sup = rows[:count], rows[count:]
    spec = loop.LoopSpec.from_json(records[0]["spec"])
    base = load_lower_model(args.pack, spec, args.split_layer)
    conn = Connection(args.address, args.port)
    response, _ = conn.call("hello", signature=signature)
    if response.get("signature") != signature:
        raise ValueError("Wrong stage identity")
    stage = LowerStage(
        base,
        conn,
        args.side_tokens,
        args.split_layer,
        args.ffn_side_tokens,
        args.expert_tape_tokens,
        args.expert_tile_rows,
    )
    try:
        arms = {}
        for name, record, checkpoint in zip(("one", "two"), records, args.resume):
            out = args.out / name
            out.mkdir(parents=True, exist_ok=True)
            m = copy.copy(base)
            m.keep_ffn_side = m.keep_attn_side = False
            m.stop_id, m.eos_id = record["args"]["stop_id"], record["args"]["eos_id"]
            saved_spec, params = loop.load_loop(checkpoint / "loop")
            if saved_spec != spec:
                raise ValueError("Resumed adapter layout differs from the campaign")
            m.set_loop(params)
            trainer = loop_sft.LoopSFT(
                m,
                sup,
                [],
                loop_sft.SFTConfig(**record["cfg"]),
                out,
                log=lambda r, d=out: log_record(d, r),
            )
            del params
            trainer.load(checkpoint)
            if trainer.step > args.until:
                raise ValueError("End step precedes checkpoint")
            m.logprobs_batched = lambda rows, lora, scale, model=m: stage.predict(
                model, rows, scale
            )
            trainer.log(
                {
                    "event": "resume",
                    "step": trainer.step,
                    "checkpoint": str(checkpoint),
                    "signature": signature,
                    "side_tokens": args.side_tokens,
                    "ffn_side_tokens": args.ffn_side_tokens,
                    "expert_tape_tokens": args.expert_tape_tokens,
                    "expert_tile_rows": args.expert_tile_rows,
                    "split_layer": args.split_layer,
                    "overlap_tokens": args.overlap_tokens,
                }
            )
            arms[name] = trainer
        yield arms, stage, val, prefetch_rows
    finally:
        stage.network.shutdown(wait=True)
        try:
            conn.call("close")
        finally:
            conn.sock.close()


def save_checkpoint(trainer):
    actual = trainer.out
    dest = actual / "ckpt" / f"step-{trainer.step:06d}"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=actual) as staging:
        try:
            trainer.out = Path(staging)
            staged = trainer.save()
        finally:
            trainer.out = actual
        staged.rename(dest)
    trainer.log({"event": "ckpt", "step": trainer.step, "dir": str(dest)})
    return dest


def export_milestone(upstream, trainer, checkpoint):
    final = trainer.out / f"export-{trainer.step}"
    if trainer.step in (32, 128, 300, 617) and not (final / "loop.json").is_file():
        with tempfile.TemporaryDirectory(prefix=".export-", dir=trainer.out) as staging:
            exported = Path(staging) / "adapter"
            subprocess.run(
                [
                    sys.executable,
                    str(upstream / "tools/loop_export_sushi.py"),
                    str(checkpoint),
                    "--out",
                    str(exported),
                ],
                check=True,
            )
            exported.rename(final)


def validate(trainer, rows):
    from loop_sft_train import val_record

    trainer.log(
        val_record(
            trainer.m,
            rows,
            [1, 2],
            trainer.cfg.scale,
            trainer.cfg.pass_tokens,
            trainer.cfg.control,
            trainer.step,
        )
    )


def train(args, arms, stage, val, prefetch_rows):
    request = [False]

    def checkpoint(signum, frame):
        request[0] = True

    old = signal.signal(signal.SIGUSR1, checkpoint)
    try:
        for trainer, checkpoint_path in zip(arms.values(), args.resume):
            export_milestone(args.upstream, trainer, checkpoint_path)
            if trainer.step % 32 == 0:
                logs = {
                    trainer.out / "log.jsonl",
                    checkpoint_path.parent.parent / "log.jsonl",
                }
                measurements = (
                    json.loads(line)
                    for log in logs
                    if log.exists()
                    for line in log.read_text().splitlines()
                    if line.strip()
                )
                if not any(
                    e.get("event") == "val" and e.get("step") == trainer.step
                    for e in measurements
                ):
                    validate(trainer, val)
        run_steps(args, arms, stage, val, prefetch_rows, request)
    finally:
        signal.signal(signal.SIGUSR1, old)


def process_rows(stage, active, rows, token_budget, results):
    pending = deque()
    outstanding = 0
    frozen = []
    scale = next(iter(active.values())).cfg.scale

    def finish_oldest():
        nonlocal outstanding
        arm, work, tokens = pending.popleft()
        results[arm][work[0]["number"]] = stage.finish(active[arm], work)
        outstanding -= tokens

    def issue(arm, row, initial):
        nonlocal outstanding
        tokens = len(row["input_ids"]) - 1
        while pending and outstanding + tokens > token_budget:
            finish_oldest()
        work = stage.train_forward(active[arm], row, initial, arm)
        pending.append((arm, work, tokens))
        outstanding += tokens

    for row in rows:
        initial = stage.prepare(row, scale, return_stock="two" in active)
        frozen.append((row, initial))
        # The control does not consume the frozen upper-core result. Feed its
        # adapted work immediately while the teacher runs on the other GPU.
        if "one" in active:
            issue("one", row, initial)
    if "two" in active:
        for row, initial in frozen:
            while pending and not initial[1].done() and pending[0][1][-1].done():
                finish_oldest()
            issue("two", row, initial)
    while pending:
        finish_oldest()
    if "two" not in active:
        for _, initial in frozen:
            initial[1].result()


def run_steps(args, arms, stage, val, prefetch_rows, checkpoint_request):
    from exl3_mlx import block
    from expert_activation_tape import tile_delta, tile_snapshot

    conn = stage.conn
    while min(tr.step for tr in arms.values()) < args.until:
        start = time.monotonic()
        before = dict(block.PROF)
        tiles_before = tile_snapshot()
        conn.reset_meters()
        step = min(tr.step for tr in arms.values())
        active = {a: tr for a, tr in arms.items() if tr.step == step}
        plans = {
            a: [group[0] for group, depth in tr.plan(step)] for a, tr in active.items()
        }
        planned = next(iter(plans.values()))
        if any(
            [r["number"] for r in other] != [r["number"] for r in planned]
            for other in plans.values()
        ):
            raise ValueError("Paired arms requested different rows")
        prefetch_rows(planned)
        planning = next(iter(active.values()))
        if step + 1 < planning.cfg.steps:
            for upcoming, _ in planning.plan(step + 1):
                prefetch_rows(upcoming)
        results = defaultdict(dict)
        for name, tr in active.items():
            stage.upload(tr.m, name)
        # Bound live lower-stage tapes on long rows. Short rows pipeline across the two GPUs.
        chunks = (
            [planned]
            if sum(len(r["input_ids"]) - 1 for r in planned) <= args.overlap_tokens
            else [[r] for r in planned]
        )
        for chunk in chunks:
            process_rows(stage, active, chunk, args.overlap_tokens, results)
            stage.conn.call("release")
        updates = {}
        for name, tr in active.items():
            with prepared_step(tr, results[name]):
                rec = tr.train_step()
            updates[name] = rec
        optimizer_seconds = time.monotonic() - start
        measured = {k: dict(v) for k, v in conn.meters.items()}
        requested = checkpoint_request[0]
        checkpoint_request[0] = False
        for name, tr in active.items():
            rec = updates[name]
            rec["apply_s"] = rec.pop("t_step_s")
            tr.log(dict(rec, paired_optimizer_s=optimizer_seconds))
            if tr.step % 32 == 0 or tr.step in (300, args.until) or requested:
                checkpoint = save_checkpoint(tr)
                export_milestone(args.upstream, tr, checkpoint)
            if tr.step % 32 == 0:
                validate(tr, val)
        print(
            json.dumps(
                {
                    "event": "pipeline_step",
                    "step": step + 1,
                    "arms": list(active),
                    "tokens": sum(len(r["input_ids"]) - 1 for r in planned),
                    "optimizer_s": optimizer_seconds,
                    "upper_stage": measured,
                    "lower_expert_tiles": tile_delta(tiles_before),
                    "lower_segments_s": {
                        k: v - before.get(k, 0.0)
                        for k, v in block.PROF.items()
                        if v != before.get(k, 0.0)
                    },
                    "elapsed": time.monotonic() - start,
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["upper", "coordinator"])
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs=2, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--peer")
    parser.add_argument("--port", type=int, default=31865)
    parser.add_argument(
        "--bank-address",
        help="Use the existing local expert service during qualification",
    )
    parser.add_argument(
        "--split-layer",
        type=int,
        choices=range(25, 36),
        default=30,
        help="First recurrent-core layer on the upper stage",
    )
    parser.add_argument("--side-tokens", type=int, default=0)
    parser.add_argument(
        "--expert-tile-rows",
        type=int,
        choices=(1, 2, 4, 8, 16),
        default=1,
        help="Maximum token slots per routed expert matrix tile",
    )
    parser.add_argument(
        "--expert-tape-tokens",
        type=int,
        default=0,
        help="Retain routed gate/up outputs through this row length",
    )
    parser.add_argument(
        "--ffn-side-tokens",
        type=int,
        default=0,
        help="Retain only FFN-side inputs through this row length",
    )
    parser.add_argument("--overlap-tokens", type=int, default=2048)
    parser.add_argument("--entries", type=Path)
    parser.add_argument("--resume", nargs=2, type=Path)
    parser.add_argument("--until", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.bank_address and (args.expert_tape_tokens or args.expert_tile_rows > 1):
        parser.error("Expert activation tapes require resident local banks")
    sys.path[:0] = [
        str(args.upstream.resolve() / "src"),
        str(args.upstream.resolve() / "tools"),
    ]
    from pipeline_stage import load_run

    records, signature = load_run(args.pack, args.rows, args.manifest, args.split_layer)
    mx.set_cache_limit(1 << 30)
    if args.role == "upper":
        if not args.peer:
            parser.error("upper needs --peer")
        serve(args, records, signature)
    else:
        if not all((args.entries, args.resume, args.until, args.out)):
            parser.error("coordinator needs --entries, --resume, --until and --out")
        with training_session(args, records, signature) as session:
            train(args, *session)


if __name__ == "__main__":
    main()
