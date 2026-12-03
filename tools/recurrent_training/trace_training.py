"""Record a bounded set of real training steps without changing their schedule."""

import argparse
import json
import runpy
import sys
import time
from pathlib import Path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--run", nargs=argparse.REMAINDER, required=True)
    argv = sys.argv[1:] if argv is None else argv
    if "--run" in argv:
        split = argv.index("--run")
        args = parser.parse_args(argv[:split] + ["--run"])
        args.run = argv[split + 1 :]
        if not args.run:
            parser.error("--run requires a program")
    else:
        args = parser.parse_args(argv)
    return args


def main():
    args = parse_arguments()
    sys.path[:0] = [str(args.upstream / "src"), str(args.upstream / "tools")]
    import expert_peer
    from exl3_mlx import block, loop_sft

    args.output.parent.mkdir(parents=True, exist_ok=True)
    events = []
    active = False
    remaining = args.steps
    clock_offset = time.time() - time.perf_counter()

    def wrap(name, fn):
        def call(*a, **kw):
            if not active:
                return fn(*a, **kw)
            start, cpu = time.time_ns(), time.thread_time_ns()
            before = dict(expert_peer.CLIENT_TIME) if name == "expert_call" else None
            try:
                return fn(*a, **kw)
            finally:
                event = {
                    "name": name,
                    "start_ns": start,
                    "end_ns": time.time_ns(),
                    "cpu_ns": time.thread_time_ns() - cpu,
                }
                if name == "expert_call":
                    event.update(
                        layer=a[1],
                        kind=a[2],
                        meters={
                            k: v - before.get(k, 0)
                            for k, v in expert_peer.CLIENT_TIME.items()
                        },
                    )
                events.append(event)

        return call

    original_tick = block._tick

    def tick(name, start):
        end = original_tick(name, start)
        if active:
            events.append(
                {
                    "name": name,
                    "start_ns": int((start + clock_offset) * 1e9),
                    "end_ns": int((end + clock_offset) * 1e9),
                }
            )
        return end

    block._tick = tick
    for name in ("send", "receive", "gpu"):
        setattr(expert_peer, name, wrap("peer_" + name, getattr(expert_peer, name)))
    expert_peer.Peer.call = wrap("expert_call", expert_peer.Peer.call)
    original_step = loop_sft.LoopSFT.train_step

    def step(self):
        nonlocal active, remaining
        if remaining <= 0:
            return original_step(self)
        active = True
        events.clear()
        start = time.time_ns()
        with args.output.open("a") as log:
            log.write(
                json.dumps(
                    {"event": "step_begin", "step": self.step + 1, "time_ns": start}
                )
                + "\n"
            )
        try:
            result = original_step(self)
            with args.output.open("a") as log:
                log.write(
                    json.dumps(
                        {
                            "event": "step_trace",
                            "step": self.step,
                            "tokens": result["tokens"],
                            "start_ns": start,
                            "end_ns": time.time_ns(),
                            "intervals": events,
                        }
                    )
                    + "\n"
                )
            return result
        finally:
            active = False
            remaining -= 1

    loop_sft.LoopSFT.train_step = step
    sys.argv = args.run
    runpy.run_path(args.run[0], run_name="__main__")


if __name__ == "__main__":
    main()
