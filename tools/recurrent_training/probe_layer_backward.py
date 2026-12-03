"""Capture and replay one backward call before permitting any optimizer update.

Run the original trainer through --run, or replay --capture with its same pack.
The probe executes sequentially and writes full input and operation snapshots.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import diagnostic_tensors as tensors


def provenance(upstream):
    files = {}
    for path in sorted((upstream / "src").rglob("*.py")):
        files[str(path.relative_to(upstream))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "upstream_files": files,
        "argv": sys.argv,
        "packages": {},
        "pid": os.getpid(),
    }
    for name in ("mlx", "mlx-cuda-13", "numpy", "safetensors"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    for name, cmd in (
        ("upstream_git", ["git", "-C", str(upstream), "rev-parse", "HEAD"]),
        (
            "gpu",
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
        ),
    ):
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        result[name] = p.stdout.strip() if p.returncode == 0 else None
    import mlx.core as mx

    binary = Path(mx.__file__)
    with binary.open("rb") as handle:
        result["mlx_core_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    for flag in ("--resume", "--pack", "--rows"):
        if flag in sys.argv:
            value = Path(sys.argv[sys.argv.index(flag) + 1])
            targets = (
                [value]
                if value.is_file()
                else [
                    value / name
                    for name in (
                        "state.json",
                        "loop/loop_config.json",
                        "config.json",
                        "model.safetensors.index.json",
                    )
                ]
            )
            result[flag] = {}
            for path in targets:
                if path.is_file():
                    with path.open("rb") as handle:
                        result[flag][str(path)] = hashlib.file_digest(
                            handle, "sha256"
                        ).hexdigest()
    return result


def execute(layer, args, kwargs, out):
    import mlx.core as mx
    from exl3_mlx import block

    out.mkdir(parents=True, exist_ok=True)
    bound = dict(
        zip(("hs", "pres", "lora", "state", "store", "d_out", "d_pre_out"), args)
    )
    bound.update(kwargs)
    bound.setdefault("per_row", False)
    saved = tensors.save(out / "inputs", bound)
    (out / "layer.json").write_text(
        json.dumps(
            {
                "layer": layer.W.layer,
                "scale": layer.scale,
                "query_chunk": layer.qc,
                "token_chunk": layer.tc,
                "expert_chunk": layer.ec,
                "deterministic": layer.deterministic,
            },
            indent=2,
        )
    )
    raw_backward = block.Layer.backward
    reports = {}
    original_outputs = None
    original_store = tensors.save(out / "original-store", bound["store"])

    for variant in ("reference", "repeat", "ffn", "attention", "both"):
        values = tensors.load(out / "inputs")
        if tensors.snapshot(values, {}) != saved[0]:
            raise ValueError("Reloaded backward inputs differ")
        values["store"].pop("ffn_side", None)
        values["store"].pop("attn_side", None)
        test_layer = block.Layer(
            layer.W,
            layer.scale,
            query_chunk=layer.qc,
            token_chunk=layer.tc,
            expert_chunk=layer.ec,
            deterministic=layer.deterministic,
            keep_ffn_side=variant in ("ffn", "both"),
            keep_attn_side=variant in ("attention", "both"),
        )
        forward_check = None
        if variant in ("ffn", "attention", "both"):
            state = dict(values["state"], selected=list(values["store"]["sel"]))
            _, _, retained = test_layer.forward(
                values["hs"],
                values["pres"],
                values["lora"],
                state,
                select=False,
                taped_idx=values["store"]["idx"],
            )
            forward_check = tensors.compare(
                original_store, tensors.save(out / (variant + "-store"), retained)
            )
            # Only add the retained intermediates. Original routes, weights,
            # MoE output and layer selection still feed the backward call.
            for key in ("ffn_side", "attn_side"):
                if key in retained:
                    values["store"][key] = retained[key]
        counts = defaultdict(int)
        trace = []
        originals = {}

        def wrap(name, fn, counts=counts, variant=variant, trace=trace):
            def traced(*a, **kw):
                idx = counts[name]
                counts[name] += 1
                prefix = out / variant / (name + "-" + str(idx))
                tensors.save(str(prefix) + "-inputs", (a, kw))
                start = time.monotonic()
                result = fn(*a, **kw)
                tensors.save(str(prefix) + "-outputs", result)
                trace.append(
                    {"op": name, "index": idx, "seconds": time.monotonic() - start}
                )
                return result

            return traced

        # Capture the primitive boundaries where BF16 values may first change.
        # These functions have tensor/scalar inputs; W-bearing helpers are
        # captured at their tensor-only VJP and expert-backward boundaries.
        for name in ("core_backward",):
            originals[name] = getattr(block, name)
            setattr(block, name, wrap(name, originals[name]))
        original_vjp = test_layer._chunked_vjp

        def traced_vjp(
            fn, prim, cots, param_idx=(), original_vjp=original_vjp, wrap=wrap
        ):
            names = [
                n
                for n in fn.__code__.co_names
                if n in ("A1", "A2", "F1", "F2", "shared_expert", "gate_weights")
            ]
            name = "vjp_" + "_".join(names)
            return wrap(name, lambda p, c: original_vjp(fn, p, c, param_idx))(
                prim, cots
            )

        test_layer._chunked_vjp = traced_vjp
        expert = test_layer._moe_backward
        test_layer._moe_backward = wrap("moe_backward", expert)
        try:
            result = raw_backward(test_layer, **values)
            outputs = tensors.save(out / (variant + "-outputs"), result)
            if original_outputs is None:
                original_outputs = outputs
            reports[variant] = {
                "outputs": tensors.compare(original_outputs, outputs),
                "forward_store": forward_check,
                "trace": trace,
            }
            (out / "report.json").write_text(json.dumps(reports, indent=2))
            print(
                json.dumps(
                    {"event": "backward_probe", "variant": variant, "output": str(out)}
                ),
                flush=True,
            )
        finally:
            for name, fn in originals.items():
                setattr(block, name, fn)
        del values, result
        mx.clear_cache()
    return reports


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=39)
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Selected-layer backwards to finish before capturing",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", nargs=argparse.REMAINDER)
    mode.add_argument("--capture", type=Path)
    parser.add_argument("--pack", type=Path)
    argv = sys.argv[1:] if argv is None else argv
    if "--run" in argv:
        split = argv.index("--run")
        args = parser.parse_args(argv[:split] + ["--run"])
        args.run = argv[split + 1 :]
        if not args.run:
            parser.error("--run requires a program")
    else:
        args = parser.parse_args(argv)
    if args.capture and args.pack is None:
        parser.error("--capture requires --pack")
    return args


def main():
    args = parse_arguments()
    upstream = args.upstream.resolve()
    sys.path[:0] = [str(upstream / "src"), str(upstream / "tools")]
    from exl3_mlx import block

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "environment.json").write_text(
        json.dumps(provenance(upstream), indent=2)
    )
    if args.capture:
        from expert_peer import ResidentSelection
        from spark_trainer import install

        q = install(upstream, {args.layer})
        config = json.loads((args.pack / "config.json").read_text())
        config = config.get("text_config", config)
        index = q._SafetensorIndex(args.pack)
        weights = q.MXFP4LayerWeights(index, args.layer, config)
        weights.qmm_bank = ResidentSelection(weights.qmm_bank, q.QMMExpertBank)
        settings = json.loads((args.capture / "layer.json").read_text())
        if settings.pop("layer") != args.layer:
            raise ValueError("Captured layer differs")
        layer = block.Layer(weights, **settings)
        execute(layer, (), tensors.load(args.capture / "inputs"), args.output)
        return
    original = block.Layer.backward
    skipped = 0
    from exl3_mlx import loop

    original_head = loop.head_ce_kl

    def head(model, *a, **kw):
        selected = skipped == args.skip
        if selected:
            tensors.save(args.output / "head-inputs", (a, kw))
        result = original_head(model, *a, **kw)
        if selected:
            tensors.save(args.output / "head-outputs", result)
        return result

    loop.head_ce_kl = head

    def capture(self, *a, **kw):
        nonlocal skipped
        if self.W.layer != args.layer:
            return original(self, *a, **kw)
        if skipped < args.skip:
            skipped += 1
            return original(self, *a, **kw)
        block.Layer.backward = original
        execute(self, a, kw, args.output)
        # This diagnostic owns a private replay. No optimizer step is applied.
        raise SystemExit(0)

    block.Layer.backward = capture
    sys.argv = args.run
    runpy.run_path(args.run[0], run_name="__main__")
    raise RuntimeError("Trainer ended without reaching the selected backward layer")


if __name__ == "__main__":
    main()
