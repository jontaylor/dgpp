"""Replay the pinned trainer's CPU Adam update from saved per-row gradients."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.numpy import load_file


def metrics(reference, candidate):
    total = error = 0.0
    maximum = 0.0
    changed = count = 0
    bitwise_equal = True
    for key, original in reference.items():
        other = candidate[key]
        if original.shape != other.shape or original.dtype != other.dtype:
            raise ValueError(f"Tensor layout differs for {key}")
        if not np.isfinite(original).all() or not np.isfinite(other).all():
            raise ValueError(f"Nonfinite tensor {key}")
        bitwise_equal &= original.tobytes() == other.tobytes()
        a, b = original.astype(np.float64), other.astype(np.float64)
        delta = b - a
        total += float(np.sum(a * a))
        error += float(np.sum(delta * delta))
        maximum = max(maximum, float(np.max(np.abs(delta), initial=0)))
        changed += int(np.count_nonzero(original != other))
        count += original.size
    return {
        "bitwise_equal": bitwise_equal,
        "reference_l2": math.sqrt(total),
        "error_l2": math.sqrt(error),
        "relative_l2": math.sqrt(error / total) if total else None,
        "max_absolute": maximum,
        "changed": changed,
        "elements": count,
    }


def source_functions(path, names, namespace):
    """Execute the exact pure NumPy functions without importing the GPU runtime."""
    source = path.read_text()
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f"Missing optimizer function in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102 - replay user-supplied trainer code
    return hashlib.sha256(source.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--rows",
        nargs="+",
        required=True,
        help="Receipt filenames in optimizer accumulation order",
    )
    parser.add_argument(
        "--verify-updated",
        type=Path,
        help="Saved reference post-update loop.safetensors",
    )
    args = parser.parse_args()
    state = json.loads((args.checkpoint / "state.json").read_text())
    cfg = SimpleNamespace(**state["cfg"])
    if cfg.freeze_lora_steps or len(args.rows) != cfg.rows_per_step:
        raise ValueError("Probe requires unfrozen LoRA and all rows in the update")
    opt_path = args.checkpoint / "optimizer.safetensors"
    with opt_path.open("rb") as handle:
        if (
            hashlib.file_digest(handle, "sha256").hexdigest()
            != state["optimizer_sha256"]
        ):
            raise ValueError("Optimizer digest differs")
    params = load_file(args.checkpoint / "loop/loop.safetensors")
    tensors = load_file(opt_path)
    namespace = {"np": np, "math": math}
    loop_path = args.upstream / "src/exl3_mlx/loop.py"
    sft_path = args.upstream / "src/exl3_mlx/loop_sft.py"
    hashes = {
        str(loop_path): source_functions(
            loop_path,
            ["clip_and_adam_groups", "cosine_lr", "is_loop_key", "is_gate_key"],
            namespace,
        )
    }
    namespace["LP"] = SimpleNamespace(**namespace)
    hashes[str(sft_path)] = source_functions(
        sft_path, ["param_group_of", "lr_groups"], namespace
    )
    multiplier = namespace["cosine_lr"](
        state["step"], cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio
    )
    lr_of, wd_of = namespace["lr_groups"](cfg, multiplier, multiplier)

    def update(directory):
        accumulated = None
        for filename in args.rows:
            with np.load(directory / filename) as receipt:
                grads = {k: receipt[k] for k in params}
            accumulated = (
                grads
                if accumulated is None
                else {k: (accumulated[k] + grads[k]).astype(np.float32) for k in params}
            )
        opt = {
            "t": state["adam_t"],
            "m": {k: tensors["m." + k].copy() for k in params},
            "v": {k: tensors["v." + k].copy() for k in params},
        }
        new, _, stats = namespace["clip_and_adam_groups"](
            params,
            accumulated,
            cfg.rows_per_step,
            opt,
            lr_of=lr_of,
            group_of=namespace["param_group_of"],
            wd_of=wd_of,
            clip=cfg.clip,
        )
        return accumulated, new, stats

    reference, ref_new, ref_stats = update(args.reference)
    candidate, cand_new, cand_stats = update(args.candidate)
    if args.verify_updated:
        recorded = load_file(args.verify_updated)
        if set(recorded) != set(ref_new) or any(
            not np.array_equal(ref_new[k], recorded[k]) for k in ref_new
        ):
            raise ValueError("CPU replay does not reproduce saved reference update")
    groups = {}
    for group in ("entry", "core", "coda"):
        keys = [k for k in params if k.startswith("loop." + group + ".")]
        select = lambda values, keys=keys: {k: values[k] for k in keys}
        ref_delta = {k: ref_new[k] - params[k] for k in keys}
        cand_delta = {k: cand_new[k] - params[k] for k in keys}
        groups[group] = {
            "gradients": metrics(select(reference), select(candidate)),
            "updates": metrics(ref_delta, cand_delta),
            "resulting_parameters": metrics(select(ref_new), select(cand_new)),
        }
    print(
        json.dumps(
            {
                "groups": groups,
                "reference_optimizer": ref_stats,
                "candidate_optimizer": cand_stats,
                "source_sha256": hashes,
                "saved_update_verified": bool(args.verify_updated),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
