"""Portable, bit-preserving snapshots of nested MLX diagnostic inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np


def snapshot(value, arrays, path="root"):
    if isinstance(value, dict):
        return {
            "dict": [
                [k, snapshot(v, arrays, path + "/" + str(k))] for k, v in value.items()
            ]
        }
    if isinstance(value, (tuple, list)):
        return {
            type(value).__name__: [
                snapshot(v, arrays, path + "/" + str(i)) for i, v in enumerate(value)
            ]
        }
    if value is None or isinstance(value, (str, bool, int, float)):
        return {"scalar": value}
    if isinstance(value, np.generic):
        return {"scalar": value.item()}
    dtype = str(value.dtype)
    if dtype == "mlx.core.bfloat16":
        import mlx.core as mx

        host = np.array(value.view(mx.uint16), copy=True)
    else:
        host = np.array(value, copy=True)
    if host.dtype.hasobject:
        raise TypeError(f"Unsupported diagnostic tensor at {path}")
    arrays[path] = host
    return {
        "array": path,
        "dtype": dtype,
        "sha256": hashlib.sha256(host.tobytes()).hexdigest(),
    }


def save(path, value):
    path = Path(path)
    arrays = {}
    tree = snapshot(value, arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(tree, indent=2))
    return tree, arrays


def restore(tree, arrays):
    import mlx.core as mx

    if "dict" in tree:
        return {k: restore(v, arrays) for k, v in tree["dict"]}
    if "tuple" in tree:
        return tuple(restore(v, arrays) for v in tree["tuple"])
    if "list" in tree:
        return [restore(v, arrays) for v in tree["list"]]
    if "scalar" in tree:
        return tree["scalar"]
    host = arrays[tree["array"]]
    if hashlib.sha256(host.tobytes()).hexdigest() != tree["sha256"]:
        raise ValueError(f"Diagnostic tensor changed: {tree['array']}")
    if tree["dtype"].startswith("mlx.core."):
        return mx.array(host).view(getattr(mx, tree["dtype"].split(".")[-1]))
    return host.copy()


def load(path):
    path = Path(path)
    tree = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as arrays:
        return restore(tree, arrays)


def flatten(tree, arrays):
    values = {}

    def visit(node):
        if "array" in node:
            data = arrays[node["array"]]
            if node["dtype"] == "mlx.core.bfloat16":
                data = (data.astype(np.uint32) << 16).view(np.float32)
            values[node["array"]] = data
        for key in ("tuple", "list"):
            for child in node.get(key, []):
                visit(child)
        for _, child in node.get("dict", []):
            visit(child)

    visit(tree)
    return values


def compare(left, right):
    from compare_gradient_receipts import metrics

    a, b = flatten(*left), flatten(*right)
    shared = a.keys() & b.keys()
    result = {}
    for key in sorted(shared):
        if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
            result[key] = {"layout_differs": True}
        else:
            result[key] = metrics({key: a[key]}, {key: b[key]})
    return {
        "tensors": result,
        "only_reference": sorted(a.keys() - b.keys()),
        "only_candidate": sorted(b.keys() - a.keys()),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Snapshot path without extension")
    parser.add_argument("candidate", type=Path, help="Snapshot path without extension")
    args = parser.parse_args()

    def read(path):
        tree = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as arrays:
            values = dict(arrays)
        return tree, values

    print(json.dumps(compare(read(args.reference), read(args.candidate)), indent=2))


if __name__ == "__main__":
    main()
