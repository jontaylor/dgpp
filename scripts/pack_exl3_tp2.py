"""Build one rank-local DeepSeek EXL3 TP2 snapshot for GPU-addressable SSD weights."""
import argparse
from array import array
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import time

import numpy as np


EXPERT = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.trellis$")


def pack_shard(source, dest, rank):
    with source.open("rb") as src, dest.with_suffix(".partial").open("wb") as dst:
        header_size, = struct.unpack("<Q", src.read(8))
        tensors = json.loads(src.read(header_size))
        metadata = tensors.pop("__metadata__", None)
        records = sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0])
        new = {}
        offset = 0
        for name, tensor in sorted(records, key=lambda item: not bool(EXPERT.fullmatch(item[0]))):
            match = EXPERT.fullmatch(name)
            start, end = tensor["data_offsets"]
            size = end - start
            shape = tensor["shape"]
            if match:
                k, n, lanes = shape
                expected = (144, 320) if match[3] == "w2" else (320, 144)
                if (k, n) != expected or tensor["dtype"] != "I16" or size != 2 * math.prod(shape):
                    raise ValueError(f"unexpected expert geometry for {name}")
                shape = [n, k // 2, lanes] if match[3] == "w2" else [n // 2, k, lanes]
                size //= 2
            new[name] = dict(tensor, shape=shape, data_offsets=[offset, offset + size])
            offset += size
        if metadata is not None:
            new["__metadata__"] = metadata
        header = json.dumps(new, separators=(",", ":")).encode()
        alignment = 65536
        header = header.ljust(math.ceil((len(header) + 8) / alignment) * alignment - 8, b" ")
        dst.write(struct.pack("<Q", len(header)))
        dst.write(header)
        data_start = 8 + len(header)
        for name, tensor in records:
            match = EXPERT.fullmatch(name)
            start, end = tensor["data_offsets"]
            src.seek(8 + header_size + start)
            dst.seek(data_start + new[name]["data_offsets"][0])
            if match:
                raw = src.read(end - start)
                tile = np.frombuffer(raw, dtype="<i2").reshape(tensor["shape"])
                if match[3] == "w2":
                    tile = tile[rank * 72:(rank + 1) * 72, :, :]
                else:
                    tile = tile[:, rank * 72:(rank + 1) * 72, :]
                dst.write(tile.transpose(1, 0, 2).copy(order="C"))
            else:
                remaining = end - start
                while remaining:
                    block = src.read(min(16 << 20, remaining))
                    if not block:
                        raise EOFError(name)
                    dst.write(block)
                    remaining -= len(block)
        dst.flush()
        os.fsync(dst.fileno())
        if os.fstat(dst.fileno()).st_size != data_start + offset:
            raise ValueError("incomplete output")
        os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.posix_fadvise(dst.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    os.replace(dest.with_suffix(".partial"), dest)


def pack_index(source, dest):
    index = "model.safetensors.index.json"
    data = json.loads((source / index).read_text())
    total = 0
    for name in set(data["weight_map"].values()):
        with (dest / name).open("rb") as shard:
            header_size, = struct.unpack("<Q", shard.read(8))
            total += os.fstat(shard.fileno()).st_size - 8 - header_size
    data.setdefault("metadata", {})["total_size"] = total
    (dest / index).write_text(json.dumps(data))


def write_placement(source, dest, trace, budget):
    cfg = json.loads((source / "config.json").read_text())["text_config"]
    expert_count = cfg["n_routed_experts"]
    layers = cfg["num_hidden_layers"]
    shard_weights = 3 * cfg["hidden_size"] * (cfg["moe_intermediate_size"] // 2)
    bits = json.loads((source / "exl3_k_map.json").read_text())["routed"]
    costs = [shard_weights * bits[str(layer)] // 8 for layer in range(layers)]
    touches = Counter()
    with trace.open("rb") as f:
        magic, version, _, count = struct.unpack("<4Q", f.read(32))
        if magic != 0x31444e414d454744 or version != 1:
            raise ValueError("unrecognized DGPP demand trace")
        descriptors = list(struct.iter_unpack("<6Q", f.read(count * 48)))
        while header := f.read(24):
            _, routes, _ = struct.unpack("<3Q", header)
            ids = array("Q")
            ids.fromfile(f, routes)
            for slot in set(ids):
                draft, layer, expert = descriptors[slot][:3]
                if draft:
                    continue
                if layer >= layers or expert >= expert_count:
                    raise ValueError("trace geometry does not match checkpoint")
                touches[layer * expert_count + expert] += 1
    if not touches:
        raise ValueError("trace contains no target expert selections")
    usage = 0
    selected = []
    for expert in sorted(range(layers * expert_count),
                         key=lambda i: -touches[i] / costs[i // expert_count]):
        cost = costs[expert // expert_count]
        if usage + cost <= budget:
            selected.append(expert)
            usage += cost
    tmp = dest / ".placement.tmp"
    tmp.write_text(json.dumps({"resident": sorted(selected)}))
    os.replace(tmp, dest / "dgpp_exl3_resident.json")
    print(f"resident {len(selected)} experts, {usage / 2**30:.3f} GiB of codes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("--wait", action="store_true", help="consume completed shards as a download progresses")
    parser.add_argument("--routes", type=Path, help="DGPP expert demand trace used to choose resident experts")
    parser.add_argument("--resident-gib", type=float, help="per-rank capacity for resident target trellises")
    args = parser.parse_args()
    if (args.routes is None) != (args.resident_gib is None):
        parser.error("provide both --routes and --resident-gib")
    if args.resident_gib is not None and (not math.isfinite(args.resident_gib) or args.resident_gib < 0):
        parser.error("--resident-gib must be finite and nonnegative")
    root, dest = args.source, args.dest
    dest.mkdir(parents=True, exist_ok=True)
    marker = {"version": 1, "world": 2, "rank": args.rank, "source": root.name}
    identity = dest / ".packing.json"
    if identity.exists():
        if json.loads(identity.read_text()) != marker:
            raise ValueError("destination belongs to another snapshot or rank")
    elif any(dest.iterdir()):
        raise ValueError("destination must be empty")
    else:
        identity.write_text(json.dumps(marker))
    index = "model.safetensors.index.json"
    shards = set(json.loads((root / index).read_text())["weight_map"].values())
    remaining = {name for name in shards if not (dest / name).is_file()}
    while remaining:
        ready = sorted(name for name in remaining if (root / name).is_file())
        if not ready:
            if not args.wait:
                raise FileNotFoundError(min(remaining))
            time.sleep(10)
        for name in ready:
            pack_shard(root / name, dest / name, args.rank)
            remaining.remove(name)
            print(f"{name} ready, {len(remaining)} remain", flush=True)
    for name in ("config.json", "quantization_config.json", "exl3_k_map.json",
                 "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copyfile(root / name, dest / name)
    if (root / "encoding").is_dir():
        shutil.copytree(root / "encoding", dest / "encoding", dirs_exist_ok=True)
    pack_index(root, dest)
    if args.routes is not None:
        write_placement(root, dest, args.routes, int(args.resident_gib * 2**30))
    tmp = dest / ".complete.tmp"
    tmp.write_text(json.dumps(marker))
    os.replace(tmp, dest / "dgpp_exl3_image.json")


if __name__ == "__main__":
    main()
