#!/usr/bin/env python3
"""Pack each rank's Engram payload and scales into SSD blocks, losslessly.

Each file starts with one 4 KiB header. Each following block holds as
many complete [payload, scales] rows as fit. Each selected n-gram range
starts at a block boundary. The loader verifies the header against the
local checkpoint shard and its validated hash ranges.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import tempfile

BLOCK = 4096
MAGIC = b"DGENPK01"
BATCH_BLOCKS = 4096


def read_exact(source, size, offset):
    data = os.pread(source, size, offset)
    if len(data) != size:
        raise OSError(f"short Engram read at offset {offset}")
    return data


def identity(status):
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def geometry(source, name, expected_rows):
    header_size, = struct.unpack("<Q", read_exact(source, 8, 0))
    if not 0 < header_size <= 100_000_000:
        raise ValueError("invalid Safetensors header size")
    header = json.loads(read_exact(source, header_size, 8))
    payload, scales = (header[name + suffix] for suffix in ("weight", "scale"))
    pb = payload["shape"][1]
    sb = scales["shape"][1]
    if (payload["dtype"], pb, scales["dtype"], sb) not in {
        ("U8", 128, "F8_E8M0", 8),
        ("F8_E4M3", 256, "F8_E8M0", 8),
    }:
        raise ValueError(f"unsupported Engram row encoding for {name}")
    size = os.fstat(source).st_size
    begins = []
    for tensor, width in ((payload, pb), (scales, sb)):
        start, end = tensor["data_offsets"]
        if (tensor["shape"] != [expected_rows, width] or end - start != expected_rows * width
                or not 0 <= start < end <= size - 8 - header_size):
            raise ValueError(f"invalid tensor bounds for {name}")
        begins.append(8 + header_size + start)
    return (*begins, pb, sb)


def pack_layer(source_path, name, rows, ranges, output_path):
    with source_path.open("rb") as source_file:
        source = source_file.fileno()
        original = identity(os.fstat(source))
        payload, scales, pb, sb = geometry(source, name, rows)
        per_block = BLOCK // (pb + sb)
        total_blocks = 1 + sum((count + per_block - 1) // per_block for _, count in ranges)
        header = struct.pack(
            "<8s11Q", MAGIC, *original, payload, scales, rows, pb, sb, len(ranges)
        )
        header += b"".join(struct.pack("<2Q", first, count) for first, count in ranges)
        header = header.ljust(BLOCK, b"\0")
        if output_path.is_file():
            with output_path.open("rb") as existing:
                if existing.read(BLOCK) == header and os.fstat(existing.fileno()).st_size == total_blocks * BLOCK:
                    return
            raise FileExistsError(f"packed Engram image already exists with different metadata: {output_path}")
        if shutil.disk_usage(output_path.parent).free < total_blocks * BLOCK:
            raise OSError(f"{output_path.parent} lacks space for {total_blocks * BLOCK} packed bytes")
        fd, temporary = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
        try:
            with os.fdopen(fd, "wb", buffering=0) as output:
                if output.write(header) != BLOCK:
                    raise OSError("short Engram header write")
                for first, count in ranges:
                    for start in range(first, first + count, per_block * BATCH_BLOCKS):
                        valid = min(per_block * BATCH_BLOCKS, first + count - start)
                        blocks = (valid + per_block - 1) // per_block
                        packed = memoryview(bytearray(blocks * BLOCK))
                        parts = []
                        for offset, width in ((payload, pb), (scales, sb)):
                            position, length = offset + start * width, valid * width
                            parts.append(memoryview(read_exact(source, length, position)))
                            os.posix_fadvise(source, position, length, os.POSIX_FADV_DONTNEED)
                        payload_rows, scale_rows = parts
                        position = 0
                        for row in range(valid):
                            packed[position:position + pb] = payload_rows[row * pb:(row + 1) * pb]
                            packed[position + pb:position + pb + sb] = scale_rows[row * sb:(row + 1) * sb]
                            position += pb + sb
                            if (row + 1) % per_block == 0:
                                position += BLOCK % (pb + sb)
                        if output.write(packed) != blocks * BLOCK:
                            raise OSError("short Engram block write")
                if identity(os.fstat(source)) != original or identity(source_path.stat()) != original:
                    raise OSError(f"Engram source changed during packing: {source_path}")
                os.fsync(output.fileno())
            # Publish a complete image without replacing a concurrent producer's file.
            os.link(temporary, output_path)
        finally:
            Path(temporary).unlink()
        print(f"{output_path} {total_blocks * BLOCK} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="checkpoint snapshot holding the Engram tensors")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sidecar", type=Path, help="Engram hash sidecar, defaulting to the source snapshot")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world", type=int, required=True)
    args = parser.parse_args()
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    sidecar = json.loads((args.sidecar or args.source / "dgpp_engram_tables.json").read_text())
    index = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    heads = sidecar["n_heads"]
    if not 0 <= args.rank < args.world or heads % args.world:
        parser.error("rank/world must partition the Engram heads evenly")
    local = heads // args.world
    first_head = args.rank * local
    last_head = first_head + local - 1
    args.output.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(sidecar["layer_ids"]):
        name = f"layers.{layer}.engram.embed."
        if index[name + "weight"] != index[name + "scale"]:
            raise ValueError(f"{name} payload and scales must be in the same shard")
        rows = sidecar["num_embeddings"][i]
        ranges = []
        for primes, offsets in zip(sidecar["primes"][i], sidecar["offsets"][i], strict=True):
            first = offsets[first_head]
            end = offsets[last_head] + primes[last_head]
            if not (ranges[-1][0] + ranges[-1][1] if ranges else 0) <= first < end <= rows:
                raise ValueError(f"{name} has invalid rank-local row ranges")
            ranges.append((first, end - first))
        if not 0 < len(ranges) <= (BLOCK - 96) // 16:
            raise ValueError(f"{name} has too many rank-local row ranges")
        output = args.output / f"layer{layer}-r{args.rank}-w{args.world}.engram"
        pack_layer(args.source / index[name + "weight"], name, rows, ranges, output)


if __name__ == "__main__":
    main()
