"""Length-delimited stage messages. Tensor data retains its checkpoint dtype."""

import json
import math
import socket
import struct
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np
from expert_peer import read_into

DTYPES = {
    str(dtype): dtype
    for dtype in (
        mx.bfloat16,
        mx.float32,
        mx.float16,
        mx.uint8,
        mx.uint16,
        mx.int16,
        mx.int32,
        mx.uint32,
        mx.int64,
        mx.bool_,
    )
}
HOST_DTYPES = {
    name: np.dtype("uint16" if dtype == mx.bfloat16 else name.split(".")[-1])
    for name, dtype in DTYPES.items()
}


def encode_message(meta, tensors):
    arrays = []
    descriptors = []
    for key, value in tensors.items():
        x = value if isinstance(value, mx.array) else mx.array(value)
        name = str(x.dtype)
        host = np.ascontiguousarray(
            np.asarray(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x)
        )
        descriptors.append((key, name, list(x.shape)))
        arrays.append(host)
    header = json.dumps([meta, descriptors], separators=(",", ":")).encode()
    return struct.pack("!I", len(header)) + header, arrays


def send_host(sock, message):
    header, arrays = message
    sock.sendall(header)
    for a in arrays:
        if a.size:
            sock.sendall(memoryview(a).cast("B"))


def receive_host(sock):
    prefix = bytearray(4)
    read_into(sock, prefix)
    (length,) = struct.unpack("!I", prefix)
    if length > 256 * 1024:
        raise ValueError("Oversized stage message header")
    header = bytearray(length)
    read_into(sock, header)
    meta, descriptors = json.loads(header)
    tensors = {}
    total = 0
    for key, name, shape in descriptors:
        if (
            key in tensors
            or len(shape) > 5
            or any(type(k) is not int or k < 0 for k in shape)
        ):
            raise ValueError("Invalid stage tensor descriptor")
        dtype = HOST_DTYPES[name]
        total += math.prod(shape) * dtype.itemsize
        if total > 2 << 30:
            raise ValueError("Oversized stage payload")
        a = np.empty(shape, dtype=dtype)
        if a.size:
            read_into(sock, a)
        tensors[key] = (name, a)
    return meta, tensors


def decode_message(message):
    meta, tensors = message
    return meta, {
        key: mx.array(a).view(DTYPES[name]) for key, (name, a) in tensors.items()
    }


def send_message(sock, meta, tensors):
    send_host(sock, encode_message(meta, tensors))


def receive_message(sock):
    return decode_message(receive_host(sock))


class Pending:
    """Materialize the received tensors on the trainer's MLX stream."""

    def __init__(self, future):
        self.future = future
        self.decoded = None

    def done(self):
        return self.decoded is not None or self.future.done()

    def result(self):
        if self.decoded is None:
            self.decoded = decode_message(self.future.result())
            self.future = None
        return self.decoded


class Connection:
    """One ordered request stream, owned by the coordinator's network thread."""

    def __init__(self, address, port):
        deadline = time.monotonic() + 600
        while True:
            try:
                self.sock = socket.create_connection((address, port), timeout=15)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)
        self.sock.settimeout(1200)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        self.reset_meters()

    def reset_meters(self):
        self.meters = defaultdict(
            lambda: {"calls": 0, "bytes": 0, "upper_s": 0.0, "roundtrip_s": 0.0}
        )

    def submit(self, executor, op, tensors=None, **metadata):
        # MLX primitives and their lazy views belong to the creating thread.
        # Only CPU buffers cross into the socket executor.
        packet = encode_message(dict(op=op, **metadata), tensors or {})
        return Pending(executor.submit(self.exchange, op, packet))

    def call(self, op, tensors=None, **metadata):
        packet = encode_message(dict(op=op, **metadata), tensors or {})
        return decode_message(self.exchange(op, packet))

    def exchange(self, op, packet):
        begin = time.monotonic()
        send_host(self.sock, packet)
        meta, tensors = receive_host(self.sock)
        if "error" in meta:
            raise RuntimeError(meta["error"])
        bucket = self.meters[op]
        bucket["calls"] += 1
        bucket["bytes"] += sum(a.nbytes for a in packet[1]) + sum(
            a.nbytes for _, a in tensors.values()
        )
        bucket["upper_s"] += meta.get("stage_s", 0.0)
        segments = bucket.setdefault("segments_s", {})
        for k, v in meta.get("segments_s", {}).items():
            segments[k] = segments.get(k, 0.0) + v
        totals = bucket.setdefault("expert_tiles", {})
        for width, counts in meta.get("expert_tiles", {}).items():
            prior = totals.setdefault(width, [0, 0, 0])
            for i, count in enumerate(counts):
                prior[i] += count
        bucket["roundtrip_s"] += time.monotonic() - begin
        return meta, tensors
