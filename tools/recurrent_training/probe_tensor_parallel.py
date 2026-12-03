"""Two-rank CUDA smoke test for the end-to-end TP2 trainer primitives."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from tensor_parallel import ColumnLinear, TP2, grouped_attention_forward, install_attention

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upstream", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str((args.upstream / "src").resolve()))
from exl3_mlx import qmm_moe, sparse

tp = TP2(mx.distributed.init(backend="nccl", strict=True))
weights = mx.arange(64).reshape(8, 8).astype(mx.bfloat16)
x = mx.arange(16).reshape(2, 8).astype(mx.bfloat16)
for head in (False, True):
    projection = ColumnLinear(tp, mx.contiguous(weights[tp.owned(8)]), weights.shape,
                              qmm_moe._ShapeProxy, head=head,
                              stock_backward=weights if head else None)
    def ref(value):
        if head:
            return (value @ weights.T).astype(mx.float32)
        return value.astype(mx.float32) @ weights.T.astype(mx.float32)
    cot = mx.ones((2, 8))
    for dtype, function in ((mx.float32, projection.f32), (mx.bfloat16, projection)):
        (a,), (da,) = mx.vjp(lambda v: ref(v).astype(dtype), [x], [cot.astype(dtype)])
        (b,), (db,) = mx.vjp(function, [x], [cot.astype(dtype)])
        assert np.array_equal(np.asarray(a.astype(mx.float32)), np.asarray(b.astype(mx.float32)))
        assert np.array_equal(np.asarray(da.astype(mx.float32)), np.asarray(db.astype(mx.float32)))
proxy = SimpleNamespace()
install_attention(tp, proxy, SimpleNamespace(), sparse)
rng = np.random.default_rng(19)
q = mx.array(rng.standard_normal((35, 4, 16), dtype=np.float32)).astype(mx.bfloat16)
window = mx.array(rng.standard_normal((35, 16), dtype=np.float32)).astype(mx.bfloat16)
keys = window
selected = mx.broadcast_to(mx.arange(8)[None], (35, 8))
sink = mx.zeros((4,))
args = q, window, keys, selected, sink, 8
a, b = sparse.core_forward(*args), proxy.core_forward(*args)
assert np.array_equal(np.asarray(a.astype(mx.float32)), np.asarray(b.astype(mx.float32)))
for indices in (selected, selected[:, :0]):
    local_args = q[:, tp.owned(4)], window, keys, indices, sink[tp.owned(4)], 8, 16
    expected = sparse.core_forward(*local_args).view(mx.uint16)
    for group_size in (2, 4):
        actual = grouped_attention_forward(sparse, *local_args, group_size)
        assert bool(mx.array_equal(expected, actual.view(mx.uint16)))
for need_compressed in (False, True):
    da = sparse.core_backward(a, *args, need_compressed=need_compressed)
    db = proxy.core_backward(a, *args, need_compressed=need_compressed)
    for left, right in zip(da, db, strict=True):
        u, v = [np.asarray(t.astype(mx.float32)) for t in (left, right)]
        assert np.array_equal(u, v)
tp.verify({"attention_output": np.asarray(b.astype(mx.float32))}, "synthetic ranks")
print(f"Rank {tp.rank}: dense, vocabulary and attention TP VJPs passed.", flush=True)
