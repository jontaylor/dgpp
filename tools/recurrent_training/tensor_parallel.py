"""Lockstep TP2 for the pinned MLX DeepSeek-V4.1 MXFP4 adapter trainer.

Both ranks run the same trainer, including the manual layer backward and the
CPU optimizer. Dense projections use output shards, sparse attention uses
head shards, and routed experts use whole-expert shards. Residual streams and
small adapter parameters are replicated at the boundaries.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import os

import mlx.core as mx
import numpy as np

from expert_parallel import ExpertParallelBank, load_bank
from expert_peer import binding
from spark_trainer import mapped_tensor


@dataclass
class TP2:
    group: object

    def __post_init__(self):
        if self.group.size() != 2:
            raise ValueError("TP2 requires two NCCL ranks")
        self.rank = self.group.rank()
        self.operations = {}
        self.sequence = 0
        self.trace = os.environ.get("DGPP_TP2_TRACE") == "1"

    def owned(self, size):
        if size % 2:
            raise ValueError(f"Cannot equally shard a dimension of {size}")
        half = size // 2
        return slice(self.rank * half, (self.rank + 1) * half)

    def tick(self, name):
        self.operations[name] = self.operations.get(name, 0) + 1

    def collective(self, name, value, function):
        self.tick(name)
        self.sequence += 1
        if self.trace:
            print(f"TP2 collective {self.sequence} {name} {value.shape} {value.dtype}", flush=True)
        result = function(value, group=self.group)
        # The forward and manual VJP build separate lazy graphs. Enqueue
        # collectives in program order, including those on independent edges.
        mx.eval(result)
        return result

    def gather(self, value, axis):
        lanes = mx.contiguous(mx.moveaxis(value, axis, 0))
        result = self.collective("gather", lanes, mx.distributed.all_gather)
        return mx.moveaxis(result, 0, axis)

    def sum(self, value):
        return self.collective("sum", mx.contiguous(value), mx.distributed.all_sum)

    def verify(self, arrays, description):
        """Reject divergent replicated state before taking another optimizer step."""
        digest = hashlib.sha256()
        for key, value in sorted(arrays.items()):
            digest.update(key.encode() + b"\0")
            digest.update(np.ascontiguousarray(value))
        local = np.frombuffer(digest.digest(), dtype=np.uint8).astype(np.int32)
        merged = np.asarray(self.gather(mx.array(local), 0)).reshape(2, -1)
        if not np.array_equal(merged[0], merged[1]):
            raise RuntimeError(f"TP2 ranks disagree on {description}")


class ColumnLinear:
    """Frozen output shard with a replicated input and replicated result."""

    def __init__(self, tp, weights, shape, shape_proxy, *, head=False):
        self.w = weights
        self.m = shape_proxy((shape[1], shape[0]))
        owned = tp.owned(shape[0])

        def define_projection(round_output):
            @mx.custom_function
            def project(x):
                tp.tick("head" if head else "dense")
                if head:
                    local = x.astype(mx.bfloat16) @ self.w.T
                else:
                    local = x.astype(mx.float32) @ self.w.astype(mx.float32).T
                # Round before gathering when the consumer expects BF16.
                # This preserves the cast and avoids transmitting FP32.
                if round_output:
                    return tp.gather(local.astype(x.dtype), -1)
                return tp.gather(local, -1).astype(mx.float32)

            @project.vjp
            def backward(x, cotangent, _output):
                # Both ranks receive the same cotangent of the gathered output.
                # Each rank contributes only its own transpose matmul to dX.
                local = cotangent[..., owned]
                if head:
                    local = local.astype(mx.bfloat16)
                dx = local.astype(mx.float32) @ self.w.astype(mx.float32)
                value = tp.sum(dx)
                if head:
                    value = value.astype(mx.bfloat16)
                return value.astype(x.dtype)
            return project

        self.f32 = define_projection(round_output=False)
        self.rounded = define_projection(round_output=True)

    def __call__(self, x):
        return self.rounded(x)


def install_linears(tp, qmm, block):
    original_read = qmm._SafetensorIndex.read_linear
    shape_proxy = qmm._ShapeProxy

    def read(index, name, block=(32, 32)):
        # The upstream constructor first splits its stacked wo_a rows into
        # output groups. Shard each of those groups below.
        if name.endswith(".attn.wo_a"):
            return original_read(index, name, block)
        w_key, s_key = f"{name}.weight", f"{name}.scale"
        raw, dtype = index.read_raw(w_key)
        owned = tp.owned(raw.shape[0])
        if index.has(s_key):
            if dtype != "F8_E4M3" or owned.stop % block[0]:
                raise ValueError(f"Unsupported FP8 projection shard for {name}")
            scales, _ = index.read_raw(s_key)
            selection = slice(owned.start // block[0], owned.stop // block[0])
            local = qmm.dequant_block_fp8(raw[owned], scales[selection], block=block, dtype=mx.bfloat16)
        elif dtype == "BF16":
            local = mx.array(raw[owned]).view(mx.bfloat16)
        else:
            local = mx.array(raw[owned].astype(np.float32)).astype(mx.bfloat16)
        return ColumnLinear(tp, local, raw.shape, shape_proxy)

    qmm._SafetensorIndex.read_linear = read
    original_init = qmm.MXFP4LayerWeights.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        groups = []
        for original in self.wo_a:
            weight = original.w
            owned = tp.owned(weight.shape[0])
            # Materialize ownership, rather than holding a view of the full matrix.
            local = mx.array(np.array(weight.view(mx.uint16)[owned])).view(mx.bfloat16)
            groups.append(ColumnLinear(tp, local, weight.shape, shape_proxy))
        self.wo_a = groups
        mx.eval(*(part.w for part in groups))

    qmm.MXFP4LayerWeights.__init__ = initialize
    original_lora = block.lora_apply

    def lora_apply(base, x, a, b, scale):
        if isinstance(base, ColumnLinear) and block.LORA_ROUND[0] == "sushi":
            z = (x.astype(mx.float32) @ a) @ b
            return base(x) + (scale * z).astype(x.dtype)
        return original_lora(base, x, a, b, scale)

    block.lora_apply = lora_apply


def install_attention(tp, block, prefix_layers, sparse):
    def forward(q, window, compressed, selected, sink, window_size, query_chunk=16):
        tp.tick("attention_forward")
        local = tp.owned(q.shape[1])
        out = sparse.core_forward(q[:, local], window, compressed, selected, sink[local],
                                  window_size, query_chunk)
        return tp.gather(out, 1)

    def backward(cot, q, window, compressed, selected, sink, window_size, query_chunk=16,
                 need_window=True, deterministic=True, need_compressed=False):
        tp.tick("attention_backward")
        local = tp.owned(q.shape[1])
        # The stock routine computes window derivatives in FP32, then casts
        # to window.dtype. Keep that cast after the two-rank head reduction.
        parts = sparse.core_backward(
            cot[:, local], q[:, local], window.astype(mx.float32), compressed, selected,
            sink[local], window_size, query_chunk, need_window, deterministic, need_compressed,
        )
        dq = tp.gather(parts[0], 1)
        dwindow = tp.sum(parts[1]).astype(window.dtype) if need_window else None
        return (dq, dwindow, tp.sum(parts[2])) if need_compressed else (dq, dwindow)

    block.core_forward = prefix_layers.core_forward = forward
    block.core_backward = backward


def install_head(tp, qmm, loop, suffix):
    def load_head(index):
        raw, dtype = index.read_raw("head.weight")
        if dtype != "BF16":
            raise ValueError("TP2 requires the BF16 MXFP4 checkpoint head")
        local = mx.array(raw[tp.owned(raw.shape[0])]).view(mx.bfloat16)
        norm = index.read_f32("norm.weight")
        mx.eval(local, norm)
        return ColumnLinear(tp, local, raw.shape, qmm._ShapeProxy, head=True), norm

    def logits(x, head):
        return head.f32(x)

    def nll_backward(hidden, head, targets, scale, *, chunk=32):
        ids = mx.array(np.asarray(targets, np.int32))
        scale_np = np.asarray(scale, np.float32)
        weights = mx.array(scale_np)
        parts = []
        for start in range(0, len(hidden), chunk):
            end = min(start + chunk, len(hidden))
            x = hidden[start:end]
            scores = logits(x, head)
            prob = mx.softmax(scores, axis=-1, precise=True)
            grad = prob - (mx.arange(scores.shape[-1])[None] == ids[start:end, None]).astype(mx.float32)
            weight = weights[start:end, None] if scale_np.ndim else weights
            _, (dx,) = mx.vjp(head.f32, [x], [grad * weight])
            mx.eval(dx)
            parts.append(dx)
        return mx.concatenate(parts)

    qmm.load_mxfp4_head_norm = load_head
    loop._logits = suffix._chunk_logits = logits
    suffix.chunked_nll_backward = nll_backward


def install(qmm, expert_pack):
    from exl3_mlx import block, loop, loop_sft, sparse, suffix
    from exl3_mlx.prefix import layers as prefix_layers

    tp = TP2(mx.distributed.init(backend="nccl", strict=True))
    expert_index = qmm._SafetensorIndex(expert_pack)
    identity = binding(expert_index)
    banks = {}
    install_linears(tp, qmm, block)
    install_attention(tp, block, prefix_layers, sparse)
    install_head(tp, qmm, loop, suffix)

    class RoutedBank(ExpertParallelBank):
        def gather_slots(self, packet):
            return tp.gather(packet, 0)

        def share_gradient(self, dx):
            return tp.sum(dx)

        def forward(self, *args):
            tp.tick("routed_forward")
            return super().forward(*args)

        def backward(self, *args):
            tp.tick("routed_backward")
            return super().backward(*args)

    def load(cls, index, layer, count, *, pin_gpu=True, token_chunk=1024):
        if not hasattr(index, "_tp2_binding"):
            index._tp2_binding = binding(index)
        if index._tp2_binding != identity:
            raise ValueError("TP2 expert pack and trunk checkpoint differ")
        key = layer, count, token_chunk
        if key not in banks:
            bank = load_bank(qmm, expert_index, layer, count, tp.rank)
            expert_index._dgpp_maps.clear()
            bank.token_chunk = token_chunk
            banks[key] = RoutedBank(bank, tp.group, canonical_gradient=True)
        return banks[key]

    qmm._SafetensorIndex.read_raw = mapped_tensor
    qmm.QMMExpertBank.from_mxfp4_index = classmethod(load)
    original_step = loop_sft.LoopSFT.train_step

    def train_step(self):
        tp.operations.clear()
        if not getattr(self, "_tp2_checked", False):
            settings = json.dumps(asdict(self.cfg), sort_keys=True).encode()
            tp.verify({"settings": np.frombuffer(settings, dtype=np.uint8),
                       "rows": np.frombuffer(self.rows_digest.encode(), dtype=np.uint8),
                       "step": np.array([self.step], dtype=np.int64)}, "trainer configuration")
            self._tp2_checked = True
        result = original_step(self)
        tp.verify(loop.loop_to_tensors(self.m.loop), "adapter update")
        result["tp2_rank"] = tp.rank
        result["tp2_operations"] = dict(tp.operations)
        return result

    loop_sft.LoopSFT.train_step = train_step
    original_load = loop_sft.LoopSFT.load

    def restore(self, directory):
        state = original_load(self, directory)
        tp.verify({"optimizer": np.frombuffer(state["optimizer_sha256"].encode(), dtype=np.uint8),
                   **loop.loop_to_tensors(self.m.loop)}, "resumed optimizer checkpoint")
        return state

    loop_sft.LoopSFT.load = restore
    original_save = loop_sft.LoopSFT.save

    def save(self, *args, **kwargs):
        directory = original_save(self, *args, **kwargs)
        state = json.loads((directory / "state.json").read_text())
        tp.verify({"optimizer": np.frombuffer(state["optimizer_sha256"].encode(), dtype=np.uint8)},
                  "saved optimizer state")
        return directory

    loop_sft.LoopSFT.save = save
    return tp
