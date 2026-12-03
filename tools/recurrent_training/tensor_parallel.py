"""Lockstep TP2 for the pinned MLX DeepSeek-V4.1 MXFP4 adapter trainer.

Both ranks run the same manual layer backward and CPU optimizer. They split
independent projection outputs, attention work and whole routed experts while
preserving the stock geometry of dot products that cross those boundaries.
Residual streams and adapter parameters are replicated.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from types import SimpleNamespace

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
        self.stock_backward_chunks = 0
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

    def __init__(self, tp, weights, shape, shape_proxy, *, head=False, stock_backward=None):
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
                if stock_backward is not None:
                    # Split work by whole chunks where splitting the dot
                    # product would change the stock backward rounding.
                    owner = tp.stock_backward_chunks % 2
                    tp.stock_backward_chunks += 1
                    dtype = mx.bfloat16 if head else mx.float32
                    dx = (cotangent.astype(dtype) @ stock_backward.astype(dtype)
                          if tp.rank == owner else mx.zeros(x.shape, dtype=dtype))
                    return tp.sum(dx).astype(x.dtype)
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


class WholeLinear:
    """An intact projection matrix, resident on its owner only."""

    def __init__(self, tp, original, owner, qmm):
        self.m = original.m
        self.local = None
        if tp.rank == owner:
            # Copy the group out of the stacked allocation.
            raw = np.array(original.w.view(mx.uint16))
            self.local = qmm.DenseLinear(mx.array(raw).view(mx.bfloat16))
            mx.eval(self.local.w)

        @mx.custom_function
        def project(x):
            part = (self.local.f32(x) if self.local is not None else
                    mx.zeros((*x.shape[:-1], self.m.shape[1]), dtype=mx.float32))
            return tp.sum(part)

        @project.vjp
        def backward(x, cotangent, _output):
            if self.local is None:
                part = mx.zeros_like(x)
            else:
                _, (part,) = mx.vjp(self.local.f32, [x], [cotangent])
            return tp.sum(part)

        self.f32 = project

    def __call__(self, x):
        return self.f32(x).astype(x.dtype)


def install_linears(tp, qmm, block):
    original_read = qmm._SafetensorIndex.read_linear
    shape_proxy = qmm._ShapeProxy

    def read(index, name, block=(32, 32)):
        # The query latent and shared KV feed all heads. Keep their stock
        # GEMM geometry before normalization, RoPE and quantization.
        # wo_b supplies a stock-geometry control for the output boundary.
        if name.endswith((".attn.wo_a", ".attn.wq_a", ".attn.wkv", ".attn.wo_b",
                          ".attn.compressor.wkv", ".attn.indexer.wk",
                          ".ffn.shared_experts.w1", ".ffn.shared_experts.w3",
                          ".ffn.shared_experts.w2")):
            return original_read(index, name, block)
        if name.endswith(".attn.wq_b"):
            full = original_read(index, name, block).w
            return ColumnLinear(tp, full[tp.owned(full.shape[0])], full.shape, shape_proxy,
                                stock_backward=full)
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
        owned = tp.owned(len(self.wo_a))
        self.wo_a = [WholeLinear(tp, group, int(i >= len(self.wo_a) // 2), qmm)
                     for i, group in enumerate(self.wo_a)]
        local_groups = [group.local for group in self.wo_a[owned]]

        def local_base(o):
            return mx.stack([group.f32(o[:, i]) for i, group in
                             zip(range(owned.start, owned.stop), local_groups, strict=True)], axis=1)

        @mx.custom_function
        def grouped(o):
            return tp.gather(local_base(o), 1)

        @grouped.vjp
        def backward(o, cotangent, _output):
            _, (partial,) = mx.vjp(local_base, [o], [cotangent[:, owned]])
            return tp.sum(partial)

        self.tp_wo_a = grouped
        self.tp_shared_stock = SimpleNamespace(w1=self.w1, w3=self.w3, w2=self.w2, limit=self.limit)
        self.w1 = WholeLinear(tp, self.w1, 0, qmm)
        self.w3 = WholeLinear(tp, self.w3, 1, qmm)
        local_shared = (self.w1, self.w3)[tp.rank].local

        def shared_gate_up(x):
            return tp.gather(local_shared.f32(x)[:, None, :], 1)

        self.tp_shared_gate_up = shared_gate_up

    qmm.MXFP4LayerWeights.__init__ = initialize
    original_lora = block.lora_apply

    def lora_apply(base, x, a, b, scale):
        if isinstance(base, ColumnLinear) and block.LORA_ROUND[0] == "sushi":
            z = (x.astype(mx.float32) @ a) @ b
            return base(x) + (scale * z).astype(x.dtype)
        return original_lora(base, x, a, b, scale)

    block.lora_apply = lora_apply
    original_a2 = block.A2

    def a2(w, core_out, h, post, comb, lora, scale, start=0):
        if not hasattr(w, "tp_wo_a"):
            return original_a2(w, core_out, h, post, comb, lora, scale, start=start)
        cfg = w.config
        o = block.quantize_activation(
            block.rope(core_out, cfg, start=start, compressed=True, inverse=True)
            .reshape(len(core_out), cfg["o_groups"], -1), "fp8",
        )
        if "wo_a" not in lora:
            projected = w.tp_wo_a(o).astype(o.dtype)
        else:
            a, b = lora["wo_a"]
            owned = tp.owned(len(w.wo_a))

            def local(o, a, b):
                return mx.stack([original_lora(w.wo_a[i].local, o[:, i], a[i], b[i], scale)
                                 for i in range(owned.start, owned.stop)], axis=1)

            @mx.custom_function
            def adapted(o, a, b):
                return tp.gather(local(o, a, b), 1)

            @adapted.vjp
            def adapted_backward(primals, cotangent, _output):
                # Take each group's complete VJP, including its LoRA, before
                # assembling the disjoint input/adapter gradients.
                _, partials = mx.vjp(local, list(primals), [cotangent[:, owned]])
                return tuple(tp.sum(partial) for partial in partials)

            projected = adapted(o, a, b)
        result = block.site(w.wo_b, projected.reshape(len(o), -1), lora, "wo_b", scale)
        return block.hc_post(result, h, post, comb)

    block.A2 = a2
    from exl3_mlx.prefix import layers as prefix_layers
    original_shared = block.shared_expert

    def shared_forward(w, x, lora, scale):
        bases = w.tp_shared_gate_up(x)
        lora = lora or {}

        def projection(i, name):
            base = bases[:, i]
            if name not in lora:
                return base.astype(x.dtype).astype(mx.float32)
            a, b = lora[name]
            delta = scale * ((x.astype(mx.float32) @ a) @ b)
            if block.LORA_ROUND[0] == "sushi":
                rounded = base.astype(x.dtype) + delta.astype(x.dtype)
            else:
                rounded = (base + delta).astype(x.dtype)
            return rounded.astype(mx.float32)

        gate, up = projection(0, "w1"), projection(1, "w3")
        if block.FAST["compile"]:
            hidden = block._act_compiled(float(w.limit), False)(gate, up)
        else:
            if w.limit > 0:
                gate = mx.where(gate < w.limit, gate, w.limit)
                up = mx.clip(up, -w.limit, w.limit)
            hidden = (gate * mx.sigmoid(gate)) * up
        return block.site(w.w2, hidden.astype(x.dtype), lora, "w2", scale)

    def shared(w, x, lora=None, scale=0.0):
        if not hasattr(w, "tp_shared_gate_up"):
            return original_shared(w, x, lora, scale)
        lora = lora or {}
        params = block.flat(lora, block.SH_SITES)

        @mx.custom_function
        def project(x, *args):
            return shared_forward(w, x, block.unflat(args, lora, block.SH_SITES), scale)

        @project.vjp
        def backward(primals, cotangent, _output):
            args = list(primals) if params else [primals]
            owner = tp.stock_backward_chunks % 2
            tp.stock_backward_chunks += 1
            if tp.rank == owner:
                def reference(value, *adapter):
                    sites = block.unflat(adapter, lora, block.SH_SITES)
                    return original_shared(w.tp_shared_stock, value, sites, scale)
                _, partials = mx.vjp(reference, args, [cotangent])
            else:
                partials = [mx.zeros_like(arg) for arg in args]
            result = tuple(tp.sum(partial) for partial in partials)
            return result if params else result[0]

        return project(x, *params)

    block.shared_expert = prefix_layers.shared_expert = shared


def grouped_attention_forward(sparse, q, window, compressed, selected, sink,
                              window_size, query_chunk, group_size):
    outputs = []
    for first in range(0, len(q), query_chunk * group_size):
        pending = []
        for start in range(first, min(first + query_chunk * group_size, len(q)), query_chunk):
            end = min(start + query_chunk, len(q))
            out = sparse._tile(q[start:end], window, compressed, selected[start:end],
                               sink, start, window_size)[0]
            pending.append(out.astype(q.dtype))
        mx.eval(*pending)
        outputs.extend(pending)
    return mx.concatenate(outputs, axis=0)


def install_attention(tp, block, prefix_layers, sparse):
    group_size = int(os.environ.get("DGPP_TP2_ATTENTION_TILE_GROUP", "1"))
    if group_size < 1:
        raise ValueError("DGPP_TP2_ATTENTION_TILE_GROUP must be positive")

    def forward(q, window, compressed, selected, sink, window_size, query_chunk=16):
        tp.tick("attention_forward")
        local = tp.owned(q.shape[1])
        args = q[:, local], window, compressed, selected, sink[local], window_size, query_chunk
        if group_size == 1:
            out = sparse.core_forward(*args)
        else:
            out = grouped_attention_forward(sparse, *args, group_size)
        return tp.gather(out, 1)

    def backward(cot, q, window, compressed, selected, sink, window_size, query_chunk=16,
                 need_window=True, deterministic=True, need_compressed=False):
        tp.tick("attention_backward")
        if not deterministic or need_compressed:
            # Compressed KV gradients carry a running sum across tiles.
            # Keep stock's order without materializing every tile's sum.
            if tp.rank == 0:
                parts = sparse.core_backward(
                    cot, q, window, compressed, selected, sink, window_size, query_chunk,
                    need_window, deterministic, need_compressed,
                )
            else:
                parts = (mx.zeros_like(q), mx.zeros_like(window) if need_window else None)
                if need_compressed:
                    parts += (mx.zeros(compressed.shape, dtype=mx.float32),)
            return tuple(tp.sum(value) if value is not None else None for value in parts)

        # Partition whole query tiles, retaining the full head reduction in
        # each tile. Reassemble the bands before stock's ordered overlap-add.
        count = math.ceil(len(q) / query_chunk)
        width = min(window_size, len(window))
        span = math.ceil((query_chunk + width - 1) / query_chunk) * query_chunk
        scale = 1.0 / math.sqrt(q.shape[-1])
        queries, bands = [], []
        for i in range(tp.rank, count, 2):
            start = i * query_chunk
            end = min(start + query_chunk, len(q))
            qt = q[start:end].astype(mx.float32)
            dy = cot[start:end].astype(mx.float32)
            _, p, _, keys, _, _ = sparse._tile(
                qt, window, compressed, selected[start:end], sink, start, window_size,
            )
            dp = dy @ keys.transpose(0, 2, 1)
            ds = p * (dp - (p * dp).sum(axis=-1, keepdims=True))
            dq = ((ds @ keys) * scale).astype(q.dtype)
            queries.append(mx.pad(dq, [(0, query_chunk - len(dq)), (0, 0), (0, 0)]))
            if need_window:
                dk = (ds.transpose(0, 2, 1) @ qt) * scale + p.transpose(0, 2, 1) @ dy
                bands.append(sparse._window_local(dk[:, :width], start, width, span))
                mx.eval(queries[-1], bands[-1])
            else:
                mx.eval(queries[-1])

        def reassemble(values, shape, dtype):
            batch = math.ceil(count / 2)
            if len(values) < batch:
                values.append(mx.zeros(shape, dtype=dtype))
            packet = tp.gather(mx.stack(values), 0)
            return packet.reshape(2, batch, *shape).swapaxes(0, 1).reshape(-1, *shape)[:count]

        dq = reassemble(queries, (query_chunk, *q.shape[1:]), q.dtype)
        dq = dq.reshape(-1, *q.shape[1:])[:len(q)]
        dwindow = None
        if need_window:
            values = reassemble(bands, (span, window.shape[-1]), mx.float32)
            dwindow = sparse._overlap_add(
                [values[i] for i in range(count)], query_chunk, width, len(window),
            ).astype(window.dtype)
        return dq, dwindow

    block.core_forward = prefix_layers.core_forward = forward
    block.core_backward = backward


def install_backward_attention_reuse(tp, block):
    original_backward = block.Layer.backward
    original_core = block.Layer._attention_core

    def layer_backward(layer, hs, pres, lora, state, store, *args, **kwargs):
        # Only the low-memory backward reconstructs both sides. Each row
        # visits the same attention core twice with its taped selection.
        if "ffn_side" in store or "attn_side" in store:
            return original_backward(layer, hs, pres, lora, state, store, *args, **kwargs)
        layer.tp_backward_attention = {}
        try:
            return original_backward(layer, hs, pres, lora, state, store, *args, **kwargs)
        finally:
            del layer.tp_backward_attention

    def attention_core(layer, q, window, state, row, selected=None):
        tape = getattr(layer, "tp_backward_attention", None)
        if tape is None or selected is None:
            return original_core(layer, q, window, state, row, selected)
        saved = tape.pop(row, None)
        if saved is not None:
            first_q, first_window, result = saved
            same = mx.array_equal(q, first_q) & mx.array_equal(window, first_window)
            if int(tp.sum(same.astype(mx.int32))) == tp.group.size():
                tp.tick("attention_backward_reuse")
                return result
            return original_core(layer, q, window, state, row, selected)
        result = original_core(layer, q, window, state, row, selected)
        tape[row] = q, window, result
        return result

    block.Layer.backward = layer_backward
    block.Layer._attention_core = attention_core


def install_head(tp, qmm, loop, suffix):
    def load_head(index):
        raw, dtype = index.read_raw("head.weight")
        if dtype != "BF16":
            raise ValueError("TP2 requires the BF16 MXFP4 checkpoint head")
        full = mx.array(raw).view(mx.bfloat16)
        local = full[tp.owned(raw.shape[0])]
        norm = index.read_f32("norm.weight")
        mx.eval(local, full, norm)
        return ColumnLinear(tp, local, raw.shape, qmm._ShapeProxy, head=True,
                            stock_backward=full), norm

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
    if os.environ.get("DGPP_TP2_REUSE_BACKWARD_ATTENTION") == "1":
        install_backward_attention_reuse(tp, block)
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
            banks[key] = RoutedBank(bank, tp.group, canonical_gradient=True,
                                    ordered_gradient=os.environ.get("DGPP_TP2_ORDERED_EXPERT_GRADIENT") == "1")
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
