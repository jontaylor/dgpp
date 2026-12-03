"""Two-rank whole-expert execution for the pinned MLX MXFP4 trainer."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass
class SlotPlan:
    tokens: mx.array
    order: mx.array
    inverse_order: mx.array
    valid: mx.array
    local_slots: mx.array
    local_experts: mx.array
    restore: mx.array
    packet_rows: int
    rank_rows: tuple[int, int]


def slot_plan(bank, indices, rank):
    # Match the original gather order, including the order of equal expert IDs.
    experts, tokens, order, inverse_order, valid = bank._prep_indices(indices)
    expert_ids = np.asarray(experts)
    slots = [np.flatnonzero(expert_ids % 2 == owner) for owner in (0, 1)]
    counts = tuple(len(bucket) for bucket in slots)
    packet_rows = max(counts)
    restore = np.empty(len(expert_ids), dtype=np.uint32)
    for owner, bucket in enumerate(slots):
        restore[bucket] = np.arange(len(bucket), dtype=np.uint32) + owner * packet_rows
    local = slots[rank]
    return SlotPlan(tokens, order, inverse_order, valid, mx.array(local.astype(np.uint32)),
                    mx.array(expert_ids[local] // 2), mx.array(restore), packet_rows, counts)


def load_bank(qmm, index, layer, expert_count, rank=None):
    """Load an entire layer, or only one rank's experts, in the checkpoint layout."""
    experts = range(expert_count) if rank is None else range(rank, expert_count, 2)
    projections = []
    for name in ("w1", "w3", "w2"):
        prefix = f"layers.{layer}.ffn.experts."
        weight = np.stack([
            index.read_raw(f"{prefix}{expert}.{name}.weight")[0].view("<u4")
            for expert in experts
        ])
        scale = np.stack([
            index.read_raw(f"{prefix}{expert}.{name}.scale")[0]
            for expert in experts
        ])
        arrays = mx.array(weight), mx.array(scale)
        mx.eval(*arrays)
        projections.append((*arrays, None))
    return qmm.QMMExpertBank(*projections, "mxfp4", pin_gpu=True, token_chunk=1024)


class ExpertParallelBank:
    def __init__(self, bank, group, *, canonical_gradient=False, ordered_gradient=False):
        if group.size() != 2:
            raise ValueError("Whole-expert execution requires exactly two ranks")
        self.rank = group.rank()
        self.group = group
        self.bank = bank
        self.token_chunk = bank.token_chunk
        self.canonical_gradient = canonical_gradient
        self.ordered_gradient = ordered_gradient

    def nbytes(self):
        return self.bank.nbytes()

    def _project(self, x, w, experts, limit):
        def matmul(activations, projection):
            y = mx.gather_qmm(
                activations[:, None, :], *projection, rhs_indices=experts,
                transpose=True, sorted_indices=True, **self.bank.kw,
            )
            return y.squeeze(1)

        gate_weights, up_weights, down_weights = self.bank._active_tris()
        gate = matmul(x, gate_weights).astype(mx.float32)
        up = matmul(x, up_weights).astype(mx.float32)
        if limit > 0:
            gate = mx.where(gate < limit, gate, limit)
            up = mx.clip(up, -limit, limit)
        hidden = ((gate * mx.sigmoid(gate)) * up * w[:, None]).astype(x.dtype)
        return matmul(hidden, down_weights)

    def _exchange(self, local, plan):
        missing = plan.packet_rows - local.shape[0]
        if missing:
            local = mx.concatenate([local, mx.zeros((missing, *local.shape[1:]), dtype=local.dtype)])
        packets = self.gather_slots(local)
        return packets[plan.restore]

    def gather_slots(self, packet):
        return mx.distributed.all_gather(packet, group=self.group)

    def share_gradient(self, dx):
        return mx.distributed.all_sum(dx, group=self.group)

    def _chunk(self, x, indices, w, limit, cot=None):
        plan = slot_plan(self.bank, indices, self.rank)
        x_slots = x[plan.tokens[plan.local_slots]]
        w_slots = mx.where(plan.valid, w, 0.0).reshape(-1)[plan.order[plan.local_slots]]
        if cot is None:
            partial = (self._project(x_slots, w_slots, plan.local_experts, limit)
                       if x_slots.shape[0] else mx.zeros_like(x_slots))
            complete = self._exchange(partial, plan).astype(mx.float32)
            y = complete[plan.inverse_order].reshape(*indices.shape, x.shape[-1]).sum(axis=1)
            mx.eval(y)
            return y

        if x_slots.shape[0]:
            # The forward converts the down result to FP32 before the top-k sum.
            # Its adjoint broadcasts the cotangent to slots and casts it back.
            _, (dx_slots, dw_slots) = mx.vjp(
                lambda z, weights: self._project(z, weights, plan.local_experts, limit),
                [x_slots, w_slots], [cot[plan.tokens[plan.local_slots]].astype(x.dtype)],
            )
        else:
            dx_slots, dw_slots = mx.zeros_like(x_slots), mx.zeros_like(w_slots)
        full_dx = self._exchange(dx_slots, plan)
        # Submit collectives in the same order even if one rank has no local slots.
        mx.eval(full_dx)
        full_dw = self._exchange(dw_slots, plan)
        if self.canonical_gradient:
            mx.eval(full_dw)
        # Reproduce the single input scatter used by the stock gather VJP.
        if self.ordered_gradient:
            # The packet is in stock expert-sort order. For each token,
            # add its slots in that order and round each add in the input
            # dtype, independently of CUDA's atomic scatter schedule.
            expert_order = mx.sort(plan.inverse_order.reshape(indices.shape), axis=1)
            dx = full_dx[expert_order[:, 0]]
            for slot in range(1, indices.shape[1]):
                dx = dx + full_dx[expert_order[:, slot]]
        elif not self.canonical_gradient or self.rank == 0:
            _, (dx,) = mx.vjp(lambda z: z[plan.tokens], [x], [full_dx])
        else:
            dx = mx.zeros_like(x)
        if self.canonical_gradient and not self.ordered_gradient:
            # The stock CUDA scatter can vary by instruction interleaving.
            # Use one scatter's result for the replicated residual gradient.
            dx = self.share_gradient(dx)
        dw = mx.where(plan.valid, full_dw[plan.inverse_order].reshape(w.shape), 0.0)
        dx, dw = dx.astype(mx.float32), dw.astype(mx.float32)
        mx.eval(dx, dw)
        return dx, dw

    def forward(self, xs, indices, ws, limit):
        outputs = []
        for x, idx, w in zip(xs, indices, ws, strict=True):
            chunks = [self._chunk(x[s], idx[s], w[s], limit) for s in self._slices(x)]
            outputs.append(chunks[0] if len(chunks) == 1 else mx.concatenate(chunks))
        return outputs

    def backward(self, xs, indices, ws, cots, limit):
        dxs, dws = [], []
        for x, idx, w, cot in zip(xs, indices, ws, cots, strict=True):
            dx, dw = zip(*(self._chunk(x[s], idx[s], w[s], limit, cot[s])
                           for s in self._slices(x)), strict=True)
            dxs.append(dx[0] if len(dx) == 1 else mx.concatenate(dx))
            dws.append(dw[0] if len(dw) == 1 else mx.concatenate(dw))
        return dxs, dws

    def _slices(self, x):
        if not len(x):
            raise ValueError("Empty expert rows are unsupported")
        return [slice(i, i + self.token_chunk) for i in range(0, len(x), self.token_chunk)]
