"""Retain routed gate/up outputs for the input and routing-weight derivatives.

Each object belongs to a single trainable layer visit. Its packed weight bank
can be shared by concurrent rows and arms. The upstream MLX primitives still
define every VJP, including the repeated-token scatter and BF16 roundings.
"""

from typing import NamedTuple

import mlx.core as mx
import numpy as np
from expert_peer import ResidentSelection

# Layout counts include the original routing slots and the padding introduced
# by tiling. The backward reuses the same layout.
TILE_COUNTS = {w: [0, 0, 0] for w in (1, 2, 4, 8, 16)}


def tile_snapshot():
    return {w: list(v) for w, v in TILE_COUNTS.items()}


def tile_delta(before):
    return {
        str(w): [b - a for a, b in zip(before[w], v, strict=True)]
        for w, v in TILE_COUNTS.items()
        if before[w] != v
    }


def count_tile(width, slots, issued):
    counts = TILE_COUNTS[width]
    counts[0] += 1
    counts[1] += slots
    counts[2] += issued


class SlotLayout(NamedTuple):
    experts: mx.array
    tokens: mx.array
    slots: mx.array
    restore: mx.array
    valid: mx.array
    width: int


def slot_layout(bank, ids, maximum):
    if maximum > 1:
        routes = np.asarray(ids, dtype=np.int32).reshape(-1)
        nonnegative = np.maximum(routes, 0)
        order = np.argsort(nonnegative, kind="stable")
        experts, count = np.unique(nonnegative[order], return_counts=True)
        width = maximum
        while width > 1:
            tiles = (count + width - 1) // width
            size = int(tiles.sum()) * width
            if len(order) * 2 >= size:
                break
            width //= 2
        if width > 1:
            # Lay each expert's ordered slots in whole MMA tiles and record the
            # permutation back to (token, top-k slot) for the original FP32 fold.
            first = np.cumsum(count) - count
            base = (np.cumsum(tiles) - tiles) * width
            packed_index = (
                np.arange(len(order)) - np.repeat(first, count) + np.repeat(base, count)
            )
            slots = np.full(size, -1, dtype=np.int32)
            slots[packed_index] = order
            restore = np.empty(len(order), dtype=np.int32)
            restore[order] = packed_index
            count_tile(width, ids.size, size)
            return SlotLayout(
                mx.array(np.repeat(experts, tiles).astype(np.uint32)),
                mx.array(np.maximum(slots, 0) // ids.shape[1]),
                mx.array(slots),
                mx.array(restore),
                ids >= 0,
                width,
            )
    count_tile(1, ids.size, ids.size)
    return SlotLayout(*bank._prep_indices(ids), 1)


def gate_up(x, order, weights, kw):
    zs = x[order.tokens].reshape(-1, order.width, x.shape[1])
    outputs = []
    for tri in weights[:2]:
        projected = mx.gather_qmm(
            zs,
            *tri,
            rhs_indices=order.experts,
            transpose=True,
            sorted_indices=True,
            **kw,
        )
        outputs.append(projected.reshape(-1, projected.shape[-1]))
    return tuple(outputs)


def hidden(gate, up, w, order, limit, dtype):
    all_weights = mx.where(order.valid, w, 0.0).reshape(-1)
    if order.width == 1:
        routed_w = all_weights[order.slots][:, None]
    else:
        routed_w = mx.where(
            order.slots >= 0, all_weights[mx.maximum(order.slots, 0)], 0.0
        )[:, None]
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    if limit > 0:
        gate = mx.where(gate < limit, gate, limit)
        up = mx.clip(up, -limit, limit)
    return ((gate * mx.sigmoid(gate)) * up * routed_w).astype(dtype)


def down(h, order, tri, kw, rows, top_k, width):
    projected = mx.gather_qmm(
        h.reshape(-1, order.width, h.shape[-1]),
        *tri,
        rhs_indices=order.experts,
        transpose=True,
        sorted_indices=True,
        **kw,
    )
    result = projected.reshape(-1, width).astype(mx.float32)
    return result[order.restore].reshape(rows, top_k, width).sum(axis=1)


class ExpertActivationTape:
    def __init__(self, bank, *, tile_rows=1, retain=True):
        self.tile_rows = tile_rows
        self.retain = retain
        self.owner = bank
        self.rows = None

    def resolve(self, ids):
        if isinstance(self.owner, ResidentSelection):
            return self.owner.select(ids)
        return self.owner, ids

    def forward(self, xs, ids, ws, limit):
        if self.rows is not None:
            raise RuntimeError("Expert tape reused by two forward visits")
        bank, local = self.resolve(ids)
        weights = bank._active_tris()
        self.rows = []
        ys = []
        for x, idx, w in zip(xs, local, ws, strict=True):
            chunks = []
            parts = []
            for start in range(0, len(x), bank.token_chunk):
                stop = min(len(x), start + bank.token_chunk)
                index = slot_layout(bank, idx[start:stop], self.tile_rows)
                gate, up = gate_up(x[start:stop], index, weights, bank.kw)
                h = hidden(gate, up, w[start:stop], index, limit, x.dtype)
                y = down(
                    h,
                    index,
                    weights[2],
                    bank.kw,
                    stop - start,
                    idx.shape[1],
                    x.shape[1],
                )
                mx.eval(y, gate, up)
                chunks.append(
                    (
                        start,
                        stop,
                        index,
                        gate if self.retain else None,
                        up if self.retain else None,
                    )
                )
                parts.append(y)
            ys.append(parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0))
            self.rows.append(chunks)
        return ys

    def backward(self, xs, ids, ws, cots, limit):
        if self.rows is None:
            raise RuntimeError("Expert backward has no forward tape")
        bank, _ = self.resolve(ids)
        weights = bank._active_tris()
        dxs, dws = [], []
        for x, w, cot, chunks in zip(xs, ws, cots, self.rows, strict=True):
            dx_parts, dw_parts = [], []
            for start, stop, index, gate, up in chunks:

                def combine(a, b, c, idx=index, dtype=x.dtype):
                    return hidden(a, b, c, idx, limit, dtype)

                def project(
                    v, idx=index, rows=stop - start, k=w.shape[1], width=x.shape[1]
                ):
                    return down(v, idx, weights[2], bank.kw, rows, k, width)

                dz = cot[start:stop].astype(mx.float32)
                if gate is None:

                    def complete(
                        z, weight, idx=index, combine=combine, project=project
                    ):
                        g, u = gate_up(z, idx, weights, bank.kw)
                        return project(combine(g, u, weight))

                    _, (dx, dw) = mx.vjp(complete, [x[start:stop], w[start:stop]], [dz])
                else:
                    h = combine(gate, up, w[start:stop])
                    _, (dh,) = mx.vjp(project, [h], [dz])
                    _, (dg, du, dw) = mx.vjp(combine, [gate, up, w[start:stop]], [dh])
                    _, (dx,) = mx.vjp(
                        lambda z, idx=index: gate_up(z, idx, weights, bank.kw),
                        [x[start:stop]],
                        [dg, du],
                    )
                dx, dw = dx.astype(mx.float32), dw.astype(mx.float32)
                mx.eval(dx, dw)
                dx_parts.append(dx)
                dw_parts.append(dw)
            dxs.append(
                dx_parts[0] if len(dx_parts) == 1 else mx.concatenate(dx_parts, axis=0)
            )
            dws.append(
                dw_parts[0] if len(dw_parts) == 1 else mx.concatenate(dw_parts, axis=0)
            )
            chunks.clear()
        self.rows = None
        return dxs, dws
