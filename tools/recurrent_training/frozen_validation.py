"""Memoize the stock depth-one score while a stem adapter trains."""

from weakref import WeakKeyDictionary


def install():
    from exl3_mlx import loop, loop_sft

    original = loop_sft.val_nll
    cached = WeakKeyDictionary()

    def val_nll(model, rows, depths, scale=2.0, batch=2, *, zero_gates=False,
                batch_tokens=0, ablate=None, control_t1=False, pos_edges=None, by_pos=None):
        options = dict(zero_gates=zero_gates, batch_tokens=batch_tokens, ablate=ablate,
                       control_t1=control_t1, pos_edges=pos_edges, by_pos=by_pos)
        depths = tuple(depths)
        # A stem at depth one reads the immutable pretrained weights and
        # prefix entries. Control and recurrent depths use the current adapter.
        if (type(model) is not loop.LoopModel or not model.stem or model.control
                or 1 not in depths or control_t1 or ablate is not None
                or zero_gates or by_pos is not None):
            return original(model, rows, depths, scale, batch, **options)

        key = (loop_sft.rows_digest(rows, ()), tuple(str(row["entry"]) for row in rows),
               scale, batch, batch_tokens)
        scores = cached.setdefault(model, {})
        if key not in scores:
            result = original(model, rows, depths, scale, batch, **options)
            scores[key] = result[1]
            return result

        other_depths = tuple(depth for depth in depths if depth != 1)
        result = original(model, rows, other_depths, scale, batch, **options) if other_depths else {}
        result[1] = scores[key]
        return {depth: result[depth] for depth in depths}

    loop_sft.val_nll = val_nll
