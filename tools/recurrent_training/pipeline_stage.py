"""Execute contiguous DeepSeek layers, retaining each visit's backward tape locally."""

import copy
import hashlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

from exl3_mlx import block, loop, loop_sft, qmm_moe, stqtrain
from expert_activation_tape import ExpertActivationTape
from expert_peer import Peer, ResidentSelection, binding
from spark_trainer import mapped_tensor


def configure_banks(owned, bank_address=None, expert_port=31855):
    """Outside the stage, dense weights supply checkpoint adapter shapes only."""
    factory = qmm_moe.QMMExpertBank
    original = factory.from_mxfp4_index
    qmm_moe._SafetensorIndex.read_raw = mapped_tensor
    peers = {}

    class ShapeOnly:
        def nbytes(self):
            return 0

    def load(cls, index, layer, count, *, pin_gpu=True, token_chunk=1024):
        if layer not in owned:
            return ShapeOnly()
        if bank_address:
            identity = binding(index)
            if identity not in peers:
                peers[identity] = Peer(bank_address, expert_port, identity)
            peer = peers[identity]

            class LocalProxy(ShapeOnly):
                def forward(self, xs, ids, ws, limit):
                    return peer.call(layer, "forward", xs, ids, ws, limit)

                def backward(self, xs, ids, ws, cots, limit):
                    return peer.call(layer, "backward", xs, ids, ws, limit, cots)

            return LocalProxy()
        bank = original(index, layer, count, pin_gpu=True, token_chunk=token_chunk)
        if layer in (24, 25, 26, 27):
            return bank
        return ResidentSelection(bank, factory)

    factory.from_mxfp4_index = classmethod(load)


def load_lower_model(pack, spec, split_layer):
    """Only the owned layers are materialized. Checkpoints supply all adapter shapes."""
    cfg = json.loads((pack / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    layers = range(21, 40)
    chain = stqtrain.spec_chain(cfg, layers, 20, (20,))
    index = qmm_moe._SafetensorIndex(pack)
    prefix = qmm_moe.MXFP4PrefixWeights(index, 20, cfg, pin_gpu=True)
    weights = {
        n: qmm_moe.MXFP4LayerWeights(index, n, cfg) for n in range(21, split_layer)
    }
    index.close_all()
    model = loop.LoopModel.from_parts(
        spec,
        cfg=cfg,
        layers=layers,
        weights=weights,
        head=None,
        norm=None,
        load_row=None,
        boundary=20,
        spec_layers=(20,),
        spec_weights={20: prefix},
        spec_kv_source=chain["spec_kv_source"],
        kv_ratio=chain["kv_ratio"],
    )
    model.load_row = MethodType(stqtrain.Model.load_row, model)
    return model


def load_run(pack, rows, manifests, split_layer):
    records = [json.loads(Path(p).read_text()) for p in manifests]
    row_hash = hashlib.sha256(Path(rows).read_bytes()).hexdigest()
    for r in records:
        if r["rows_sha256"] != [row_hash] or r["decontam_unclean"]:
            raise ValueError("Row file does not match verified training run")
        cfg = r["cfg"]
        if (
            r["spec"]["lora_mode"] != "stem"
            or r["core"] != list(range(24, 36))
            or r["coda"] != list(range(36, 40))
            or r["prelude"] != [21, 22, 23]
            or cfg["rows_per_pass"] != 1
            or cfg["pass_tokens"]
            or cfg["anchor_dropout"]
            or cfg["lam_stop"]
            or cfg["ret_frac"]
            or cfg["max_train_passes"] != 2
            or cfg["t2_prob"] != 1
            or cfg["long_row_tokens"]
            or not cfg["kl_on_all"]
            or r["rows"]["ret"]
            or not r["args"]["low_mem"]
        ):
            raise ValueError(
                "Pipeline requires the frozen one-pass/two-pass campaign configuration"
            )
    if (
        len(records) != 2
        or not records[0]["cfg"]["control"]
        or records[1]["cfg"]["control"]
    ):
        raise ValueError(
            "Expected one-pass control followed by two-pass recurrent manifest"
        )
    if records[0]["spec"] != records[1]["spec"] or any(
        {k: v for k, v in r["cfg"].items() if k != "control"}
        != {k: v for k, v in records[0]["cfg"].items() if k != "control"}
        for r in records
    ):
        raise ValueError("The two arms must have matching objectives and data order")
    signature = hashlib.sha256(
        json.dumps(
            [
                row_hash,
                split_layer,
                records[0]["spec"],
                records[0]["cfg"],
                hashlib.sha256(
                    (pack / "model.safetensors.index.json").read_bytes()
                ).hexdigest(),
                hashlib.sha256((pack / "config.json").read_bytes()).hexdigest(),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return records, signature


def forward(
    weights,
    layers,
    h,
    pre,
    state,
    adapters,
    scale,
    keep=False,
    retain_side=False,
    retain_ffn=False,
    retain_experts=False,
    tile_rows=1,
):
    tape = []
    for number in layers:
        weight = weights[number]
        if (keep and retain_experts) or tile_rows > 1:
            weight = copy.copy(weight)
            weight.qmm_bank = ExpertActivationTape(
                weight.qmm_bank, tile_rows=tile_rows, retain=keep and retain_experts
            )
        layer = block.Layer(
            weight,
            scale,
            keep_ffn_side=keep and (retain_side or retain_ffn),
            keep_attn_side=keep and retain_side,
        )
        lora = adapters.get(number, {})
        output, lag, store = layer.forward([h], [pre], lora, state)
        if keep:
            tape.append((number, layer, h, pre, store, lora))
        h, pre = output[0], lag[0]
    return h, pre, tape


def backward(tape, dh, dp, state):
    gradients = {}
    flips = block.STATS["route_flips_recompute"]
    while tape:
        number, layer, h, pre, store, lora = tape.pop()
        dx, dlag, grads = layer.backward(
            [h], [pre], lora, state, store, [dh], [dp], per_row=True
        )
        gradients[number] = grads[0]
        dh, dp = dx[0], dlag[0]
    if block.STATS["route_flips_recompute"] != flips:
        raise ArithmeticError("Recomputed expert routes differ from the forward tape")
    return dh, dp, gradients


def pack_sites(layers):
    return {
        f"{n}/{site}/{i}": v
        for n, sites in layers.items()
        for site, pair in sites.items()
        for i, v in enumerate(pair)
    }


def unpack_sites(values):
    result = {}
    for key, value in values.items():
        number, site, i = key.split("/")
        if int(i) not in (0, 1) or site not in block.SITES:
            raise ValueError(f"Invalid adapter site {key}")
        result.setdefault(int(number), {}).setdefault(site, [None, None])[int(i)] = (
            value
        )
    if any(
        any(x is None for x in pair)
        for sites in result.values()
        for pair in sites.values()
    ):
        raise ValueError("Incomplete adapter pair")
    return result


class UpperStage:
    def __init__(
        self,
        pack,
        rows,
        record,
        side_tokens,
        split_layer,
        ffn_side_tokens,
        expert_tape_tokens,
        tile_rows,
    ):
        self.split_layer = split_layer
        cfg = json.loads((pack / "config.json").read_text())
        cfg = cfg.get("text_config", cfg)
        idx = qmm_moe._SafetensorIndex(pack)
        self.weights = {
            n: qmm_moe.MXFP4LayerWeights(idx, n, cfg)
            for n in range(self.split_layer, 40)
        }
        head, norm = qmm_moe.load_mxfp4_head_norm(idx)
        idx.close_all()
        self.model = SimpleNamespace(cfg=cfg, head=head, norm=norm)
        self.cfg = loop_sft.SFTConfig(**record["cfg"])
        self.rows = [json.loads(l) for l in rows.read_text().splitlines()]
        self.side_tokens = side_tokens
        self.ffn_side_tokens = ffn_side_tokens
        self.expert_tape_tokens = expert_tape_tokens
        self.tile_rows = tile_rows
        self.frozen = {}
        self.adapters = {}

    def execute(self, meta, data):
        op = meta["op"]
        if op not in (
            "frozen",
            "train",
            "weights",
            "release",
            "predict",
            "mid",
            "context",
        ):
            raise ValueError(f"Unsupported stage operation {op}")
        scale = self.cfg.scale
        if op == "weights":
            self.adapters[meta["arm"]] = unpack_sites(data)
            return {}, {}
        if op == "release":
            self.frozen.clear()
            return {}, {}
        key = meta["row"]
        row = self.rows[key]
        if op == "context":
            if key in self.frozen:
                raise ValueError("Validation row initialized twice")
            self.frozen[key] = (
                {k: [v] for k, v in data.items()},
                None,
                None,
                None,
                None,
            )
            return {}, {}
        if op == "frozen":
            if key in self.frozen:
                raise ValueError("Frozen row initialized twice")
            h, pre = data.pop("h"), data.pop("pre")
            state = {k: [v] for k, v in data.items()}
            stock_h, stock_pre, _ = forward(
                self.weights,
                range(self.split_layer, 36),
                h,
                pre,
                state,
                {},
                scale,
                tile_rows=self.tile_rows,
            )
            objective = idx = lp = final = None
            if not meta["validation"] or meta["stock_output"]:
                teacher_h, teacher_pre, _ = forward(
                    self.weights,
                    range(36, 40),
                    stock_h,
                    stock_pre,
                    state,
                    {},
                    scale,
                    tile_rows=self.tile_rows,
                )
                if meta["validation"]:
                    final = (teacher_h, teacher_pre)
                else:
                    objective = loop_sft.row_objective(row, self.cfg)
                    idx, lp, _ = loop.teacher_topk(
                        self.model,
                        teacher_h,
                        teacher_pre,
                        objective["rel"] + objective["ls"] - 1,
                        k=self.cfg.kl_topk,
                    )
            self.frozen[key] = (state, objective, idx, lp, final)
            return {}, {"stock_h": stock_h} if meta["return_stock"] else {}
        state, objective, idx, lp, final = self.frozen[key]
        if data:
            state = dict(state, selected=[data["selected"]])
        if op == "mid":
            h, _, _ = forward(
                self.weights,
                range(self.split_layer, 36),
                data["h"],
                data["pre"],
                state,
                self.adapters[meta["arm"]],
                scale,
                tile_rows=self.tile_rows,
            )
            return {}, {"stock_h": h}
        if op == "predict":
            from exl3_mlx.suffix import chunked_nll_tokens, final_collapse

            if data:
                h, pre, _ = forward(
                    self.weights,
                    range(self.split_layer, 40),
                    data["h"],
                    data["pre"],
                    state,
                    self.adapters[meta["arm"]],
                    scale,
                    tile_rows=self.tile_rows,
                )
            else:
                h, pre = final
            start = int(row["loss_start"])
            hidden = final_collapse(
                h, pre, self.model.norm, self.model.cfg["rms_norm_eps"]
            )
            nll, _ = chunked_nll_tokens(
                hidden[start - 1 :],
                self.model.head,
                row["input_ids"][start:],
                chunk=128,
            )
            return {}, {"lp": -nll}

        h, pre, tape = forward(
            self.weights,
            range(self.split_layer, 40),
            data["h"],
            data["pre"],
            state,
            self.adapters[meta["arm"]],
            scale,
            keep=True,
            retain_side=len(row["input_ids"]) - 1 <= self.side_tokens,
            retain_ffn=len(row["input_ids"]) - 1 <= self.ffn_side_tokens,
            retain_experts=len(row["input_ids"]) - 1 <= self.expert_tape_tokens,
            tile_rows=self.tile_rows,
        )
        kl = (
            {"rel": objective["rel"], "idx": idx, "lp": lp, "w": self.cfg.lam_kl * 0.5}
            if self.cfg.lam_kl
            else None
        )
        dh, dp, info = loop.head_ce_kl(
            self.model,
            h,
            pre,
            row["input_ids"],
            objective["ls"],
            ce_w=objective["ce_w"],
            kl=kl,
        )
        routes = {
            f"route/{number}": store["idx"][0] for number, _, _, _, store, _ in tape
        }
        dh, dp, grad = backward(tape, dh, dp, state)
        metrics = {
            "kind": "sup",
            "ce": info["ce_sum"],
            "kl": info["kl_mean"],
            "stop": info["stop_mean"],
            "tokens": len(row["input_ids"]) - 1,
            "sup_tokens": objective["n_sup"],
        }
        return {
            "metrics": {
                k: float(v) if k not in ("kind", "tokens", "sup_tokens") else v
                for k, v in metrics.items()
            }
        }, dict(dh=dh, dp=dp, **pack_sites(grad), **routes)
