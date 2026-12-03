"""Produce multiple frozen prefix batches with one expert bank load per layer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import socket
import sys
import time

import mlx.core as mx
import numpy as np

from spark_trainer import mapped_tensor

def warm(path):
    # Read ahead on the local SSD. pread fills the OS cache while CUDA consumes the previous layer.
    with path.open("rb", buffering=0) as f:
        buf = bytearray(8 << 20)
        while f.readinto(buf):
            pass

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.add_argument("--out-name", default="entries")
    args = p.parse_args()
    root = args.upstream.resolve()
    sys.path[:0] = [str(root/"src"), str(root/"tools/prefix")]
    import mxfp4_b20_produce as prod
    from exl3_mlx.prefix.writer import entry_name
    from exl3_mlx import qmm_moe as q
    q._SafetensorIndex.read_raw = mapped_tensor
    mx.set_cache_limit(4 << 30)
    model = Path("model")
    cfg = json.loads((model/"config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    index = q._SafetensorIndex(model)
    binding = prod.make_binding(model, cfg, 20)
    tokenmap = prod.er.load_token_map(Path("assets"), cfg)
    layout = prod.er.hash_layout(cfg)
    embed = index.read_bf16("embed.weight")
    modules = prod.load_engram_modules(Path("assets/engram_modules.safetensors"))
    batches = []
    t0 = time.monotonic()
    for part in args.parts:
        writer = prod.MlxPrefixWriter(part/args.out_name, binding, run_id="spark-layer-major", host_id=socket.gethostname(),
                                      start_floor_gb=12, stop_floor_gb=10, allow_studio=True, producer="mlx-stq",
                                      producer_class="mlx-mxfp4-cuda")
        blob = prod.BlobEngramSource(part/"engram",part/"engram-plan.json",cfg)
        with np.load(part/"rows.npz") as z:
            group = []
            size = 0
            for key in sorted(z.files):
                tok = z[key]
                if writer._valid(writer.dir/entry_name(tok),tok):
                    continue
                if group and (size+len(tok)>8192 or len(group)>=32):
                    batches.append((writer,blob,group))
                    group,size=[],0
                group.append(tok)
                size+=len(tok)
            if group:batches.append((writer,blob,group))
    states=[]
    for writer,blob,toks in batches:
        hs=[];pres=[];sts=[]
        for tok in toks:
            n=len(tok)
            h=mx.broadcast_to(embed[mx.array(tok.astype(np.int32))][:,None,:],(n,cfg["hc_mult"],cfg["hidden_size"]))+mx.zeros((n,cfg["hc_mult"],cfg["hidden_size"]),dtype=mx.bfloat16)
            pre=mx.broadcast_to(mx.eye(cfg["hc_mult"],dtype=mx.float32)[0],(n,cfg["hc_mult"]))+0.
            mx.eval(h,pre)
            hs.append(h);pres.append(pre)
            sts.append(dict(shared_kv=mx.zeros((0,cfg["head_dim"]),dtype=mx.bfloat16),
                            index_keys=mx.zeros((0,cfg["index_head_dim"]),dtype=mx.bfloat16),
                            selected=mx.zeros((n,0),dtype=mx.int32),candidates=mx.zeros((n,0),dtype=mx.uint8)))
        hashes=[prod.er.hash_ids(t.reshape(1,-1),tokenmap,cfg,layout) for t in toks]
        states.append([hs,pres,sts,hashes])
    if not batches:return
    total=sum(len(t) for _,_,g in batches for t in g)
    print(f"Beginning {total} tokens in {len(batches)} batches",flush=True)
    def shard(layer):
        return model/index.weight_map[f"layers.{layer}.ffn.experts.0.w1.weight"]
    with ThreadPoolExecutor(1) as pool:
        next_read=pool.submit(warm,shard(0))
        for layer in range(20):
            start=time.monotonic()
            next_read.result()
            if layer+1<20:next_read=pool.submit(warm,shard(layer+1))
            weights=q.MXFP4PrefixWeights(index,layer,cfg,pin_gpu=True,engram_modules=modules)
            if layer < 14:
                from expert_peer import ResidentSelection
                weights.base.qmm_bank = ResidentSelection(weights.base.qmm_bank,q.QMMExpertBank)
            ready=time.monotonic()
            for (_,blob,_),s in zip(batches,states,strict=True):
                hs,pres,sts,hashes=s
                eng=[prod.engram_rows_for(blob,layer,h,cfg) for h in hashes] if weights.engram else None
                hs,pres,_=prod.prefix_layer_group(weights,hs,pres,sts,eng)
                mx.eval(*hs,*pres,*[v for st in sts for v in st.values()])
                s[:2]=[hs,pres]
            del weights
            mx.clear_cache()
            print(json.dumps(dict(layer=layer,load_s=ready-start,compute_s=time.monotonic()-ready,tokens=total)),flush=True)
    for (writer,blob,toks),(hs,pres,sts,_) in zip(batches,states,strict=True):
        for t,h,pre,st in zip(toks,hs,pres,sts,strict=True):
            writer.put(t,prod.MlxPrefixProducer.entry_state(h,pre,st),group_rows=toks,engram_source=blob.identity,
                       numerics={"per_sequence":True,"backend":"mxfp4-cuda"})
    print(json.dumps(dict(tokens=total,wall_s=time.monotonic()-t0)),flush=True)
if __name__=="__main__":main()
