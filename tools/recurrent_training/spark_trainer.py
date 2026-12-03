"""Run a pinned upstream DeepSeek trainer or prefix producer on a unified-memory GPU.

Layers in --resident-layers keep the original GPU expert bank. Other layers
read the selected MXFP4 experts from the checkpoint's local memory maps.
The upstream gather, reductions and backward routines run unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import struct
import sys

import numpy as np

RAW_DTYPES = {"F8_E4M3":"u1","F8_E8M0":"u1","I8":"u1","U8":"u1","BF16":"<u2",
              "F16":"<f2","F32":"<f4","I32":"<i4","U32":"<u4","I64":"<i8"}

def mapped_tensor(index, name):
    shard = index.weight_map[name]
    if not hasattr(index, "_dgpp_maps"):
        index._dgpp_maps = {}
    if shard not in index._dgpp_maps:
        path = index.root / shard
        with path.open("rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        index._dgpp_maps[shard] = (np.memmap(path, dtype="u1", mode="r"), n+8, header)
    data, base, header = index._dgpp_maps[shard]
    meta = header[name]
    a,b = meta["data_offsets"]
    dtype = np.dtype(RAW_DTYPES[meta["dtype"]])
    if b-a != int(np.prod(meta["shape"]))*dtype.itemsize or base+b>len(data):
        raise ValueError(f"Invalid tensor extent for {name}")
    return np.ndarray(meta["shape"],dtype=dtype,buffer=data,offset=base+a),meta["dtype"]

def install(root, resident):
    sys.path.insert(0,str(root/"src"))
    import mlx.core as mx
    from exl3_mlx import qmm_moe as q
    q._SafetensorIndex.read_raw = mapped_tensor
    original = q.QMMExpertBank.from_mxfp4_index

    class SelectedExperts:
        def __init__(self,index,layer,count,chunk):
            self.index=index
            self.prefix=f"layers.{layer}.ffn.experts."
            self.count=count
            self.chunk=chunk
        def nbytes(self):
            return sum(self.index.read_raw(self.prefix+"0."+p+"."+field)[0].nbytes
                       for p in ("w1","w3","w2") for field in ("weight","scale"))*self.count
        def select(self, indices):
            routes=[np.asarray(ids,dtype=np.int32) for ids in indices]
            used=np.unique(np.concatenate([r.ravel() for r in routes]))
            used=used[used>=0]
            if not len(used):used=np.array([0])
            if used[-1]>=self.count:raise IndexError("Expert ID outside the layer")
            local=[mx.array(np.where(r<0,-1,np.searchsorted(used,r)).astype(np.int32)) for r in routes]
            weights=[]
            for p in ("w1","w3","w2"):
                names=[f"{self.prefix}{i}.{p}." for i in used]
                w=np.stack([self.index.read_raw(n+"weight")[0].view("<u4") for n in names])
                s=np.stack([self.index.read_raw(n+"scale")[0] for n in names])
                wm,sm=mx.array(w),mx.array(s)
                mx.eval(wm,sm)
                weights.append((wm,sm,None))
            bank=q.QMMExpertBank(*weights,"mxfp4",pin_gpu=True,token_chunk=self.chunk)
            return bank,local
        def forward(self,xs,idxs,ws,limit):
            bank,local=self.select(idxs)
            return bank.forward(xs,local,ws,limit)
        def backward(self,xs,idxs,ws,cots,limit):
            bank,local=self.select(idxs)
            return bank.backward(xs,local,ws,cots,limit)

    def load(cls,index,layer,n_exp,*,pin_gpu=True,token_chunk=1024):
        if layer in resident:
            return original(index,layer,n_exp,pin_gpu=True,token_chunk=token_chunk)
        return SelectedExperts(index,layer,n_exp,token_chunk)
    q.QMMExpertBank.from_mxfp4_index=classmethod(load)
    return q

def main():
    p=argparse.ArgumentParser()
    p.add_argument("upstream",type=Path);p.add_argument("program");p.add_argument("--resident-layers",default="")
    p.add_argument("--stream-rows",type=Path)
    parallel = p.add_mutually_exclusive_group()
    parallel.add_argument("--expert-peers",type=Path)
    parallel.add_argument("--tp2-expert-pack", type=Path,
                          help="Run the entire MXFP4 training step in a two-rank NCCL world")
    p.add_argument("--reuse-frozen-validation", action="store_true",
                   help="Reuse the frozen stem depth-one validation score within this trainer process")
    before,after=sys.argv[1:],[]
    if "--" in before:
        i=before.index("--");before,after=before[:i],before[i+1:]
    a=p.parse_args(before)
    resident={int(v) for v in a.resident_layers.split(",") if v}
    root=a.upstream.resolve()
    q=install(root,resident)
    if a.expert_peers:
        from expert_peer import install as install_peers
        install_peers(q,json.loads(a.expert_peers.read_text()))
    if a.tp2_expert_pack:
        from tensor_parallel import install as install_tp2
        install_tp2(q, a.tp2_expert_pack)
    if a.stream_rows:
        from stream_entries import install as stream_entries
        stream_entries(a.stream_rows, a.stream_rows.parent/"entries",prefetch=bool(a.expert_peers))
    if a.reuse_frozen_validation:
        from frozen_validation import install as install_frozen_validation
        install_frozen_validation()
    program=root/a.program
    if a.tp2_expert_pack:
        print("Running lockstep TP2 training with NCCL", flush=True)
    else:
        print(f"Serving expert banks from local mapped shards. Resident layers {sorted(resident)}",flush=True)
    sys.path.insert(0,str(program.parent))
    sys.argv=[str(program),*after]
    runpy.run_path(str(program),run_name="__main__")
if __name__=="__main__":main()
