"""Keep disjoint frozen expert banks on the two GB10s. Only activations and derivatives cross the link."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import signal
import struct
import sys
import threading
from collections import defaultdict
import time

import mlx.core as mx
import numpy as np

from spark_trainer import mapped_tensor

TYPES = {"bf16": (mx.bfloat16, np.uint16), "f32": (mx.float32, np.float32),
         "i32": (mx.int32, np.int32), "u32": (mx.uint32, np.uint32),
         "f16": (mx.float16, np.float16), "i64": (mx.int64, np.int64)}
MX_NAMES = {m: k for k,(m,_) in TYPES.items()}
MAX_FRAME = 512 << 20
CLIENT_TIME = defaultdict(float)
LAYER_TIME = defaultdict(lambda: defaultdict(float))

def read_into(sock, data):
    view=memoryview(data).cast("B")
    while view:
        n=sock.recv_into(view)
        if n==0:raise EOFError("Peer closed connection")
        view=view[n:]

def send(sock,meta,tensors):
    arrays=[]
    for x in tensors:
        name=MX_NAMES[x.dtype]
        host=np.ascontiguousarray(np.asarray(x.view(mx.uint16) if name=="bf16" else x))
        arrays.append((name,host))
    send_arrays(sock, meta, arrays)

def send_arrays(sock, meta, arrays):
    header=json.dumps([meta,[(k,v.shape) for k,v in arrays]],separators=(",",":")).encode()
    sock.sendall(struct.pack("!I",len(header))+header)
    for _,a in arrays:sock.sendall(memoryview(a).cast("B"))

def receive(sock):
    length=bytearray(4);read_into(sock,length)
    size,=struct.unpack("!I",length)
    if size>16384:raise ValueError("Invalid tensor header")
    header=bytearray(size);read_into(sock,header)
    meta,specs=json.loads(header);arrays=[];total=0
    if len(specs)>128:raise ValueError("Too many tensors")
    for name,shape in specs:
        _,dtype=TYPES[name]
        if len(shape)>4 or any(type(k)!=int or k<0 for k in shape):raise ValueError("Invalid tensor shape")
        total+=math.prod(shape)*np.dtype(dtype).itemsize
        if total>MAX_FRAME:raise ValueError("Expert request exceeds transfer budget")
        a=np.empty(shape,dtype=dtype);read_into(sock,a);arrays.append((name,a))
    return meta,arrays

def gpu(arrays):
    return [mx.array(a).view(TYPES[name][0]) for name,a in arrays]

def binding(index):
    return hashlib.sha256((index.root/"model.safetensors.index.json").read_bytes()).hexdigest()

class Peer:
    def __init__(self,address,port,identity):
        self.address=address;self.port=port;self.identity=identity;self.sock=None
    def connect(self):
        if self.sock is not None:
            return
        deadline = time.monotonic() + 1200
        while True:
            try:
                self.sock=socket.create_connection((self.address,self.port),timeout=10)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        self.sock.settimeout(600)
        self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        send(self.sock,{"binding":self.identity},[])
        reply,_=receive(self.sock)
        if reply.get("binding")!=self.identity:
            raise ValueError("Expert server checkpoint mismatch")
        self.layers=set(reply["layers"])

    def call(self,layer,kind,xs,ids,ws,limit,cots=()):
        self.connect()
        if layer not in self.layers:raise ValueError(f"{self.address} does not own layer {layer}")
        start = time.perf_counter()
        send(self.sock,dict(layer=layer,kind=kind,n=len(xs),limit=limit),[*xs,*ids,*ws,*cots])
        sent = time.perf_counter()
        reply,arrays=receive(self.sock)
        if not reply.get('ok'):raise RuntimeError(f"Expert server error: {reply}")
        out=gpu(arrays)
        end = time.perf_counter()
        metrics = dict(calls=1, send_host_s=sent-start, reply_s=end-sent,
                       server_compute_s=reply["compute_s"], server_queue_s=reply["queue_s"],
                       payload_bytes=sum(x.nbytes for x in (*xs,*ids,*ws,*cots,*out)))
        layer_time = LAYER_TIME[f"{layer}/{kind}"]
        for key, value in metrics.items():
            CLIENT_TIME[key] += value
            layer_time[key] += value
        return out if kind=="forward" else (out[:len(xs)],out[len(xs):])

def install(q,options):
    peers={}
    def load(cls,index,layer,count,*,pin_gpu=True,token_chunk=1024):
        key = str(layer)
        address = options["owners"][key]
        port = options.get("ports", {}).get(key, options["port"])
        endpoint = address, port
        if endpoint not in peers:
            peers[endpoint] = Peer(address, port, binding(index))
        peer = peers[endpoint]
        class Proxy:
            def nbytes(self):return 0
            def forward(self,xs,ids,ws,limit):return peer.call(layer,"forward",xs,ids,ws,limit)
            def backward(self,xs,ids,ws,cots,limit):return peer.call(layer,"backward",xs,ids,ws,limit,cots)
        return Proxy()
    q.QMMExpertBank.from_mxfp4_index=classmethod(load)
    from exl3_mlx import block, loop_sft
    original = loop_sft.LoopSFT.train_step
    def train_step(self):
        CLIENT_TIME.clear()
        LAYER_TIME.clear()
        before = dict(block.PROF)
        capture = str(self.step + 1) == os.getenv("DGPP_TRAIN_NSYS_STEP")
        if capture:
            import ctypes
            cudart = ctypes.CDLL("libcudart.so.13")
            cudart.cudaProfilerStart()
        try:
            result = original(self)
        finally:
            if capture: cudart.cudaProfilerStop()
        result["expert_calls"] = dict(CLIENT_TIME)
        result["expert_layers"] = {key:dict(value) for key,value in LAYER_TIME.items()}
        result["block_profile_s"] = {k: v-before.get(k,0) for k,v in block.PROF.items()}
        return result
    loop_sft.LoopSFT.train_step = train_step
    original_run = loop_sft.LoopSFT.run
    def run(self, until, *, ckpt_every=100, on_step=None):
        for peer in peers.values():
            peer.connect()
        # Upstream saves the checkpoint before validation. Preserve its measurement
        # if a checkpoint-boundary handoff interrupted that validation.
        if self.step and on_step is not None:
            records = (self.out / "log.jsonl").read_text().splitlines()
            events = [json.loads(line) for line in records if line.strip()]
            if not any(e.get("step") == self.step and e.get("event") in ("val", "probe_val") for e in events):
                on_step({"step": self.step})
        requested = False
        def request_checkpoint(signum, frame):
            nonlocal requested
            requested = True
        def after_step(record):
            nonlocal requested
            if requested:
                requested = False
                target = self.out / "ckpt" / f"step-{self.step:06d}"
                if not (target / "state.json").exists():
                    self.log({"event":"ckpt","step":self.step,"dir":str(self.save())})
            if on_step is not None:
                on_step(record)
        previous_handler = signal.signal(signal.SIGUSR1, request_checkpoint)
        try:
            return original_run(self, until, ckpt_every=ckpt_every, on_step=after_step)
        finally:
            signal.signal(signal.SIGUSR1, previous_handler)
    loop_sft.LoopSFT.run = run

class ResidentSelection:
    """Recreate the original compact expert index and gather geometry from resident weights."""
    def __init__(self, bank, factory):
        self.bank = bank
        self.factory = factory

    def nbytes(self):
        return self.bank.nbytes()

    def select(self, ids):
        routes = [np.asarray(idx, dtype=np.int32) for idx in ids]
        used = np.unique(np.concatenate([r.ravel() for r in routes]))
        used = used[used >= 0]
        if not len(used):
            used = np.array([0], dtype=np.int32)
        if len(used) == self.bank.n_exp:
            return self.bank, ids
        local = [mx.array(np.where(r < 0, -1, np.searchsorted(used, r)).astype(np.int32)) for r in routes]
        take = mx.array(used)
        tris = [(w[take], s[take], None) for w,s,_ in self.bank._active_tris()]
        return self.factory(*tris,"mxfp4",pin_gpu=True,token_chunk=self.bank.token_chunk), local

    def forward(self, xs, ids, ws, limit):
        bank, local = self.select(ids)
        return bank.forward(xs,local,ws,limit)

    def backward(self, xs, ids, ws, cots, limit):
        bank, local = self.select(ids)
        return bank.backward(xs,local,ws,cots,limit)

def serve(a):
    sys.path.insert(0,str(a.upstream.resolve()/"src"))
    from exl3_mlx import qmm_moe as q
    q._SafetensorIndex.read_raw=mapped_tensor
    index=q._SafetensorIndex(a.model)
    cfg=json.loads((a.model/"config.json").read_text());cfg=cfg.get("text_config",cfg)
    identity=binding(index)
    layers=sorted(a.layers if a.layers is not None else range(a.first,a.last+1))
    if not layers or len(set(layers)) != len(layers) or any(l < 0 or l >= cfg["num_hidden_layers"] for l in layers):
        raise ValueError("Expert layers must be unique, nonempty and within the model")
    mx.set_cache_limit(1<<30)
    banks={}
    def load():
        for l in layers:
            t=time.monotonic()
            banks[l]=q.QMMExpertBank.from_mxfp4_index(index,l,cfg["n_routed_experts"],pin_gpu=True,token_chunk=1024)
            if l not in a.original_resident:
                banks[l]=ResidentSelection(banks[l],q.QMMExpertBank)
            print(f"Resident layer {l} in {time.monotonic()-t:.2f}s",flush=True)
        index._dgpp_maps.clear()
        mx.clear_cache()
    executor=ThreadPoolExecutor(1)
    executor.submit(load).result()
    profile_calls = 0
    def execute(meta,arrays):
        nonlocal profile_calls
        start = time.perf_counter()
        profile = os.environ.get("DGPP_EXPERT_NSYS_TRIGGER")
        if profile and Path(profile).exists():
            import ctypes
            lib = ctypes.CDLL("libcudart.so.13")
            if profile_calls == 0: lib.cudaProfilerStart()
            profile_calls += 1
        l,k,n=meta["layer"],meta["kind"],meta["n"]
        if not 0<n<=32 or k not in ("forward","backward") or len(arrays)!=n*(3+(k=="backward")):
            raise ValueError("Invalid expert operation")
        values=gpu(arrays)
        xs,ids,ws=values[:n],values[n:2*n],values[2*n:3*n]
        if k=="forward":out=banks[l].forward(xs,ids,ws,meta["limit"])
        else:
            dx,dw=banks[l].backward(xs,ids,ws,values[3*n:],meta["limit"]);out=dx+dw
        # Ensure all kernels have finished on the service's stream before its I/O thread sends the reply.
        mx.eval(*out)
        if profile and profile_calls == 20:
            lib.cudaProfilerStop()
            Path(profile).unlink(missing_ok=True)
            profile_calls = 0
        return out, start, time.perf_counter()-start
    def handle(s):
        with s:
            s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            try:
                m,items=receive(s)
                if items or m.get('binding')!=identity:return
                send(s,dict(binding=identity,layers=layers),[])
                while True:
                    meta,arrays=receive(s)
                    queued = time.perf_counter()
                    out, start, elapsed = executor.submit(execute,meta,arrays).result()
                    send(s,{"ok":True, "queue_s":start-queued, "compute_s":elapsed},out)
            except (EOFError,ConnectionResetError,BrokenPipeError):return
            except Exception as e:
                print(f"Peer request failed: {e!r}",flush=True)
                send(s,{"error":str(e)},[])
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind((a.bind,a.port));server.listen(6)
        a.ready.write_text(json.dumps(dict(layers=layers,binding=identity,active_bytes=mx.get_active_memory()))+"\n")
        while True:
            sock,addr=server.accept()
            if addr[0] in {a.bind,a.peer,'127.0.0.1'}:threading.Thread(target=handle,args=(sock,),daemon=True).start()
            else:sock.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("upstream","model","ready"):p.add_argument(k,type=Path)
    for k in ("first","last","port"):p.add_argument(k,type=int)
    p.add_argument("bind");p.add_argument("peer")
    p.add_argument("--layers",type=int,nargs="+",help="Explicit owned layers, overriding the first/last range")
    p.add_argument("--original-resident",type=int,nargs="*",default=[24,25,26,27])
    serve(p.parse_args())
