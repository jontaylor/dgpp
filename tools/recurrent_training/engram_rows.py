"""Read the deployed DGPP Engram model exactly, expanding its FP4 codes to FP8 containers."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

# All sixteen E2M1 codes are exactly representable in E4M3. Preserve signed zero.
MAG=np.array([0x00,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c],dtype='u1')
LUT=np.concatenate([MAG,MAG|128])

def tensors(model, index, name):
    f=model/index[name]
    with f.open('rb') as stream:
        n,=struct.unpack('<Q',stream.read(8)); meta=json.loads(stream.read(n))[name]
    a,b=meta['data_offsets']
    assert b-a==int(np.prod(meta['shape'])) and n+8+b<=f.stat().st_size
    return np.memmap(f,dtype='u1',mode='r',offset=n+8+a,shape=tuple(meta['shape'])),meta['dtype']

def main():
    ap=argparse.ArgumentParser()
    for n in ('model','plan','output'):ap.add_argument(n,type=Path)
    a=ap.parse_args()
    doc=json.loads((a.model/'config.json').read_text());cfg=doc.get('text_config',doc)
    qc=doc['quantization_config'];assert qc['engram_embed_quant']=='mxfp4' and qc['engram_embed_block_size']==32
    idx=json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map'];plan=json.loads(a.plan.read_text())
    a.output.mkdir(parents=True,exist_ok=True);digests={}
    for k in cfg['engram_layer_ids']:
        base=f'layers.{k}.engram.embed.'
        w,wt=tensors(a.model,idx,base+'weight');s,st=tensors(a.model,idx,base+'scale')
        assert wt=='U8' and st=='F8_E8M0' and w.shape==(len(s),128) and s.shape[1]==8
        ids=np.array(plan[str(k)],dtype='int64');assert np.all(np.diff(ids)>0) and ids[0]>=0 and ids[-1]<len(w)
        out=a.output/f'engram_L{k}.bin';tmp=out.with_suffix('.pending');h=hashlib.sha256()
        with tmp.open('wb') as f:
            for start in range(0,len(ids),32768):
                take=ids[start:start+32768];packed=w[take]
                batch=np.empty((len(take),264),dtype='u1')
                batch[:,:256:2]=LUT[packed&15];batch[:,1:256:2]=LUT[packed>>4];batch[:,256:]=s[take]
                h.update(batch);f.write(batch)
        tmp.replace(out);digests[str(k)]={'rows':len(ids),'sha256':h.hexdigest()}
    (a.output/'table_identity.json').write_text(json.dumps({'source':'DGPP deployed MXFP4 Engram tables','lossless_expansion':'E2M1 to E4M3; E8M0 scales retained','plan_sha256':hashlib.sha256(a.plan.read_bytes()).hexdigest(),'tables':digests},indent=2)+'\n')
if __name__=='__main__':main()
