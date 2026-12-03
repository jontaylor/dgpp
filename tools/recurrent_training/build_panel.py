"""Freeze shared training, development and unopened evaluation prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from workload import key, short_case, tool_case

def readlines(p):
    with p.open() as f:return [json.loads(line) for line in f]

def save_lines(p,rows):
    p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))

def main():
    ap=argparse.ArgumentParser()
    for n in ("upstream","tokenizer","inputs","suite","overnight","out"):ap.add_argument(n,type=Path)
    ap.add_argument("--qualification",action="store_true");ap.add_argument("--exclude-manifest",type=Path)
    a=ap.parse_args()
    sys.path[:0]=[str(a.upstream/"src"),str(a.upstream/"tools")]
    from exl3_mlx.dsv41_turns import TurnEncoder, conversation_row
    from loop_decontam import Index
    enc=TurnEncoder(a.tokenizer)
    known=[]
    fixtures=a.suite/'runs/dgpp-1017-screen-20261202'
    for source,file in [('ifbench',fixtures/'ifbench-export.jsonl'),('arc',fixtures/'arc-export.jsonl'),('world',a.suite/'benchmarks/finite-world/solver/prompts.jsonl'),('coding',a.overnight/'lcb/problems_lcb60_plus.jsonl')]:
        for r in readlines(file):
            known.append(dict(bench=source,id=r.get("id",r.get("question_id")),text=r.get("prompt") or r.get("question_content") or str(r)))
    ix=Index(known)
    a.out.mkdir(parents=True,exist_ok=False)
    candidates=[]
    if a.qualification:
        candidates=[short_case(i) for i in range(6)]+[tool_case(8)]
        verified=readlines(a.inputs/'data/verified-code.jsonl')
        candidates.append(min((r for r in verified if r['passed']),key=lambda r:r['estimated_tokens']))
    else:
        coding=[]
        for file in [a.inputs/'data/verified-code.jsonl',*sorted((a.inputs/'data').glob('shard*/verified-code.jsonl'))]:
            coding.extend(r for r in readlines(file) if r['passed'])
        candidates=sorted(coding,key=lambda r:key(r['id']))
        direct=pq.read_table(a.inputs/'sources/instruction.parquet',columns=['id','messages']).to_pylist()
        topics=('recipe','garden','plant','music','sport','story','poem','mathemat','geometry','travel','baking','painting','literature','recycling')
        for r in sorted(direct,key=lambda r:key(r['id'])):
            if len(r['messages'])!=2 or not any(t in r['messages'][0]['content'].lower() for t in topics):continue
            if len(r['messages'][1]['content'])>5400:continue
            candidates.append(dict(id=r['id'],group=r['id'],family='direct',messages=r['messages'],effort=None))
            if len(candidates)>=len(coding)+600:break
        candidates += [short_case(i) for i in range(640)]+[tool_case(i) for i in range(512)]
    limits={'coding':440,'direct':360,'short':480,'tools':384}
    token_limits={'coding':850000,'direct':180000,'short':80000,'tools':330000}
    counts,tokens=Counter(),Counter();splits={'train':[],'dev':[],'test':[]}
    excluded={(r["family"],str(r["group"])) for r in readlines(a.exclude_manifest)} if a.exclude_manifest else set()
    seen=set();meta=[];dropped=[];arrays={};test_cases=[]
    for j,r in enumerate(candidates):
        family=r['family']
        if (family,str(r['group'])) in excluded:continue
        if counts[family]>=limits[family] or tokens[family]>=token_limits[family]:continue
        chat=r['messages'];prompt=chat[0]['content']
        ph=key(" ".join(prompt.lower().split()))
        if ph in seen:continue
        text=" ".join((m.get('content') or '')+' '+(m.get('reasoning_content') or '') for m in chat)
        if ix.hits(text,None,.2):dropped.append(r['id']);continue
        row=conversation_row(enc,chat,r.get('tools'),thinking=r['effort'] is not None,effort=r['effort'])
        n=len(row['input_ids'])-1
        if n>8192 or row['truncated'] or (not a.qualification and tokens[family]+n>token_limits[family]):continue
        if row['mode']=='think':
            assert len(row['think_spans'])==row['turns_supervised']
            assert all(row['input_ids'][hi]==128822 and row['loss_mask'][hi] for _,hi in row['think_spans'])
        seen.add(ph);counts[family]+=1;tokens[family]+=n
        fold=int(key(family+'/'+str(r['group']))[:8],16)%100
        split=('dev' if j==0 else 'train') if a.qualification else ('test' if fold<8 else 'dev' if fold<14 else 'train')
        ident=key(r['id'])[:24]
        row.update(id=ident,key=ident,src_id=r['id'],source=family,kind='sup',group=str(r['group']))
        splits[split].append(row)
        if split=='test':test_cases.append({k:v for k,v in r.items() if k in ('id','family','group','effort','tools','messages')})
        if split!='test':arrays['row_'+ident]=np.asarray(row['input_ids'][:-1],dtype='<i8')
        meta.append(dict(id=r['id'],group=r['group'],family=family,split=split,tokens=n,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    for split in splits:splits[split].sort(key=lambda r:key(r['src_id']))
    for k in ('train','dev','test'):save_lines(a.out/(k+'.jsonl'),splits[k])
    # The upstream trainer holds out the first val_rows supervised rows.
    rows=splits['dev']+splits['train']
    save_lines(a.out/'rows.jsonl',rows)
    np.savez(a.out/'rows.npz',**arrays)
    assert len(arrays)==len(rows)
    assert not ({(r['source'],r['group']) for r in splits['train']}&{(r['source'],r['group']) for r in splits['dev']+splits['test']})
    manifests={'rows_sha256':hashlib.sha256((a.out/'rows.jsonl').read_bytes()).hexdigest(),'pass':True,'check':'upstream 13-gram containment at 0.2 over prompt and assistant text','bench_items':len(known),'bench_sha256':hashlib.sha256(json.dumps(known,sort_keys=True).encode()).hexdigest(),'dropped_ids':dropped}
    (a.out/'rows.decontam.json').write_text(json.dumps(manifests,indent=2)+'\n')
    save_lines(a.out/'sample-manifest.jsonl',meta)
    save_lines(a.out/'evaluation-cases.jsonl',test_cases)
    summary={'split_counts':{k:dict(Counter(r['source'] for r in v)) for k,v in splits.items()},'tokens':dict(tokens),'val_rows':len(splits['dev']),'train_rows':len(splits['train']),'test_rows':len(splits['test']),'source_hash':manifests['rows_sha256'],'qualification':a.qualification}
    (a.out/'panel.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
