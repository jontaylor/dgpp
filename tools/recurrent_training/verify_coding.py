"""Select executed Python solutions from a pinned Open-R1 Codeforces-CoTs shard.

The host never executes the solution. Each candidate gets a fresh offline
container, no mounts, a read-only root, and a size-limited scratch directory.
"""
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

REVISION = "39ac85c150806230473c70ad72c31f6232fe3f41"
IMAGE = "python:3.11-slim-bookworm"
CHECK = """
import json, os, resource, subprocess, sys, tempfile
def limit():
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576,1048576))
    resource.setrlimit(resource.RLIMIT_CPU, (3,3))
case=json.load(sys.stdin)
for i,(text,expected) in enumerate(case["tests"]):
    with tempfile.TemporaryFile() as f:
        try:
            p=subprocess.run([sys.executable,"-I","-c",case["code"]],input=text.encode(),stdout=f,stderr=subprocess.DEVNULL,timeout=4,preexec_fn=limit)
        except subprocess.TimeoutExpired:
            sys.exit(2)
        f.seek(0)
        if p.returncode or f.read().split()!=expected.encode().split():
            sys.exit(3)
"""
def order(key):
    return hashlib.sha256(("dgpp-adapter-coding-v1/"+key).encode()).hexdigest()

def candidates(path, tokenizer):
    fields = ["id","contest_id","contest_start_year","title","description","prompt","generation","finish_reason","problem_type","public_tests","private_tests"]
    selected = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=fields):
        for r in batch.to_pylist():
            if r["finish_reason"]!="stop" or r["problem_type"]!="diff" or r["contest_start_year"]>2022:
                continue
            raw=(r["generation"] or "").strip()
            if not raw.startswith("<think>") or raw.count("</think>")!=1:
                continue
            thinking,answer=raw[len("<think>"):].split("</think>")
            blocks=re.findall(r"```(?:python3?|py)\s*\n(.*?)```",answer,re.S|re.I)
            if len(blocks)!=1 or not thinking.strip():
                continue
            tests=[]; private=0
            for field in ("public_tests","private_tests"):
                group=r[field] or {}
                before=len(tests)
                for x,y in zip(group.get("input",[]),group.get("output",[]),strict=True):
                    if len(x)+len(y)<=65536 and (x,y) not in tests:
                        tests.append((x,y))
                    if len(tests)-before>=3:break
                if field=="private_tests":private=len(tests)-before
            if private==0 or len(tests)<3:continue
            length=len(tokenizer.encode(r["prompt"]+raw,add_special_tokens=False).ids)
            if 256<=length<=7000:
                msg=[dict(role="user",content=r["prompt"]),dict(role="assistant",reasoning_content=thinking.strip(),content=answer.strip())]
                selected.append(dict(id="cf/"+r["id"],family="coding",group=r["contest_id"],estimated_tokens=length,
                    messages=msg,effort=75,code=blocks[0],tests=tests,private=private))
    return sorted(selected,key=lambda r:order(r["id"]))

def verify(row, image):
    cmd=["docker","run","--rm","-i","--network=none","--read-only","--user=65534:65534","--cap-drop=ALL","--security-opt=no-new-privileges","--pids-limit=32","--cpus=1","--memory=384m","--memory-swap=384m","--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=8m",image,"python3","-I","-c",CHECK]
    p=subprocess.run(cmd,input=json.dumps({"code":row["code"],"tests":row["tests"]}),capture_output=True,text=True,timeout=60)
    if p.returncode not in (0,2,3):raise RuntimeError(f"verification infrastructure exit {p.returncode}: {p.stderr[-200:]}")
    record={k:v for k,v in row.items() if k not in ("tests","code")}
    record.update(passed=p.returncode==0,tests=len(row["tests"]),tests_sha256=hashlib.sha256(json.dumps(row["tests"]).encode()).hexdigest(),
        code_sha256=hashlib.sha256(row["code"].encode()).hexdigest(),source_revision=REVISION,grader_image=image)
    return record

def main():
    ap=argparse.ArgumentParser();ap.add_argument("parquet",type=Path);ap.add_argument("tokenizer",type=Path);ap.add_argument("out",type=Path);ap.add_argument("--limit",type=int,default=640);ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    image=subprocess.check_output(["docker","image","inspect","-f","{{.Id}}",IMAGE],text=True).strip()
    rows=candidates(a.parquet,Tokenizer.from_file(str(a.tokenizer)))
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/"verified-code.jsonl"
    saved={r["id"]:r for r in map(json.loads,path.open())} if path.exists() else {}
    pending=[r for r in rows if r["id"] not in saved]
    print(f"{len(rows)} eligible distinct candidate records; {len(saved)} already verified",flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool,path.open("a",buffering=1) as log:
        for offset in range(0,len(pending),a.workers):
            if sum(r["passed"] for r in saved.values())>=a.limit:break
            for r in pool.map(lambda x:verify(x,image),pending[offset:offset+a.workers]):
                log.write(json.dumps(r)+"\n");saved[r["id"]]=r
    n=sum(r["passed"] for r in saved.values())
    print(f"{n} passed of {len(saved)} checked",flush=True)
    if not n:raise RuntimeError("No verified coding rows")
if __name__=="__main__":main()
