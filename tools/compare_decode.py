#!/usr/bin/env python3
"""Compare logs from identical prompts and weights, with distinct old/new DSP skeletons."""
import argparse
import ast
import re
import statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("baseline",type=Path); p.add_argument("candidate",type=Path)
p.add_argument("--min-tokens",type=int,default=64)
a=p.parse_args()
def read(path):
    s=path.read_text()
    prompt=re.findall(r"^QWEN4_PROMPT_IDS (\[.*\])$",s,re.M)
    assert len(prompt)==1 and "QWEN4_RUN_DONE" in s, f"incomplete run: {path}"
    tokens=[(int(i),int(t)) for i,t in re.findall(r"^QWEN4_GEN_TOKEN step=(\d+) id=(\d+)",s,re.M)]
    logits=[(int(i),h,finite) for i,h,finite in re.findall(r"^QWEN4_LOGITS step=(\d+) hash=([0-9a-f]+) finite=(\w+)",s,re.M)]
    times=[float(v) for v in re.findall(r"^QWEN4_DECODE_STEP step=\d+ ms=([\d.]+)",s,re.M)]
    assert len(tokens)>=a.min_tokens and len(times)>=a.min_tokens-1, f"insufficient decode: {path}"
    assert len(logits)>=len(tokens) and all(f=="true" for _,_,f in logits), f"nonfinite/missing logits: {path}"
    return ast.literal_eval(prompt[0]),tokens,logits,times
old,new=read(a.baseline),read(a.candidate)
for name,x,y in zip(("prompt IDs","generated IDs","logit hashes"),old,new):
    if name!="logit hashes" and x!=y: raise SystemExit(f"FAIL: {name} differ")
    if name=="logit hashes" and x!=y: raise SystemExit("FAIL: logit fingerprints differ; dump full logits and investigate")
print("PASS: prompt IDs, output IDs, finite logit fingerprints identical")
t0=statistics.mean(old[3]);t1=statistics.mean(new[3])
print(f"baseline {t0:.3f} ms/token {1000/t0:.3f} tok/s; candidate {t1:.3f} ms/token {1000/t1:.3f} tok/s")
print(f"time reduction {100*(1-t1/t0):.2f}% ; throughput gain {100*(t0/t1-1):.2f}%")
