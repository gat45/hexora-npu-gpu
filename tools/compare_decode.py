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
p.add_argument("--require-npu",action="store_true")
p.add_argument("--baseline-logits",type=Path); p.add_argument("--candidate-logits",type=Path)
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
    if a.require_npu:
        stats=re.findall(r"^QWEN4_NPU calls=(\d+) fails=(\d+) fallbacks=(\d+) dense_regs=(\d+) dense_calls=(\d+) dense_fails=(\d+)$",s,re.M)
        assert len(stats)==1, f"missing NPU stats: {path}"
        calls,fails,fallbacks,regs,dense,dense_fails=map(int,stats[0])
        assert calls>0 and fails==fallbacks==dense_fails==0, f"NPU failure/fallback: {path}"
    return ast.literal_eval(prompt[0]),tokens,logits,times
old,new=read(a.baseline),read(a.candidate)
for name,x,y in zip(("prompt IDs","generated IDs","logit hashes"),old,new):
    if name!="logit hashes" and x!=y: raise SystemExit(f"FAIL: {name} differ")
    if name=="logit hashes" and x!=y: raise SystemExit("FAIL: logit fingerprints differ; dump full logits and investigate")
print("PASS: prompt IDs, output IDs, finite logit fingerprints identical")
if bool(a.baseline_logits)!=bool(a.candidate_logits): p.error("provide both logits directories")
if a.baseline_logits:
    x=sorted(a.baseline_logits.glob("*.f32le")); y=sorted(a.candidate_logits.glob("*.f32le"))
    expected_names=[f"{step:06}.f32le" for step,_,_ in old[2]]
    assert [f.name for f in x]==expected_names==[f.name for f in y], "incomplete logits dumps"
    values=0
    for f,g in zip(x,y):
        b,c=f.read_bytes(),g.read_bytes()
        assert len(b)>0 and len(b)%4==0 and b==c, f"full logit mismatch {f.name}"
        values+=len(b)//4
    print(f"PASS: {values} full FP32 logits bitwise identical")
else:
    print("NOTE: checksum screening only; provide both --*-logits directories for exact comparison")
t0=statistics.mean(old[3]);t1=statistics.mean(new[3])
print(f"baseline {t0:.3f} ms/token {1000/t0:.3f} tok/s; candidate {t1:.3f} ms/token {1000/t1:.3f} tok/s")
print(f"time reduction {100*(1-t1/t0):.2f}% ; throughput gain {100*(t0/t1-1):.2f}%")
