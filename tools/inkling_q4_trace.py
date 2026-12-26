#!/usr/bin/env python3
"""Replay Hexora's real router CSV using the user's Inkling cache simulator.
No hard-coded Inkling 24-layer/48-execution assumption: actual layer count and
physical bytes per expert must be provided. No model weights are modified.
"""
import argparse
import importlib.util
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inkling",type=Path,required=True,help="Inkling checkout root")
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--layers",type=int,required=True)
    p.add_argument("--expert-bytes",type=int,required=True)
    p.add_argument("--slots",type=int,nargs="+",default=[256,512,1024])
    a=p.parse_args()
    if a.layers<=0 or a.expert_bytes<=0 or any(s<0 for s in a.slots):p.error("invalid size")
    script=a.inkling/"tools/inkling-profiler/inkling_expert_cache.py"
    spec=importlib.util.spec_from_file_location("inkling_cache",script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=module.load_trace(a.trace)
    if not rows or any(l<0 or l>=a.layers or e<0 for l,e in rows):p.error("empty or invalid trace")
    module.N_LAYERS=a.layers
    for s in a.slots:
        for policy in ("lru","lfu","layer"):
            r=module.simulate(rows,s*a.expert_bytes,a.expert_bytes,policy)
            print(json.dumps({"slots":s,"policy":policy,"expert_bytes":a.expert_bytes,**r}))
if __name__=="__main__":main()
