#!/usr/bin/env python3
"""Fail closed on incomplete runs. Compare dumps separately from timing."""
import argparse, ast, math, re, statistics, struct
from pathlib import Path

def check(ok, msg):
    if not ok:
        raise SystemExit("FAIL: "+msg)

def read(path, require, minimum):
    s=path.read_text()
    def one(pattern):
        found=re.findall("^"+pattern+"$",s,re.M)
        check(len(found)==1, f"{path}: missing/duplicate {pattern}")
        return found[0]
    one("QWEN4_RUN_DONE")
    prompt=ast.literal_eval(one(r"QWEN4_PROMPT_IDS (\[.*\])"))
    check(prompt and all(type(i)==int and i>=0 for i in prompt), "invalid prompt")
    audit,batch,dma,vocab,temp,limit=one(r"HX_MODE audit=(true|false) batch=(true|false) dma=(true|false) vocab=(\d+) temperature=(\S+) max_new=(\d+)")
    check(float(temp)==0 and int(vocab)>0,"expected greedy mode")
    ids=re.findall(r"^QWEN4_GEN_TOKEN step=(\d+) id=(\d+) ",s,re.M)
    hashes=re.findall(r"^QWEN4_LOGITS step=(\d+) hash=([a-f0-9]{16}) finite=(\w+)$",s,re.M)
    steps=re.findall(r"^QWEN4_DECODE_STEP step=(\d+) ms=([\d.]+)$",s,re.M)
    eos=re.findall(r"^QWEN4_EOS step=(\d+)$",s,re.M)
    n=len(ids)
    check(n>=minimum and n<=int(limit) and ((not eos and n==int(limit)) or (eos==[str(n)] and n<int(limit))),"incomplete generation")
    check(all(int(k)==i and int(v)<int(vocab) for i,(k,v) in enumerate(ids)),"bad token index")
    check(len(hashes)==n+len(eos) and all(int(k)==i and f=="true" for i,(k,h,f) in enumerate(hashes)),"missing/nonfinite logits")
    check(len(steps)==len(hashes)-1 and all(int(k)==i and 0<float(v)<math.inf for i,(k,v) in enumerate(steps,1)),"bad decode steps")
    b,d,err,cpu=map(int,one(r"QWEN4_DENSE batches=(\d+) dma=(\d+) errors=(\d+) sensitive_cpu=(\d+)"))
    calls,fails,fb,regs,dense,df=map(int,one(r"QWEN4_NPU calls=(\d+) fails=(\d+) fallbacks=(\d+) dense_regs=(\d+) dense_calls=(\d+) dense_fails=(\d+)"))
    groups,ge=map(int,one(r"QWEN4_BANK groups=(\d+) errors=(\d+)"))
    if "QWEN4_PRED " in s:
        _,pe=map(int,one(r"QWEN4_PRED calls=(\d+) errors=(\d+)"))
        check(pe==0,"predictor errors")
    if "HX_ASYNC " in s:
        check(not re.search(r"^HX_ASYNC .*errors=[1-9]",s,re.M),"asynchronous read error")
    check(not any((err,fails,fb,df,ge)),"error or fallback")
    check((batch=="true")==bool(b) and d==(b if dma=="true" else 0) and (dma=="false" or b>0),"batch/DMA not executed")
    if require: check(calls and dense and regs,"NPU not exercised")
    print(path, "batches",b,"DMA",d,"protected CPU",cpu,"groups",groups)
    phases=re.findall(r"^HX_PHASE pos=(\d+) (.+)$",s,re.M)
    samples={}
    for kind,name,us in re.findall(r"^HX_(MATRIX|BATCH) names?=(\S+) .*?us=(\d+)(?: |$)",s,re.M):
        samples.setdefault((kind,name),[]).append(int(us))
    if samples or phases or "HX_CHUNK " in s:
        check(audit=="true","instrumented timing")
        for (kind,name),values in sorted(samples.items(),key=lambda item:-sum(item[1])):
            print(kind,name,"all positions n",len(values),"sum_us",sum(values),"p95_us",sorted(values)[math.ceil(.95*len(values))-1])
    if phases or "HX_CHUNK " in s:
        chunks=re.findall(r"^HX_CHUNK pos=(\d+) rows=(\d+) predict_us=(\d+)$",s,re.M)
        if "HX_CHUNK " in s:
            check(len(chunks)==len(phases),"missing chunk profile")
        cursor=0
        data=[]
        for i,(pos,line) in enumerate(phases):
            start,rows,pred=map(int,chunks[i]) if chunks else (int(pos),1,0)
            check(int(pos)==start==cursor and 1<=rows<=32,"invalid chunk profile")
            if start>=len(prompt):
                check(rows==1,"batched decode")
                data.append(dict(a.split("=") for a in line.split()))
                data[-1]["predict"]=pred
            else:
                check(start+rows<=len(prompt),"chunk crosses decode")
            cursor+=rows
        check(cursor==len(prompt)+len(steps) and len(data)==len(steps),"incomplete phase profile")
        print("decode mean us",{k:round(statistics.mean(int(d[k]) for d in data),2) for k in ("emb","ple","hc1","core","hc2","moe","head","predict")})
    return (prompt,ids,eos,int(vocab),int(limit)),hashes,[float(v) for _,v in steps],audit,cpu

def verify(folder,hashes,vocab):
    files=sorted(folder.glob("*.f32le"))
    check([f.name for f in files]==[f"{i:06}.f32le" for i in range(len(hashes))],"missing dump")
    for f,(_,digest,_) in zip(files,hashes):
        data=f.read_bytes()
        check(len(data)==4*vocab,f"wrong size {f}")
        h=0xcbf29ce484222325
        for (u,) in struct.iter_unpack("<I",data):
            check(u&0x7f800000!=0x7f800000,"nonfinite dump")
            h=((h^u)*0x100000001b3)&0xffffffffffffffff
        check(h==int(digest,16),f"dump/log disagree {f}")
        yield data

def main():
    p=argparse.ArgumentParser()
    p.add_argument("baseline",type=Path);p.add_argument("candidate",type=Path)
    p.add_argument("--min-tokens",type=int,default=64)
    p.add_argument("--require-npu",action="store_true")
    for key in ["baseline","candidate"]:p.add_argument("--"+key+"-logits",type=Path)
    a=p.parse_args()
    check(a.min_tokens>=2,"need two tokens")
    x,y=[read(f,a.require_npu,a.min_tokens) for f in [a.baseline,a.candidate]]
    check(x[0]==y[0],"prompt, generated IDs, EOS or shape differ")
    if a.baseline_logits or a.candidate_logits:
        check(a.baseline_logits and a.candidate_logits and a.baseline_logits.resolve()!=a.candidate_logits.resolve(),"need distinct paired dumps")
        for i,(l,r) in enumerate(zip(verify(a.baseline_logits,x[1],x[0][3]),verify(a.candidate_logits,y[1],y[0][3]))):
            if l!=r:
                pairs=list(zip(struct.iter_unpack("<f",l),struct.iter_unpack("<f",r)))
                diffs=[abs(u[0]-v[0]) for u,v in pairs]
                raise SystemExit(f"FAIL step={i} max_abs={max(diffs)} rel_l2={math.sqrt(sum(d*d for d in diffs)/max(1e-30,sum(u[0]**2 for u,v in pairs)))}")
        print("PASS complete generated-step FP32 logits bitwise equal")
        return
    check(x[1]==y[1],"logit fingerprints differ")
    check(x[3]==y[3]=="false" and x[4]==y[4],"audit overhead or changed CPU protection, timing rejected")
    before,after=[statistics.mean(z[2]) for z in [x,y]]
    print("Fingerprint screen only. Decode forward timing excl. prefill and sampling")
    print(f"{1000/before:.3f} -> {1000/after:.3f} tok/s; latency reduction {100*(1-after/before):.2f}% throughput gain {100*(before/after-1):.2f}%")
if __name__=="__main__":main()
