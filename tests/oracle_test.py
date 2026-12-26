from pathlib import Path
import tempfile, subprocess,struct,sys
script=Path(__file__).resolve().parents[1]/"tools/compare_decode.py"
def invoke(ok,*extra):
    r=subprocess.run([sys.executable,"-O",str(script),str(a),str(b),"--min-tokens","2","--require-npu",*extra],capture_output=True,text=True)
    if (r.returncode==0)!=ok:raise RuntimeError((r.stdout,r.stderr))
with tempfile.TemporaryDirectory() as td:
    root=Path(td);a=root/"a";b=root/"b";left=root/"old";right=root/"new"
    left.mkdir();right.mkdir()
    raw=struct.pack("<ff",1,2)
    h=0xcbf29ce484222325
    for (u,) in struct.iter_unpack("<I",raw):h=((h^u)*0x100000001b3)&0xffffffffffffffff
    s=f"""HX_MODE audit=false batch=true dma=true vocab=2 temperature=0 max_new=2
QWEN4_PROMPT_IDS [1]
QWEN4_GEN_TOKEN step=0 id=1 text=x
QWEN4_GEN_TOKEN step=1 id=1 text=x
QWEN4_LOGITS step=0 hash={h:016x} finite=true
QWEN4_LOGITS step=1 hash={h:016x} finite=true
QWEN4_DECODE_STEP step=1 ms=2
QWEN4_DENSE batches=2 dma=2 errors=0 sensitive_cpu=2
QWEN4_NPU calls=3 fails=0 fallbacks=0 dense_regs=2 dense_calls=2 dense_fails=0
QWEN4_BANK groups=2 errors=0
QWEN4_RUN_DONE
"""
    a.write_text(s);b.write_text(s);invoke(True)
    for old,new in [('step=1 ms','step=2 ms'),('finite=true','finite=false'),('fallbacks=0','fallbacks=1'),('audit=false','audit=true'),('dma=2','dma=0'),('QWEN4_RUN_DONE',''),('max_new=2','max_new=4'),('errors=0','errors=1')]:
        b.write_text(s.replace(old,new));invoke(False)
    b.write_text(s)
    for d in [left,right]:
        for i in [0,1]:(d/f"{i:06}.f32le").write_bytes(raw)
    args=['--baseline-logits',str(left),'--candidate-logits',str(right)]
    invoke(True,*args)
    (right/"000001.f32le").write_bytes(raw[:-1]);invoke(False,*args)
    (right/"000001.f32le").write_bytes(struct.pack("<ff",1,3));invoke(False,*args)
    profile=s.replace("audit=false","audit=true").replace("IDS [1]","IDS [1,2,3]")
    phase="emb=1 ple=1 hc1=1 core=1 hc2=1 moe=1 head=1"
    profile+=f"HX_CHUNK pos=0 rows=3 predict_us=0\nHX_PHASE pos=0 {phase}\n"
    profile+=f"HX_CHUNK pos=3 rows=1 predict_us=2\nHX_PHASE pos=3 {phase}\n"
    (right/"000001.f32le").write_bytes(raw)
    a.write_text(profile);b.write_text(profile);invoke(True,*args)
    b.write_text(profile.replace("rows=3","rows=4"));invoke(False,*args)
    print("oracle: 3 positive cases and 11 rejection cases passed")
