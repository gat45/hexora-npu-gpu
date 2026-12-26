#!/usr/bin/env python3
"""Generate Qwen4 category-boundary fixtures, independently via libpcre2-8."""
import ctypes as C
import ctypes.util
import random
import sys
from pathlib import Path
p = C.CDLL(ctypes.util.find_library("pcre2-8"))
def bind(name, args, rest):
    f = getattr(p,name+"_8"); f.argtypes=args; f.restype=rest; return f
ptr=C.c_void_p; sz=C.c_size_t
compile=bind("pcre2_compile",[C.c_char_p,sz,C.c_uint32,C.POINTER(C.c_int),C.POINTER(sz),ptr],ptr)
md=bind("pcre2_match_data_create_from_pattern",[ptr,ptr],ptr)
match=bind("pcre2_match",[ptr,C.c_char_p,sz,sz,C.c_uint32,ptr,ptr],C.c_int)
vec=bind("pcre2_get_ovector_pointer",[ptr],C.POINTER(sz))
# Semantic grammar, Unicode categories, explicit ASCII case folds.
pattern=rb"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
err=C.c_int(); offset=sz()
# PCRE2_UCP | PCRE2_UTF as declared in pcre2.h
code=compile(pattern,len(pattern),0x00020000|0x00080000,C.byref(err),C.byref(offset),None)
assert code, (err.value,offset.value)
data=md(code,None)
def pieces(s):
    raw=s.encode(); pos=0; result=[]
    while pos<len(raw):
        assert match(code,raw,len(raw),pos,0,data,None)>0
        v=vec(data); a,b=v[0],v[1]; assert a==pos and b>a
        result.append(raw[a:b]); pos=b
    return result
rng=random.Random(236)
chars=list("abcABC123  \r\n\t!?.,'")+["é","中","🙂","\u0301","\u00a0","\u2003","Ⅳ","٢","\u200d","\u2028"]
samples=["The capital of France is","Café e\u0301 123!\r\n  x I'M","I'm we're I'LL","\t\n  abc","foo\u0301👩\u200d💻"]
samples += ["".join(rng.choices(chars,k=rng.randrange(1,70))) for _ in range(int(sys.argv[1]) if len(sys.argv)>1 else 128)]
dst=Path(__file__).resolve().parents[1]/"tests"/"qwen4_boundaries.tsv"
with dst.open("w") as f:
    for s in samples:
        f.write(s.encode().hex()+"\t"+" ".join(x.hex() for x in pieces(s))+"\n")
print(f"{len(samples)} reference fixtures generated")
