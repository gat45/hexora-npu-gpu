#!/usr/bin/env python3
"""Independent DFlash2 draft model probe (separate from native decoding).

Reads only the GGUF header (metadata + tensor table) and reports DFlash2
architecture facts needed for a separate speculative decoder:
5 draft layers, block_size 8, target layers, selector rank/top-k, conv kernel,
sliding window and draft tensor names/shapes.  Never edits weights/backups.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, data: bytes):
        self.b = data
        self.o = 0

    def take(self, n: int) -> bytes:
        if self.o + n > len(self.b):
            raise EOFError("truncated GGUF header")
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def string(self): return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t: int):
        if t == 8:
            return self.string()
        if t == 9:
            at = self.u32(); n = self.u64()
            return [self.value(at) for _ in range(n)]
        if t in _SCALAR:
            fmt = _SCALAR[t]
            return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
        raise ValueError(f"unsupported GGUF value type {t}")


def parse_header(data: bytes) -> dict:
    r = Reader(data)
    magic = r.take(4)
    if magic != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kv = {}
    for _ in range(n_kv):
        k = r.string(); t = r.u32(); kv[k] = r.value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ty = r.u32(); off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": ty, "offset": off})
    return {"version": version, "kv": kv, "tensors": tensors}


def plan_from_header(h: dict) -> dict:
    kv = h["kv"]
    arch = kv.get("general.architecture")
    if arch != "dflash":
        raise ValueError(f"expected dflash architecture, got {arch!r}")
    target = kv.get("dflash.target_layers", [])
    names = [t["name"] for t in h["tensors"]]
    draft_layers = sorted({int(n.split(".")[1]) for n in names
                           if n.startswith("blk.") and n.split(".")[1].isdigit()})
    return {
        "architecture": arch,
        "draft_layers": int(kv.get("dflash.block_count", 0)),
        "tensor_layer_indices": draft_layers,
        "block_size": int(kv.get("dflash.block_size", 0)),
        "embedding_length": int(kv.get("dflash.embedding_length", 0)),
        "ffn_length": int(kv.get("dflash.feed_forward_length", 0)),
        "heads": int(kv.get("dflash.attention.head_count", 0)),
        "heads_kv": int(kv.get("dflash.attention.head_count_kv", 0)),
        "key_length": int(kv.get("dflash.attention.key_length", 0)),
        "value_length": int(kv.get("dflash.attention.value_length", 0)),
        "selector_rank": int(kv.get("dflash.selector_rank", 0)),
        "selector_top_k": int(kv.get("dflash.selector_top_k", 0)),
        "conv_kernel": int(kv.get("dflash.conv_kernel_size", 0)),
        "conv_group": int(kv.get("dflash.conv_group_size", 0)),
        "sliding_window": int(kv.get("dflash.attention.sliding_window", 0)),
        "causal": bool(kv.get("dflash.attention.causal", False)),
        "target_layers": [int(v) for v in target],
        "logit_scale": float(kv.get("dflash.logit_scale", 1.0)),
        "tensor_count": len(h["tensors"]),
        "tensor_names_sample": names[:12],
        # DFlash is a separate speculative draft path; it must never become
        # the default native decoder.
        "integration": "separate_draft_module",
        "metadata_complete": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-bytes", type=int, default=64 << 20)
    args = ap.parse_args()
    with args.gguf.open("rb") as f:
        data = f.read(args.max_bytes)
    try:
        plan = plan_from_header(parse_header(data))
    except EOFError:
        print("header larger than --max-bytes or truncated", file=sys.stderr)
        return 2
    text = json.dumps(plan, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
