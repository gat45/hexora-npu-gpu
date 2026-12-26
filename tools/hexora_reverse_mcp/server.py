#!/usr/bin/env python3
"""MCP server: Hexora reverse-engineering copilot (MobiInfer 0.5.12).

Stdio JSON-RPC 2.0 (MCP compatible). Exposes the reverse knowledge base:
master maps, opcode dispatch v81, symbol index (Ghidra + Hexagon asm),
targeted code search and evidence reading. Read-only.
"""
import json, os, re, sys, glob, gzip, io, itertools
from pathlib import Path

ROOT = str(Path(os.environ.get("HEXORA_REVERSE_ROOT", Path(__file__).resolve().parents[2] / "reverse")).resolve())
HERE = os.path.dirname(os.path.abspath(__file__))
SYMS = os.path.join(HERE, "symbols.json")
GHIDRA = os.path.join(ROOT, "mobiinfer-0.5.12", "ghidra-decompiled")
DISASM = str(Path(ROOT) / "disasm" if (Path(ROOT) / "disasm").is_dir() else Path(ROOT) / "reverse" / "disasm")
DOC_DIR = str(Path(ROOT) / "reverse" if (Path(ROOT) / "reverse").is_dir() else Path(ROOT))
KEY_GHIDRA = ["libggml-hexagon.c", "libllama.c", "libmobiinfer.c",
              "libggml-htp-v81.c", "libggml-htp-img-v81.c"]
KEY_ASM = [os.path.join(DISASM, "hexagon", "libggml-htp-v81.asm"),
           os.path.join(DISASM, "hexagon", "libggml-htp-img-v81.asm"),
           os.path.join(DISASM, "arm64", "libggml-hexagon.asm"),
           os.path.join(DISASM, "arm64", "libllama.asm"),
           os.path.join(DISASM, "arm64", "libmobiinfer.asm")]

def bounded_path(base, name):
    root = Path(ROOT).resolve()
    p = (Path(base) / name).resolve()
    if not p.is_relative_to(root):
        return None
    return p

def candidates(base, name):
    for suffix in ("", ".gz") if not name.endswith(".gz") else ("",):
        p = bounded_path(base, name + suffix)
        if p and p.is_file():
            yield p

def open_text(path):
    # Gzip disassembly is commonly UTF-16 LE from Windows PowerShell.
    b = gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")
    magic = b.peek(4) if hasattr(b, "peek") else b.read(4)
    if not hasattr(b, "peek"):
        b.seek(0)
    enc = "utf-16" if magic[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return io.TextIOWrapper(b, encoding=enc, errors="replace")

def snippet(path, line, span):
    line = max(1, int(line))
    span = min(2000, max(0, int(span)))
    with open_text(path) as f:
        return "\n".join(x.rstrip("\r\n") for x in itertools.islice(f, line-1, line-1+span))

def source_files(name):
    for base in (GHIDRA, ROOT, os.path.join(DISASM, "hexagon"), os.path.join(DISASM, "arm64")):
        yield from candidates(base, name)

OPCODES = {
    0:"op_binary",1:"op_binary",2:"op_binary",27:"op_binary(op_add_id)",
    3:"op_matmul_impl",7:"op_matmul_impl",4:"op_matmul_id_impl",
    5:"op_matmul_nx_impl",6:"op_matmul_id_nx",8:"op_unary",9:"op_unary",
    10:"op_unary",11:"op_unary",12:"op_unary",13:"op_unary",14:"op_unary",
    15:"op_unary",16:"op_unary",17:"op_unary",18:"op_unary",19:"op_unary",
    20:"op_unary",21:"op_unary",22:"op_glu",23:"op_glu",24:"op_glu",25:"op_glu",
    26:"execute_op_softmax_f32",28:"execute_op_rope_f32",29:"op_flash_attn_ext",
    30:"op_set_rows",31:"op_get_rows",32:"op_unary",33:"op_cpy",34:"op_cpy",
    35:"op_sort_common",36:"op_sort_common",37:"op_unary",38:"op_unary",39:"op_sum",
    40:"op_sum_rows",41:"op_ssm_conv_f32",42:"op_repeat",43:"op_cumsum_f32",
    44:"op_fill",45:"op_diag_f32",46:"op_solve_tri",47:"op_unary",
    48:"op_gated_delta_net",49:"op_unary",50:"op_pad",51:"op_unary",52:"op_concat",
    53:"op_unary",54:"op_unary",55:"op_im2col",56:"op_conv_2d",57:"op_conv_2d_dw",
    58:"op_repeat",59:"op_allreduce",60:"op_allreduce",61:"op_glu",62:"op_get_rows",
    63:"execute_op_roll_f32",64:"op_argmax",65:"op_unary",66:"op_glu",67:"op_pool_2d",
    68:"op_pool_2d",69:"op_unary",70:"op_im2col_3d",71:"op_unary",72:"op_glu",
    73:"op_glu",74:"op_unary",75:"op_unary",76:"op_upscale",77:"op_conv_2d",
    78:"op_dsv4_hc_pre",79:"op_dsv4_hc_post",80:"op_top_k_mask",
    81:"op_lightning_indexer",82:"op_matmul_id_impl",83:"op_matmul_id_nx",
    84:"op_matmul_id_impl",85:"op_matmul_id_registry",86:"op_matmul_id_chunks",
    87:"op_matmul_id_nx",88:"ERROR/HAP_debug",89:"ERROR/HAP_debug",
}

def load_symbols():
    if os.path.exists(SYMS):
        try:
            return json.load(open(SYMS, encoding="utf-8"))
        except Exception:
            pass
    return build_symbols()

def build_symbols():
    out = {}
    # Ghidra: /* name @ addr */
    pat = re.compile(r"^/\*\s*([^\n@]+?)\s*@\s*([0-9a-fA-F]+)\s*\*/")
    for fn in KEY_GHIDRA:
        p = next(source_files(fn), None)
        if p is None:
            continue
        cur = None
        with open_text(p) as f:
            for i, line in enumerate(f, 1):
                m = pat.match(line)
                if m:
                    name, addr = m.group(1).strip(), m.group(2)
                    if name.startswith("FUN_") or name.startswith("thunk_"):
                        continue
                    cur = name
                    e = out.setdefault(name, {"kind": "ghidra", "file": fn, "addr": addr})
                    if "line" not in e:
                        e["line"] = i + 1
    # Hexagon asm labels
    for path in KEY_ASM:
        p = next(candidates(os.path.dirname(path), os.path.basename(path)), None)
        if p is None:
            continue
        base = os.path.basename(p)
        with open_text(p) as f:
            for i, line in enumerate(f, 1):
                m = re.match(r"^([0-9a-f]+)\s+<([^>+]+)>:", line)
                if not m:
                    continue
                name, addr = m.group(2), m.group(1)
                e = out.setdefault(name, {"kind": "asm", "file": base, "addr": addr, "line": i})
                if "asm" not in e:
                    e["asm"] = {"file": base, "line": i, "addr": addr}
    return out

SYMBOLS = None

def ensure_syms():
    global SYMBOLS
    if SYMBOLS is None:
        SYMBOLS = load_symbols()
    return SYMBOLS

def docs_index():
    res = {}
    for p in glob.glob(os.path.join(DOC_DIR, "*.md")):
        try:
            path = bounded_path(DOC_DIR, os.path.basename(p))
            if path:
                with open_text(path) as f:
                    res[os.path.basename(p)] = f.read()
        except Exception:
            pass
    return res

def tool_reverse_map(args):
    doc = args.get("doc") or "MOBIINFER_0.5.12_MASTER_REVERSE.md"
    if not doc.endswith(".md") or "/" in doc or "\\" in doc or ".." in doc:
        return "invalid doc"
    p = bounded_path(DOC_DIR, doc)
    if p is None or not p.is_file():
        return "not found: " + doc
    with open_text(p) as f:
        txt = f.read()
    lim = int(args.get("max_chars", 20000))
    return txt[:lim] + ("\n...[truncated]" if len(txt) > lim else "")

def tool_search_docs(args):
    q = str(args.get("query", "")).lower()
    lim = int(args.get("limit", 20))
    hits = []
    if not q:
        return "empty query"
    for name, txt in docs_index().items():
        lines = txt.splitlines()
        for i, line in enumerate(lines, 1):
            if q in line.lower():
                ctx = "\n".join(lines[max(0, i - 2):min(len(lines), i + 2)])
                hits.append(f"[{name}:{i}]\n{ctx}\n")
                if len(hits) >= lim:
                    return "\n---\n".join(hits)
    return "\n---\n".join(hits) if hits else "no match"

def snippet_ghidra(fname, line, span=60):
    p = next(source_files(fname), None)
    return snippet(p, line, span) if p else "source missing: " + fname

def snippet_asm(fname, line, span=60):
    p = next(source_files(fname), None)
    return snippet(p, line, span) if p else "asm file missing: " + fname

def tool_find_symbol(args):
    name = str(args.get("name", "")).strip()
    if not name:
        return "empty name"
    syms = ensure_syms()
    exact = name in syms
    matches = [n for n in syms if n == name] if exact else [n for n in syms if name.lower() in n.lower()][:20]
    if not matches:
        return "symbol not found: " + name
    chunks = []
    for n in matches[:5]:
        e = syms[n]
        parts = [f"## {n}  addr=0x{e.get('addr','?')}  kind={e.get('kind')}"]
        if e.get("file") and e.get("kind") == "ghidra":
            parts.append(f"ghidra {e['file']} line {e.get('line')}")
            if args.get("snippet", True):
                parts.append(snippet_ghidra(e["file"], e.get("line", 1), int(args.get("span", 50))))
        if e.get("kind") == "asm" and "asm" not in e and e.get("file"):
            parts.append(f"asm {e['file']} line {e.get('line')}")
            if args.get("snippet", True):
                parts.append(snippet_asm(e["file"], e.get("line", 1), int(args.get("span", 50))))
        if "asm" in e:
            a = e["asm"]
            parts.append(f"asm {a['file']} line {a['line']}")
            if args.get("snippet", True):
                parts.append(snippet_asm(a["file"], a["line"], int(args.get("span", 50))))
        chunks.append("\n".join(parts))
    return "\n\n".join(chunks)

def tool_opcode(args):
    if "code" in args and args["code"] is not None:
        c = int(args["code"], 0) if isinstance(args["code"], str) else int(args["code"])
        return f"opcode {c} (0x{c:02x}) -> {OPCODES.get(c, 'unknown/out of range (>89)')}"
    return "\n".join(f"{k:2d} 0x{k:02x} -> {v}" for k, v in sorted(OPCODES.items()))

def tool_search_code(args):
    pat = str(args.get("pattern", ""))
    if not pat:
        return "empty pattern"
    try:
        rx = re.compile(pat, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pat), re.IGNORECASE)
    lim = int(args.get("limit", 30))
    which = args.get("files") or []
    files = []
    if which:
        for name in which:
            p = next(source_files(name), None)
            if p is not None:
                files.append(p)
    else:
        for name in KEY_GHIDRA:
            p = next(source_files(name), None)
            if p is not None:
                files.append(p)
        for path in KEY_ASM:
            p = next(candidates(os.path.dirname(path), os.path.basename(path)), None)
            if p is not None:
                files.append(p)
    out = []
    for p in files:
        if not os.path.exists(p):
            continue
        base = os.path.basename(p)
        try:
            with open_text(p) as f:
                for i, line in enumerate(f, 1):
                    if rx.search(line):
                        out.append(f"{base}:{i}: {line.strip()[:220]}")
                        if len(out) >= lim:
                            return "\n".join(out)
        except Exception:
            continue
    return "\n".join(out) if out else "no match"

def tool_read_reverse(args):
    rel = str(args.get("path", ""))
    norm = bounded_path(ROOT, rel)
    if norm is None:
        return "path outside reverse/"
    path = next(candidates(ROOT, rel), None)
    if path is None:
        return "not found"
    return snippet(path, args.get("start_line", 1), args.get("max_lines", 200))


TOOLS = [
    ("reverse_map", "Lire la carte complete du reverse MobiInfer (master par defaut).",
     {"type": "object", "properties": {"doc": {"type": "string"}, "max_chars": {"type": "integer"}}}),
    ("search_docs", "Chercher un terme dans tous les documents reverse/*.md.",
     {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}),
    ("find_symbol", "Trouver une fonction/symbole (Ghidra + asm) et extraire son code.",
     {"type": "object", "properties": {"name": {"type": "string"}, "snippet": {"type": "boolean"}, "span": {"type": "integer"}}, "required": ["name"]}),
    ("opcode", "Table de dispatch v81: opcode -> fonction (ou liste complete).",
     {"type": "object", "properties": {"code": {"type": ["integer", "string"]}}}),
    ("search_code", "Rechercher un motif dans le code decompile/disassemble.",
     {"type": "object", "properties": {"pattern": {"type": "string"}, "limit": {"type": "integer"}, "files": {"type": "array", "items": {"type": "string"}}}, "required": ["pattern"]}),
    ("read_reverse", "Lire un fichier sous reverse/ par plages de lignes.",
     {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}}, "required": ["path"]}),
]

DISPATCH = {
    "reverse_map": tool_reverse_map,
    "search_docs": tool_search_docs,
    "find_symbol": tool_find_symbol,
    "opcode": tool_opcode,
    "search_code": tool_search_code,
    "read_reverse": tool_read_reverse,
}

def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

def reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    send(msg)

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        method = req.get("method", "")
        id_ = req.get("id")
        params = req.get("params") or {}
        if id_ is None:
            # notification (initialized, cancelled, ...)
            continue
        try:
            if method == "initialize":
                reply(id_, {"protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "hexora-reverse", "version": "0.1.0"}})
            elif method == "ping":
                reply(id_, {})
            elif method == "tools/list":
                reply(id_, {"tools": [{"name": n, "description": d, "inputSchema": s} for n, d, s in TOOLS]})
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if name not in DISPATCH:
                    reply(id_, {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True})
                else:
                    txt = DISPATCH[name](args)
                    reply(id_, {"content": [{"type": "text", "text": txt}], "isError": False})
            elif method == "resources/list":
                reply(id_, {"resources": []})
            elif method == "prompts/list":
                reply(id_, {"prompts": []})
            else:
                reply(id_, error={"code": -32601, "message": "method not found: " + method})
        except Exception as e:
            reply(id_, error={"code": -32000, "message": str(e)})

if __name__ == "__main__":
    main()

