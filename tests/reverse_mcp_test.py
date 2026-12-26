import gzip, importlib.util, os, tempfile
from pathlib import Path
src=Path(__file__).resolve().parents[1]/"tools/hexora_reverse_mcp/server.py"
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)/"reverse"
    (root/"disasm/arm64").mkdir(parents=True)
    (root/"reverse").mkdir()
    other=root.with_name("reverse-other")
    other.mkdir()
    (other/"secret.txt").write_text("outside fixture")
    (root/"alias").symlink_to(other,target_is_directory=True)
    (root/"reverse"/"MOBIINFER_0.5.12_MASTER_REVERSE.md").write_text("test map")
    with gzip.open(root/"disasm/arm64/libllama.asm.gz","wb") as f:
        f.write("0000000000200278 <router>:\n  200278: mov x0, x1\n".encode("utf-16"))
    os.environ["HEXORA_REVERSE_ROOT"]=str(root)
    sp=importlib.util.spec_from_file_location("reverse",src)
    m=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    m.SYMS=str(root/"index.json")
    assert m.tool_reverse_map({})=="test map"
    for path in ("../reverse-other/secret.txt","alias/secret.txt",str(other/"secret.txt")):
        assert m.tool_read_reverse({"path":path})=="path outside reverse/"
        assert m.tool_search_code({"pattern":"outside","files":[path]})=="no match"
    assert "200278" in m.tool_read_reverse({"path":"disasm/arm64/libllama.asm"})
    assert "200278" in m.tool_find_symbol({"name":"router"})
    assert "mov" in m.tool_search_code({"pattern":"mov","files":["libllama.asm"]})
    assert not Path(m.SYMS).exists()
    print("MCP: gzip/UTF16, configurable root, path boundaries, symlinks, read-only index PASS")
