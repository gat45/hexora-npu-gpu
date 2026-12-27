"""Run with python test_shared_q40.py /path/to/hexora_shared.py. Sparse synthetic data only."""
import http.server
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
import hexora_shared as bridge


def rejects(call):
    try:
        call()
    except (ValueError, OSError, RuntimeError):
        return
    raise AssertionError("unexpected success")


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    source = Path(__file__).with_name("shared_q40.c")
    check = root / "probe"
    subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", str(source), "-o", check], check=True)
    models = root / "models"
    models.mkdir()
    gguf = models / "qwen4-les-hexagon.gguf"
    with gguf.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 902, 62))
        f.truncate(13408242336)
    folder = root / "experts-htp-tiled"
    folder.mkdir()
    for i in range(40):
        layer = folder / f"layer_{i:03}.bin"
        with layer.open("wb") as f:
            f.truncate(452984832)
            f.seek(255 * bridge.STRIDE)
            f.write(bytes([i]))
    def run(*extra, valid=True, key="a"*64):
        result = subprocess.run([check, root, *extra], env=dict(os.environ,MOTEUR_API_KEY=key),
                                capture_output=True, timeout=5)
        assert (result.returncode == 0) == valid, result
        return result.stdout
    def snapshot():
        return [(p.name,s.st_ino,s.st_size,s.st_mtime_ns,s.st_blocks)
                for p in sorted(root.rglob("*")) if (s:=p.stat()) and p.is_file()]
    before = snapshot()
    run()
    with bridge.shared_weights(root) as (fd, read):
        assert os.fstat(fd).st_ino == gguf.stat().st_ino
        rejects(lambda: os.write(fd,b"x"))
        for i in range(40):
            assert read(i,255)[0] == i
        rejects(lambda: read(-1,0))
        rejects(lambda: read(0,256))
    rejects(lambda: read(0,0))
    assert snapshot() == before
    server = root / "qwen4_serve"
    server.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    server.chmod(0o700)
    assert run(server).decode().splitlines()[1:] == [str(gguf),str(folder),"8081"]
    run(server,valid=False,key="")
    def invalid():
        run(valid=False)
        rejects(lambda: bridge.shared_weights(root).__enter__())
    moved = root / "saved_test_fixture"
    layer.rename(moved)
    invalid()
    layer.symlink_to(moved)
    invalid()
    layer.unlink()
    moved.rename(layer)
    layer.chmod(0)
    if os.getuid() != 0:
        invalid()
    layer.chmod(0o600)
    folder.rename(models / folder.name)
    run()
    with bridge.shared_weights(root):
        pass
    with gguf.open("r+b", buffering=0) as f:
        f.write(b"BAD!")
        invalid()
        f.seek(0)
        f.write(b"GGUF")
    (models/folder.name/layer.name).write_bytes(b"short")
    invalid()
    print("PASS read-only, unchanged files, all layers, bounds, lifecycle, argv, key, paths, invalid bundles")

class Mock(http.server.BaseHTTPRequestHandler):
    owner = "hexora"
    def log_message(self,*args):
        pass
    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer "+"a"*64:
            self.send_error(401)
            return
        if self.path == "/v1/models":
            data = dict(data=[dict(id=bridge.MODEL,owned_by=self.owner)])
        else:
            assert self.path == "/v1/chat/completions"
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert req["messages"][0]["content"] == "été"
            data = dict(model=bridge.MODEL,hexora={},choices=[dict(message=dict(content="réponse"))])
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    do_POST = do_GET

with http.server.HTTPServer(("127.0.0.1",0),Mock) as httpd:
    original = bridge.http.client.HTTPConnection
    threading.Thread(target=httpd.serve_forever,daemon=True).start()
    def local(host,port,timeout):
        assert (host,port)==("127.0.0.1",8081)
        return original(host,httpd.server_port,timeout=3)
    with patch.object(bridge.http.client,"HTTPConnection",local),patch.dict(os.environ,MOTEUR_API_KEY="a"*64):
        assert bridge.chat("été")=="réponse"
        Mock.owner = "other"
        rejects(lambda: bridge.chat("été"))
        os.environ["MOTEUR_API_KEY"]="b"*64
        rejects(lambda: bridge.chat("été"))
    httpd.shutdown()
    print("PASS simulated Hexora API, wrong engine, wrong key")
