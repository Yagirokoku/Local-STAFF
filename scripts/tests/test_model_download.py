"""Settings downloads use the installer, protect existing files and publish verified models only."""
import asyncio
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app import downloader as dl, model_download as md

body = b"gguf" * 100_000
calls = []
entered, release = threading.Event(), threading.Event()


class Local(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        calls.append(self.path)
        if self.path == "/gone":
            self.send_error(404)
            return
        if self.path == "/slow":
            entered.set()
            assert release.wait(6)
        data = b"X" * len(body) if self.path == "/bad" else body
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass  # cancelled


def wait(service, expected):
    service.thread.join(8)
    assert not service.thread.is_alive()
    snap = service.snapshot()
    assert snap["phase"] == expected and not service.busy(), snap
    return snap


def descriptor(path, data, **fields):
    return dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest(), **fields)


def scenario(root, base):
    key = "mt_hymt7b"
    main = descriptor("models/test/main.gguf", body, url=[base + "/slow"])
    notice = descriptor("models/test/LICENSE", b"ok", copy="docs/licenses/ok.txt")
    row = dict(id=key, kind="files", files=[main, notice],
               expect=[main, notice], size=len(body) + 2)
    (root / "manifest.json").write_text(json.dumps(dict(artifacts=[row])), "utf8")
    dest, src = root / main["path"], root / notice["copy"]
    events = []
    refresh = lambda: service.details([dict(id=key, exists=dest.is_file())])
    service = md.ModelDownloads(root, refresh, events.append, manifest=json.loads((root / "manifest.json").read_text("utf8")))
    menu = refresh()
    assert menu[0]["download_bytes"] == row["size"]
    assert service.start("libs", menu) == 404
    assert service.start(key, menu) == 202
    assert entered.wait(5), (service.snapshot()["phase"], service.snapshot().get("reason"))
    job = service.snapshot()["job"]
    assert service.start(key, menu) == 409
    assert service.cancel(key, job - 1) == 409
    assert service.cancel("mt_idx2b", job) == 409
    assert service.cancel(key, job) == 202
    release.set()
    wait(service, "cancelled")
    assert not dest.exists()

    # No network request or stale selection on insufficient space.
    with patch.object(md.shutil, "disk_usage", return_value=type("Volume", (), {"free": 0})):
        assert service.start(key, menu) == 202
        assert wait(service, "error")["reason"] == "space"
    assert calls == ["/slow"]

    # Unreachable origin, wrong bytes, then a good mirror. Deliberately break
    # the bundled license and check that retry only repairs the companion.
    service.rows[key]["files"][0]["url"] = [base + p for p in ["/gone", "/bad", "/good"]]
    src.parent.mkdir(parents=True)
    src.write_bytes(b"no")
    assert service.start(key, menu) == 202
    wait(service, "error")
    assert calls[1:] == ["/gone", "/bad", "/good"], calls
    assert dest.read_bytes() == body and not (root / notice["path"]).exists()
    assert not any(e.get("catalog") for e in events)
    src.write_bytes(b"ok")
    assert service.start(key, menu) == 202
    assert service.cancel(key, job) == 409
    ready = wait(service, "ready")
    assert ready["done"] == ready["total"] == row["size"]
    assert len(calls) == 4
    assert events[-1]["catalog"][0]["exists"] and (root / notice["path"]).read_bytes() == b"ok"
    assert service.start(key, refresh()) == 404
    assert any(e["phase"] == "checking" for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events)+1))
    assert not any("url" in e or "path" in e for e in events)

    # A corrupt USB file may never replace a good installed one.
    pack = root / "pack"
    pack.mkdir()
    (pack / dest.name).write_bytes(b"!" * len(body))
    ok, _ = dl.download([base + "/good"], dest, size=main["size"], sha256=main["sha256"],
                        pack_dir=pack)
    assert not ok and dest.read_bytes() == body and len(calls) == 4
    dest.write_bytes(b"truncated")
    assert not refresh()[0]["exists"]
    for bad in [dict(kind="zip"), dict(files=[dict(main, path="models/../outside")]),
                dict(files=[dict(main, copy="app/server.py")]), dict(files=[dict(main, sha256="")])]:
        try:
            md._validate(root, dict(row, **bad))
        except ValueError:
            continue
        raise AssertionError(bad)


def cpu_profile(root):
    # A working CPU preset must not require or redownload the automatic language model.
    items = []
    for key in ("asr_nemotron", "silero", "langid"):
        f = descriptor("models/" + key, body)
        items.append(dict(id=key, kind="files", files=[f], expect=[f], size=len(body)))
        file = root / f["path"] if key != "langid" else root / "pack" / key
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(body)
    (root / "manifest.json").write_text(json.dumps(dict(artifacts=items)), "utf8")
    main = "asr_nemotron"
    refresh = lambda: service.details([dict(id=main, exists=True)])
    service = md.ModelDownloads(root, refresh, lambda event: None, manifest=json.loads((root / "manifest.json").read_text("utf8")))
    before = refresh()
    assert before[0]["exists"] and "download_bytes" not in before[0]
    assert before[0]["langid_bytes"] == len(body)
    assert service.start(main, before, cpu=True) == 404
    assert service.start(main, before) == 202
    assert wait(service, "ready")["total"] == len(body)
    assert refresh() == [dict(id=main, exists=True)]


def api():
    from app import server as s
    from starlette.requests import Request
    srv = s._model_downloads
    origin = "http://127.0.0.1:8756"
    key = "mt_hymt7b"

    def post(source=origin, mark="models", site="same-origin", job=None):
        path = "/api/models/" + key + ("/download" if job is None else "/cancel/" + str(job))
        scope = dict(type="http", scheme="http", method="POST", server=("127.0.0.1", 8756),
                     path=path, path_params={} if job is None else {"job": job},
                     headers=[(b"origin", source.encode()), (b"x-localstaff", mark.encode()),
                              (b"sec-fetch-site", site.encode())], query_string=b"")
        return asyncio.run(s.model_download(Request(scope), key, job))

    with patch.object(srv, "start", return_value=202) as start, \
         patch.object(srv, "cancel", return_value=202) as cancel:
        assert post(source="https://example.org").status_code == 403
        assert post(mark="").status_code == post(site="cross-site").status_code == 403
        with patch.object(s.sess, "active", True):
            assert post().status_code == 409
        with patch.object(s, "loading", True):
            assert post().status_code == 409
        with patch.object(s._lc_q, "unfinished_tasks", 1):
            assert post().status_code == 409
        assert not start.called and not cancel.called
        with patch.object(srv, "snapshot", return_value={"phase": "ready"}):
            r = post()
            assert r.status_code == 202 and "catalog" in json.loads(r.body)
        start.assert_called_once_with(key, s.CATALOG, cpu=False)
        assert post(job=3).status_code == 202
        cancel.assert_called_once_with(key, 3)
    with patch.object(srv, "busy", return_value=True), patch.object(s.hub, "broadcast") as sent:
        for cmd in ("start", "load"):
            s.handle_cmd({"cmd": cmd})
        assert sent.call_count == 2 and all(c.args[0]["blocked"] for c in sent.call_args_list)


with ThreadingHTTPServer(("127.0.0.1", 0), Local) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Use the same canonical root as app.server. Windows TEMP can be an 8.3 alias.
            scenario(Path(tmp).resolve(), f"http://127.0.0.1:{server.server_port}")
    finally:
        release.set()
        server.shutdown()
with tempfile.TemporaryDirectory() as tmp:
    cpu_profile(Path(tmp).resolve())
api()
print("test_model_download OK")
