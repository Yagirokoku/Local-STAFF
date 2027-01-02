"""Pinned catalog, strict model selection and first-use checks, without inference."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app import bootstrap, integrity, model_trust as t, downloader
from app.mt import MT

def fail(error, fn, *args):
    try:
        fn(*args)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__} from {fn.__name__}")


def entry(root, rel, data):
    p = root / rel
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(data)
    return dict(path=rel, **integrity.hash_file(p, full=True))


data = t.manifest(ROOT)
assert t.read_catalog(ROOT / "app/win-wheels.json", t.WHEELS_SHA256)
assets = [r for r in data["artifacts"] if any(
    f["path"].startswith("models/") and not f.get("copy") for f in r.get("files", []))]
approved = {"asr_nemotron", "asr_tiny", "diar", "titanet", "silero",
            "mt_idx2b", "mt_idx9b", "mt_hymt7b"}
assert len(assets) == len(approved) and set(t.PROVIDERS) == {a["id"] for a in assets} == approved
tiny = next(a for a in assets if a["id"] == "asr_tiny")
assert tiny["tier"] == "required" and not tiny.get("settings_only")
assert set(tiny["profiles"]) == {"standard", "cpu"}
plan = integrity.plan({"artifacts": [tiny]}, ROOT)
assert len(plan) == 1 and plan[0]["id"] == "asr_tiny" and not plan[0]["optional_tier"]
for f in tiny["files"]:
    if f.get("copy"):
        continue
    assert len(f["gzip"]) == len(f["url"]) == 2
    assert all(z["size"] > 0 and len(z["sha256"]) == 64 for z in f["gzip"])
for row in assets:
    src = t.provider(row)
    assert src["author"] and src["hosts"] and src["hosts"] == bootstrap.row_hosts(row)
    for f in row["files"]:
        if not f.get("copy"):
            assert f["size"] > 0 and len(f["sha256"]) == 64
            assert all(u.startswith("https://") and downloader.allowed_url(u) for u in f["url"])
    if row["id"] in t.SHAPES:
        assert row["files"][0]["sha256"] == t.SHAPE_DIGESTS[row["id"]]

# A malformed request must not turn into an implicit approval of the default models.
setup = bootstrap.State({})
setup.rows = [{"id": "mt_idx2b", "size": 50}, {"id": "mt_idx9b", "size": 80}]
with patch.object(bootstrap.threading, "Thread") as worker:
    for selection in ([], None, ["other"], "mt_idx2b", ["mt_idx2b", "other"], ["mt_idx2b", "mt_idx2b"], [[]]):
        fail(ValueError, setup.start_download, selection)
        assert setup.phase == "ask" and setup.worker is None
    worker.assert_not_called()
    choice = ["mt_idx2b"]
    assert setup.start_download(choice)
    choice.append("mt_idx9b")
    worker.return_value.start.assert_called_once()
    assert worker.call_args.kwargs["args"][0] == ["mt_idx2b"] and setup.rep.total_bytes == 50

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    replacement = root / "manifest.json"
    replacement.write_text(json.dumps(data, sort_keys=True, indent=2), "utf8")
    assert t.manifest(root) == data
    assets[0]["files"][0]["sha256"] = "a" * 64
    replacement.write_text(json.dumps(data), "utf8")
    fail(ValueError, t.manifest, root)
    model = entry(root, "models/test/pinned.gguf", b"A" * (10 << 20))
    path = root / model["path"]
    other = path.with_name("000-Q4_K_M.gguf")
    other.write_bytes(b"unlisted")
    diar = entry(root, "models/d/model_q4.onnx", b"head")
    companion = entry(root, "models/d/model_q4.onnx_data", b"body")
    store = t.TrustedModels(root, {"artifacts": [
        {"id": "mt_idx2b", "files": [model]}, {"id": "diar", "files": [diar, companion]}]})
    assert not t.safe_destination(root, root / "models/test/../escape")
    assert not t.safe_destination(root, root / "etc/model.gguf")
    with patch.object(t, "models", return_value=store):
        assert MT._find_model(path.parent) == path
        assert MT._find_model(root / "unlisted") is None
    fail(t.ModelError, store.verify_translation, other)
    fail(t.ModelError, store.verify, "mt_idx2b", other)
    assert store.verify("diar") == root / diar["path"]
    (root / companion["path"]).write_bytes(b"fake")
    fail(t.ModelError, store.verify, "diar")
    with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as reader:
        assert store.verify("mt_idx2b") == store.verify_translation(path) == path
        assert reader.call_count == 1
        # Simulate a same-size edit with the visible modification time restored.
        previous = path.stat()
        time.sleep(0.02)
        with path.open("r+b") as out:
            out.seek(5 << 20)
            out.write(b"X")
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        assert path.stat().st_mtime_ns == previous.st_mtime_ns
        # Size, first block and last block still match. Fake receipts cannot authorize bytes.
        assert integrity.hash_file(path)["tail"] == model["tail"]
        assert integrity.hash_file(path)["head"] == model["head"]
        fail(t.ModelError, store.verify, "mt_idx2b")
        assert store.rejected(path) and reader.call_count == 2
        with patch.object(t, "ROOT", root), patch.object(t, "models", return_value=store):
            assert not integrity.check_expect(model, root, {model["path"]: {"sha256": "f"*64}})[0]
        path.write_bytes(b"A" * model["size"])
        assert store.verify("mt_idx2b") == path and not store.rejected(path)
    path.unlink()
    assert store.translation(path.parent) is None
    fail(t.ModelError, store.verify, "mt_idx2b")
    try:
        path.symlink_to(other)
    except (OSError, NotImplementedError):
        pass
    else:
        assert not t.safe_destination(root, path)
        fail(t.ModelError, store.verify, "mt_idx2b")
print("model trust - pinned catalogs, providers, companions, corruption, repair and cache OK")
