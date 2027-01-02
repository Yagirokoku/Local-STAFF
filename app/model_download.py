"""Optional model downloads requested explicitly from the local settings window."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import threading
import time

from . import dl, downloader, integrity, prism, model_trust

# An operator can request a model, never a URL, package, executable or destination.
BUNDLES = {
    "mt_idx2b": ("mt_idx2b",),
    "mt_hymt7b": ("mt_hymt7b",),
    "mt_idx9b": ("mt_idx9b",),
    "asr_nemotron": ("asr_nemotron", "silero"),
    "asr_tiny": ("asr_tiny", "silero"),
    "diar": ("diar",),
    "titanet": ("titanet", "titanet_notice"),
}
ACTIVE = ("downloading", "checking", "stopping")

def _validate(root, row):
    if row.get("kind") not in ("files", "copy") or not row.get("files"):
        raise ValueError("not a model")
    for f in row["files"]:
        path = f["path"]
        if (not path.startswith("models/") or not downloader.safe_name(path)
                or not (root / path).resolve().is_relative_to(root / "models")
                or not re.fullmatch(r"[a-f0-9]{64}", f.get("sha256") or "")
                or not isinstance(f.get("size"), int) or f["size"] <= 0):
            raise ValueError("invalid model file")
        if f.get("copy") and not (root / f["copy"]).resolve().is_relative_to(root / "docs/licenses"):
            raise ValueError("invalid license")
    if {e["path"] for e in row["expect"]} != {f["path"] for f in row["files"]}:
        raise ValueError("inconsistent model paths")

class _Report(dl.Report):
    def __init__(self, publish):
        super().__init__()
        self.publish = publish
        self.last = 0.
        self.checking = False

    def start(self, art_id):
        super().start(art_id)
        self.checking = False

    def cb(self, art_id, done, total, msg, url):
        super().cb(art_id, done, total, msg, url)
        kind = msg.get("k") if isinstance(msg, dict) else ""
        if done is None:
            # A fresh request on a different mirror may follow a bad digest.
            self.checking = False
            return
        now = time.monotonic()
        changed = not self.checking and kind == "checking"
        self.checking = self.checking or changed
        if not changed and now - self.last < .18:
            return
        self.last = now
        self.publish("checking" if self.checking else "downloading", min(done, self.total_bytes))

class ModelDownloads:
    """One writer for the model folders and receipt. Only send counters to the UI."""

    def __init__(self, root: Path, refresh, notify, *, manifest=None):
        self.root = root
        self.refresh = refresh
        self.notify = notify
        self.lock = threading.RLock()
        self.thread = None
        self.stop = {}
        self.state = {"phase": "idle", "seq": 0}
        data = model_trust.manifest(root) if manifest is None else manifest
        self.rows = {a["id"]: a for a in data["artifacts"]}

    def details(self, catalog):
        for entry in catalog:
            key = entry["id"]
            if key not in BUNDLES or not all(k in self.rows for k in BUNDLES[key]):
                continue
            rows = [self.rows[k] for k in BUNDLES[key]]
            # A truncated default GGUF, or one half of a two-file ONNX, is not usable.
            main = rows[0]["files"][0]
            entry["exists"] = entry["exists"] and (self.root / main["path"]).is_file() and all(
                integrity.check_expect(f, self.root)[0] for row in rows
                for f in row["files"] if not f.get("copy"))
            if not entry["exists"]:
                entry["sources"] = [src for row in rows if (src := model_trust.provider(row))]
                entry["download_bytes"] = sum(r["size"] for r in rows if r.get("size"))
            # A CPU-only installation intentionally omits automatic language ID.
            # Offer that dependency only in the performance preset.
            if key == "asr_nemotron" and "langid" in self.rows:
                lid = self.rows["langid"]
                if not all(integrity.check_expect(f, self.root)[0] for f in lid["files"] if not f.get("copy")):
                    entry["langid_bytes"] = lid["size"]
                    entry["langid_source"] = model_trust.provider(lid)
        return catalog

    def snapshot(self):
        with self.lock:
            return self.state.copy()

    def busy(self):
        return self.state["phase"] in ACTIVE

    def _publish(self, phase, done=None, *, reason="", catalog=None):
        with self.lock:
            if self.stop.get("stop") and phase in ("downloading", "checking"):
                return
            msg = dict(self.state, phase=phase, seq=self.state["seq"] + 1, reason=reason)
            if done is not None:
                msg["done"] = done
            self.state = msg
            try:
                self.notify(dict(msg, type="model_download", catalog=catalog))
            except RuntimeError:
                pass  # shutting down

    def start(self, key, catalog, *, cpu=False):
        with self.lock:
            if self.busy():
                return 409
            entry = next((e for e in catalog if e["id"] == key), None)
            if key not in BUNDLES or not entry or (key == "asr_tiny" and not cpu):
                return 404
            keys = () if entry["exists"] else BUNDLES[key]
            if key == "asr_nemotron" and not cpu and entry.get("langid_bytes"):
                keys += ("langid",)
            if not keys or (not entry["exists"] and not entry.get("download_bytes")):
                return 404
            self.stop = {"stop": False}
            self.state = {"key": key, "phase": "downloading", "seq": self.state["seq"],
                          "total": sum(self.rows[k]["size"] for k in keys),
                          "job": self.state["seq"] + 1, "done": 0}
            self._publish("downloading")
            self.thread = threading.Thread(target=self._run, args=(key, keys), name="model-download", daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self._publish("error", reason="download")
                return 503
            return 202

    def cancel(self, key, job):
        with self.lock:
            if not self.busy() or key != self.state["key"] or job != self.state["job"]:
                return 409
            self.stop["stop"] = True
            self._publish("stopping")
            return 202

    def _run(self, key, keys):
        try:
            rows = [self.rows[k] for k in keys]
            for row in rows:
                _validate(self.root, row)
            total = sum(r["size"] for r in rows)
            # Reusable files/partials need no second copy on the volume.
            need = 0
            scratch = 0
            for row in rows:
                for f in row["files"]:
                    dst = self.root / f["path"]
                    if integrity.check_expect(f, self.root)[0]:
                        continue
                    if f.get("gzip"):
                        scratch = max(scratch, *(a["size"] for a in f["gzip"]))
                    saved = 0
                    if not f.get("copy") and not (self.root / "pack" / dst.name).is_file():
                        part = dst.with_name(dst.name + ".part")
                        saved = part.stat().st_size if part.is_file() else 0
                        if not saved and prism.enabled():
                            saved = prism.saved_bytes(dst, f.get("url", []), f["size"])
                    need += f["size"] - (saved if 0 <= saved <= f["size"] else 0)
            if shutil.disk_usage(self.root).free < need + scratch + (16 << 20):
                self._publish("error", reason="space")
                return
            report = _Report(self._publish)
            result = dl.run_installs(rows, list(keys), self.root, report, self.stop)
            if all(result.get(r["id"], {}).get("ok") for r in rows):
                catalog = self.refresh()
                if any(e["id"] == key and e["exists"] and
                       ("langid" not in keys or not e.get("langid_bytes")) for e in catalog):
                    self._publish("ready", total, catalog=catalog)
                    return
            self._publish("cancelled" if self.stop["stop"] else "error", reason="download")
        except Exception as exc:
            reason = "space" if getattr(exc, "errno", None) == 28 else "download"
            self._publish("cancelled" if self.stop["stop"] else "error", reason=reason)
