"""Pinned download metadata and first-use validation for the Windows distribution.

The release itself (including this module) is a trust boundary. JSON pins
detect changes to a catalog alone. A malicious replacement of the application
can also replace its checks. Never treat a matching digest as a malware scan.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA256 = "f4ae2f60f956df84b37b5c12450ffe53a0ce72cf47ae4533aa405808d966eaa2"
WHEELS_SHA256 = "375983ea5891a084a73c757614135e904852b7fd454429ca368e1339e3ed7904"

# Original author, publisher of the specific files when different.
PROVIDERS = {
    "asr_nemotron": ("NVIDIA", "handy-computer"),
    "asr_tiny": ("Telegram, Silero Team", "TelegramMessenger / dkaraush"),
    "langid": ("SpeechBrain", "handy-computer"),
    "silero": ("Silero Team", "ONNX Community"),
    "diar": ("NVIDIA", "ONNX Community"),
    "titanet": ("NVIDIA", "osa911 / Wasper"),
    "mt_idx2b": ("IndexTeam", ""),
    "mt_hymt7b": ("Tencent", ""),
    "mt_idx9b": ("IndexTeam", ""),
}

# Preflight must not parse unverified GGUF or block the command loop on GiBs of IO.
# Derived from the exact three files in the pinned manifest, checked at release time.
SHAPE_DIGESTS = {
    "mt_idx2b": "044b313d29342bd3b2c77cbb64023ca0d209bd9b3247763f9d162767ef2d746a",
    "mt_hymt7b": "9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b",
    "mt_idx9b": "9cc6758b0007f4cbf42ea3400768cbff91ae74ef8d640e467158348426d33713",
}
SHAPES = {
    "mt_idx2b": ("qwen35", 25, 2048, 8, 2, 18),
    "mt_hymt7b": ("hunyuan-dense", 32, 4096, 32, 8, 0),
    "mt_idx9b": ("qwen35", 33, 4096, 16, 4, 24),
}

class ModelError(ValueError):
    """A component must be repaired before it can be loaded."""

    def __init__(self, model):
        self.model = model
        super().__init__(f"Model verification failed ({model})")

def read_catalog(path: Path, digest: str) -> dict:
    data = json.loads(path.read_text("utf-8"))
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(canonical).hexdigest() != digest:
        raise ValueError(f"Unexpected {path.name}. Restore the catalog from a trusted release.")
    return data

def manifest(root: Path) -> dict:
    return read_catalog(root / "manifest.json", MANIFEST_SHA256)

NAMES = {
    "asr_nemotron": "Nemotron 3.5 ASR 0.6B", "langid": "VoxLingua107 ECAPA",
    "asr_tiny": "TinyASR + TinyLID",
    "silero": "Silero VAD", "diar": "Nemotron 3 Diarization", "titanet": "TitaNet-L",
    "mt_idx2b": "Index-Translate 2B", "mt_hymt7b": "Hy-MT2 7B", "mt_idx9b": "Index-Translate 9B",
}

def provider(row: dict) -> dict | None:
    names = PROVIDERS.get(row["id"])
    if not names:
        return None
    sites = dict.fromkeys(urlsplit(u).hostname for f in row.get("files", []) for u in f.get("url", []))
    return {"name": NAMES[row["id"]], "author": names[0], "publisher": names[1],
            "hosts": list(filter(None, sites))}

def safe_destination(root: Path, path: Path) -> bool:
    """Reject links and Windows junctions at any component, including the last one."""
    try:
        parts = path.relative_to(root).parts
        if not parts or parts[0] != "models" or ".." in parts:
            return False
        at = root
        for part in parts:
            at /= part
            try:
                info = at.lstat()
            except FileNotFoundError:
                break
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
        return True
    except (ValueError, OSError):
        return False

def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

class TrustedModels:
    def __init__(self, root: Path, data: dict):
        self.root = root
        self.files = {
            row["id"]: tuple(f for f in row["files"] if not f.get("copy"))
            for row in data["artifacts"] if row["id"] in PROVIDERS
        }
        self._lock = threading.Lock()
        self._verified = {}
        self._bad = {}

    def path(self, model):
        return self.root / self.files[model][0]["path"]

    def translation(self, directory: Path):
        for key in SHAPES.keys() & self.files.keys():
            path = self.path(key)
            if path.parent == directory.absolute() and safe_destination(self.root, path) and path.is_file():
                return path
        return None

    def verify_translation(self, path):
        key = next((k for k in SHAPES if k in self.files and self.path(k) == path), None)
        if key is None:
            raise ModelError("mt")
        return self.verify(key, path)

    def preflight(self, path, read_shape):
        key = next((k for k in SHAPES if k in self.files and self.path(k) == path), None)
        if not key:
            raise ModelError("mt")
        entry = self.files[key][0]
        if entry["sha256"] != SHAPE_DIGESTS[key]:
            return entry["size"], read_shape(self.verify(key, path))
        arch, n, emb, heads, kv, rec = SHAPES[key]
        shape = {"general.architecture": arch, "block_count": n, "embedding_length": emb,
                 "attention.head_count": heads, "attention.head_count_kv": kv}
        if rec:
            shape["recurrent_layers"] = {"n": n, "trues": rec}
        return self.files[key][0]["size"], shape

    def rejected(self, path):
        previous = self._bad.get(path)
        if previous is None:
            return False
        try:
            with path.open("rb") as f:
                return previous == _identity(os.fstat(f.fileno()))
        except OSError:
            return True

    def verify(self, key, target: Path | None = None, *, directory=False):
        if key not in self.files or not self.files[key]:
            raise ModelError(key)
        main = self.path(key)
        if target is not None and target.absolute() != (main.parent if directory else main):
            raise ModelError(key)
        # Never consult receipts, file extensions or head/tail samples for authorization.
        for entry in self.files[key]:
            path = self.root / entry["path"]
            if not safe_destination(self.root, path):
                raise ModelError(key)
            try:
                # On Windows stat().st_ctime can mean creation time while fstat()
                # exposes the NTFS change time. Compare like with like, including
                # file identity before and after reading the same descriptor.
                with self._lock, path.open("rb") as stream:
                    info = os.fstat(stream.fileno())
                    before = _identity(info)
                    digest = entry["sha256"]
                    if (not stat.S_ISREG(info.st_mode) or info.st_size != entry["size"]
                            or not os.path.samestat(info, path.stat())):
                        raise ModelError(key)
                    if self._verified.get(path) == (before, digest):
                        continue
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    if (_identity(os.fstat(stream.fileno())) != before
                            or not os.path.samestat(info, path.stat())):
                        raise ModelError(key)
                    if actual != digest:
                        self._verified.pop(path, None)
                        self._bad[path] = before
                        raise ModelError(key)
                    self._bad.pop(path, None)
                    self._verified[path] = (before, digest)
            except OSError as error:
                raise ModelError(key) from error
        return main

@lru_cache(maxsize=1)
def models():
    return TrustedModels(ROOT, manifest(ROOT))
