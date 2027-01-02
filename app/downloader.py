# -*- coding: utf-8 -*-
""
from __future__ import annotations

from .bootmsg import m, norm, plain
from . import prism

import fnmatch
import hashlib
import http.client
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import zipfile
from pathlib import Path

UA = "LocalSTAFF-bootstrap/1.0"
CHUNK = 1 << 20

NET_ATTEMPTS = 3

#

PIP_STALL_SEC = 120
PIP_DL_STALL_SEC = 900
PIP_CAP_SEC = 1800

class Progress:
    ""

    def __init__(self, art_id: str, cb=None, stop=None):
        self.art_id = art_id
        self.cb = cb
        self.stop = stop

    def stopped(self):
        return bool(self.stop and self.stop.get("stop"))

    def update(self, done: int | None = None, total: int | None = None,
               msg: str | dict = "", url: str = "") -> None:
        if self.cb:
            try:
                self.cb(self.art_id, done, total, msg, url)
            except Exception:
                pass

def host_of(url: str) -> str:
    parts = url.split("/")
    return parts[2] if len(parts) > 2 else url

# Only release-controlled origins can start a transfer. Redirects additionally
# need a known CDN. HTTP is limited to a loopback fixture (never in the manifest).
_SOURCES = frozenset({
    "huggingface.co", "modelscope.ai", "modelscope.cn", "blob.handy.computer",
    "github.com", "api.github.com", "download.visualstudio.microsoft.com", "aka.ms",
    "files.pythonhosted.org", "mirrors.aliyun.com", "repo.huaweicloud.com",
    "www.python.org", "mirrors.huaweicloud.com",
})
_CDNS = frozenset({"release-assets.githubusercontent.com", "objects.githubusercontent.com",
                   "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co"})

_CDN_SUFFIXES = (".cdn.hf.co", ".modelscope.cn", ".modelscope.ai")

def allowed_url(url: str, *, redirect=False) -> bool:
    try:
        u = urlsplit(url)
        host = u.hostname or ""
        if u.username is not None or u.password is not None or "\\" in u.netloc:
            return False
        if u.scheme == "http":
            return host == "127.0.0.1" and bool(u.port)
        if u.scheme != "https" or u.port not in (443, None):
            return False
        return host in _SOURCES or (redirect and (
            host in _CDNS or host.endswith(_CDN_SUFFIXES)))
    except (ValueError, TypeError):
        return False

class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if (not allowed_url(newurl, redirect=True)
                or urlsplit(newurl).scheme != urlsplit(req.full_url).scheme
                or (newurl.startswith("http:") and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc)):
            raise ValueError("unexpected download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def _open(url: str, headers: dict | None = None):
    h = dict(headers or {})
    h["User-Agent"] = UA
    h["Accept-Encoding"] = "identity"
    if urlsplit(url).hostname == "api.github.com":
        h["Accept"] = ("application/octet-stream" if "/releases/assets/" in urlsplit(url).path
                       else "application/vnd.github.raw+json" if "/git/blobs/" in urlsplit(url).path
                       else "application/vnd.github+json")
    return urllib.request.build_opener(_Redirects).open(
        urllib.request.Request(url, headers=h), timeout=15)

def _total_from(hdr: dict, already: int, known: int | None = None) -> int | None:
    ""
    def h(name: str) -> str | None:
        v = hdr.get(name)
        if v is None:
            v = hdr.get(name.lower())
        return v

    cr = h("Content-Range")
    if cr and "/" in cr:
        try:
            return int(cr.rsplit("/", 1)[1])
        except ValueError:
            pass
    cl = h("Content-Length")
    if cl:
        try:
            return int(cl) + already
        except ValueError:
            pass
    return int(known) if known else None

def pack_source(pack_dir: Path | None, *names: str) -> Path | None:
    ""
    if not pack_dir or not pack_dir.is_dir():
        return None
    for n in names:
        if not n:
            continue
        cand = pack_dir / n
        if cand.is_file():
            return cand
    want = {n.lower() for n in names if n}
    for f in pack_dir.iterdir():
        if f.is_file() and f.name.lower() in want:
            return f
    return None

def verify(dst: Path, size: int | None, sha256: str | None, head: str | None,
           tail: str | None, *, cancelled=None) -> tuple[bool, str]:
    try:
        got_size = dst.stat().st_size
    except OSError:
        return False, m("file_missing")
    if size is not None and got_size != size:
        return False, m("size_diff", got=got_size, want=size)
    if sha256:
        h = hashlib.sha256()
        with dst.open("rb") as f:
            while True:
                if cancelled and cancelled():
                    return False, m("stopped")
                b = f.read(1 << 22)
                if not b:
                    break
                h.update(b)
        if h.hexdigest() != sha256:
            return False, m("sha_diff")
        return True, "ok"
    if head or tail:
        with dst.open("rb") as f:
            gh = hashlib.sha256(f.read(1 << 20)).hexdigest()
            if got_size > (1 << 20):
                f.seek(got_size - (1 << 20))
                gt = hashlib.sha256(f.read(1 << 20)).hexdigest()
            else:
                gt = gh
        if head and gh != head:
            return False, m("head_diff")
        if tail and gt != tail:
            return False, m("tail_diff")
    return True, "ok"

def copy_checked(src: Path, dest: Path, size, digest, prog: Progress, base=0):
    """Stage a bundled license or an offline file next to its final destination."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if size and src.stat().st_size != size:
        return False, m("sha_diff")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        done = 0
        with src.open("rb") as inp, stage.open("wb") as out:
            while block := inp.read(4 << 20):
                if prog.stopped():
                    return False, m("stopped")
                out.write(block)
                done += len(block)
                prog.update(base + done, size, m("from_pack", file=src.name), "pack/")
        prog.update(base + done, size, m("checking"))
        ok, why = verify(stage, size, digest, None, None, cancelled=prog.stopped)
        if prog.stopped() or not ok:
            return False, m("stopped") if prog.stopped() else why
        os.replace(stage, dest)
        return True, m("pack_ok")
    finally:
        stage.unlink(missing_ok=True)

def download(urls: list[str], dest: Path, *, size: int | None = None,
             sha256: str | None = None, head: str | None = None,
             tail: str | None = None, progress: Progress | None = None,
             pack_dir: Path | None = None, base_offset: int = 0) -> tuple[bool, str]:
    ""
    prog = progress or Progress("")
    if not size or size < 0 or not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
        return False, m("sha_diff")
    if prog.stopped():
        return False, m("stopped")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.is_symlink():
        return False, m("sha_diff")
    def checked(path, expected, digest, first, last):
        if path.is_file() and path.stat().st_size == expected:
            prog.update(base_offset + expected, expected, m("checking"))
        return verify(path, expected, digest, first, last, cancelled=prog.stopped)

    src = pack_source(pack_dir, dest.name)
    if src:
        try:
            ok, why = copy_checked(src, dest, size, sha256, prog, base_offset)
            if not ok:
                return False, m("stopped") if prog.stopped() else m("pack_bad", file=src.name, why=plain(why))
            prism.cleanup(dest)
            part.unlink(missing_ok=True)
            return True, why
        except OSError as e:
            return False, m("pack_err", err=type(e).__name__)

    if part.is_file() and part.stat().st_size >= size:
        if checked(part, size, sha256, head, tail)[0]:
            if prog.stopped():
                return False, m("stopped")
            os.replace(part, dest)
            prism.cleanup(dest)
            prog.update(base_offset + size, size, m("done"))
            return True, "ok"
        if prog.stopped():
            return False, m("stopped")
        part.unlink(missing_ok=True)
    errors: list[str] = []
    sources = prism.resume_first(dest, [url for url in urls if allowed_url(url)])
    for idx, url in enumerate(sources):
        if prog.stopped():
            return False, m("stopped")
        # A failed accelerator must not block plain HTTP on the same host.
        # GitHub release API needs a custom Accept header, use the standard path.
        if (size >= prism.MIN_SIZE and not (part.is_file() and part.stat().st_size)
                and urlsplit(url).hostname != "api.github.com"):
            try:
                if prism.accelerate(url, dest, size, sha256, head, tail, prog, base_offset, checked):
                    return True, f"Prism ({host_of(url)})"
            except Exception as exc:
                errors.append("Prism: " + type(exc).__name__)
        for attempt in range(1, NET_ATTEMPTS + 1):
            if prog.stopped():
                return False, m("stopped")
            prog.update(None, size,
                        m("start_host", host=host_of(url)) if attempt == 1
                        else m("retry_n", n=attempt, max=NET_ATTEMPTS,
                                   file=dest.name), url)
            try:
                resume = part.stat().st_size if part.is_file() else 0
                headers = {}
                if resume:
                    headers["Range"] = f"bytes={resume}-"
                with _open(url, headers) as resp:
                    code = resp.status
                    hdr = dict(resp.headers)
                    if code == 206:
                        cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                          resp.headers.get("Content-Range", ""), re.I)
                        if (not cr or int(cr[1]) != resume or int(cr[3]) != size
                                or not resume <= int(cr[2]) < size):
                            raise ValueError("invalid resume offset")
                    elif code == 200:
                        resume = 0
                        length = resp.headers.get("Content-Length")
                        if length and int(length) != size:
                            raise ValueError("unexpected file length")
                    else:
                        raise ValueError("unexpected HTTP status")
                    total = _total_from(hdr, resume, size)
                    # Don't hold two full copies of a large model when falling
                    # back. Keep a Prism checkpoint until a mirror answers.
                    if not resume:
                        prism.cleanup(dest)
                    with part.open("ab" if resume else "wb") as f:
                        done = resume
                        if resume:
                            prog.update(base_offset + done, total,
                                        m("resume_host", host=host_of(url)), url)
                        while True:
                            if prog.stopped():
                                return False, m("stopped")
                            b = resp.read1(min(CHUNK, size - done + 1))
                            if not b:
                                break
                            if done + len(b) > size:
                                raise ValueError("too many bytes")
                            f.write(b)
                            done += len(b)
                            prog.update(base_offset + done, total, f"{host_of(url)}", url)

                ok, why = checked(part, size, sha256, head, tail)
                if prog.stopped():
                    return False, m("stopped")
                if ok:
                    os.replace(part, dest)
                    prism.cleanup(dest)
                    prog.update(base_offset + dest.stat().st_size, total, m("done"), url)
                    return True, f"ok ({host_of(url)})"

                errors.append(f"{host_of(url)}: {why}")
                if size is not None and part.stat().st_size < size:

                    if attempt < NET_ATTEMPTS:
                        continue
                    break

                part.unlink(missing_ok=True)
                if resume and attempt < NET_ATTEMPTS:
                    continue  # A stale prefix must not disqualify a healthy mirror.
                break
            except urllib.error.HTTPError as e:

                errors.append(f"{host_of(url)}: HTTPError {e.code}")
                if e.code == 416:

                    part.unlink(missing_ok=True)
                    if attempt < NET_ATTEMPTS:
                        continue
                    break
                if (e.code in (400, 401, 403, 404, 410) or attempt >= NET_ATTEMPTS
                        or idx + 1 < len(sources)):
                    break
                continue
            except (urllib.error.URLError, http.client.HTTPException, OSError,
                    ValueError) as e:

                errors.append(f"{host_of(url)}: {type(e).__name__} "
                              f"{getattr(e, 'code', '')}".strip())
                if (attempt >= NET_ATTEMPTS or isinstance(e, ValueError)
                        or (idx + 1 < len(sources) and not (part.exists() and part.stat().st_size))):
                    break
                continue
    if prog.stopped():
        return False, m("stopped")
    return False, (m("errors", list="; ".join(plain(e) for e in errors))
                    if errors else m("no_mirrors"))

# ---------------------------------------------------------------------------
# zip
# ---------------------------------------------------------------------------
def safe_name(name: str) -> str | None:
    ""
    n = name.replace("\\", "/")
    if n.startswith("/") or n.startswith("//"):
        return None
    parts = []
    for p in n.split("/"):
        if p in ("", "."):
            continue
        if p == "..":
            return None
        parts.append(p)
    return "/".join(parts) if parts else None

def strip_prefix(name: str, strip_top: bool, strip_repo: bool) -> str | None:
    n = safe_name(name)
    if n is None:
        return None
    if strip_repo:

        if "/" in n:
            n = n.split("/", 1)[1]
        else:
            return None
    if strip_top and "/" in n:
        n = n.split("/", 1)[1]
    return n

def extract_zip(zip_path: Path, dest: Path, pick: list[str] | None = None,
                strip_top: bool = False, strip_repo: bool = False,
                progress: Progress | None = None, base_offset: int = 0,
                overwrite: bool = True) -> list[str]:
    ""
    prog = progress or Progress("")
    pats = pick or ["*"]
    written: list[str] = []
    with zipfile.ZipFile(zip_path) as z:
        names = [i for i in z.namelist() if not i.endswith("/")]
        for i, name in enumerate(names):
            rel = strip_prefix(name, strip_top, strip_repo)
            if rel is None:
                continue
            if not any(fnmatch.fnmatch(rel, p) for p in pats):
                continue
            out = dest.joinpath(*rel.split("/"))
            out.parent.mkdir(parents=True, exist_ok=True)
            if overwrite or not out.is_file():
                with z.open(name) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            written.append(rel)
            if (i % 25) == 0 and prog.cb:
                prog.update(base_offset, None,
                            m("extract_n", i=len(written), n=len(names)))
    return written

# ---------------------------------------------------------------------------
# pip
# ---------------------------------------------------------------------------

_PIP_DL = re.compile(r"Downloading\s+\S+\s+\(([\d.]+)\s?(KB|MB|GB)\)", re.IGNORECASE)
_PIP_UNITS = {"KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}

_PIP_DL_START = re.compile(r"^(?:Downloading|Resuming download)\b", re.IGNORECASE)

_PIP_PROGRESS = re.compile(r"^Progress (\d+) of (\d+)")
_PB_FLAGS = ["--progress-bar", "raw"]

_PB_USAGE = re.compile(r"option --progress-bar|invalid choice", re.IGNORECASE)

def pip_bytes_from_line(line: str) -> int:
    ""
    m = _PIP_DL.search(line)
    if not m:
        return 0
    try:
        return int(float(m.group(1)) * _PIP_UNITS[m.group(2).upper()])
    except (ValueError, KeyError):
        return 0

def _run_pip(cmd: list[str], cwd: Path, url: str, prog: Progress,
             base_offset: int, total_bytes: int,
             deadline: float) -> tuple[int, list[str], str, int]:
    ""
    q: queue.Queue = queue.Queue()
    try:
        # Never inherit a pipe another launcher thread may already be reading.
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), text=True,
                                encoding="utf-8", errors="replace")
    except (OSError, ValueError) as e:
        return -1, [f"{type(e).__name__}"], m("pip_no_start", err=type(e).__name__), 0

    def pump() -> None:
        try:
            for raw in proc.stdout:
                q.put(raw)
        except Exception as e:
            q.put("[" + plain(m("pip_read", err=type(e).__name__)) + "]")
        finally:
            q.put(None)

    threading.Thread(target=pump, daemon=True).start()
    started = time.monotonic()
    idle = started
    tail: list[str] = []
    reason = ""
    downloading = False
    confirmed = 0
    cur_total = 0
    cur_done = 0

    def emit(installing=False) -> None:
        v = confirmed + cur_done
        prog.update(base_offset + (min(v, total_bytes) if total_bytes else v),
                    total_bytes or None, m("installer_run") if installing or url == "local" else m("packages"), url)
    eof = False
    cap_msg = m("pip_cap", n=PIP_CAP_SEC)
    try:
        while True:
            now = time.monotonic()
            left = deadline - now
            if left <= 0:
                reason = cap_msg
                break

            allow = PIP_DL_STALL_SEC if downloading else PIP_STALL_SEC
            try:
                item = q.get(timeout=min(allow, left))
            except queue.Empty:
                now = time.monotonic()
                reason = cap_msg if now >= deadline else \
                    m("pip_silent", n=int(now - idle))
                break
            if item is None:
                eof = True
                break
            idle = time.monotonic()
            line = item.strip()
            if not line:
                continue
            tail.append(line)
            if len(tail) > 30:
                del tail[0]
            downloading = bool(_PIP_DL_START.match(line)
                               or _PIP_PROGRESS.match(line))
            add = pip_bytes_from_line(line)
            pr = _PIP_PROGRESS.match(line)
            if add:

                if cur_total:
                    confirmed += cur_total
                cur_total, cur_done = add, 0
                emit()
            elif pr:

                d, t = int(pr.group(1)), int(pr.group(2))
                cur_done = min(d, t)
                if t:
                    cur_total = t
                if d >= t and cur_total:
                    confirmed += cur_total
                    cur_total, cur_done = 0, 0
                emit()
            elif line.startswith(("Installing collected packages",
                                  "Successfully installed", "Saved ")):
                if cur_total:
                    confirmed += cur_total
                    cur_total, cur_done = 0, 0
                emit(installing=line.startswith("Installing collected packages"))
    finally:
        # Normal EOF can precede process exit. Let wait() collect its real status.
        if not eof and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
    try:
        rc = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        rc = -1
        reason = reason or m("pip_no_end")
    got = confirmed + cur_done
    if rc != 0 and "--progress-bar" in cmd and _PB_USAGE.search(" | ".join(tail)):

        return _run_pip([c for c in cmd if c not in ("--progress-bar", "raw")],
                        cwd, url, prog, base_offset, total_bytes, deadline)
    return rc, tail, reason, got

def pip_install(python: Path, requirements: Path, indexes: list[str],
                progress: Progress | None = None, total_bytes: int = 0,
                base_offset: int = 0, target: Path | None = None,
                no_deps: bool = False, repair_audio: bool = False) -> tuple[bool, str]:
    """Fetch the pinned Windows closure, then install it with no network resolver.

    The same cache and verification apply with or without the Prism executable.
    A failed download must never turn into an unpinned index install.
    """
    from . import packages
    prog = progress or Progress("")
    workdir = python.parent.parent
    try:
        batches, cached = packages.prepare(workdir.parent, requirements, prog, base_offset,
                                           no_deps=no_deps or repair_audio or target is not None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if prog.stopped():
            return False, m("stopped")
        return False, m("pip_err", why=str(exc)[:240])
    common = [str(python), "-X", "utf8", "-u", "-m", "pip", "--isolated", "install",
              "--no-index", "--no-deps", "--require-hashes", "--no-build-isolation",
              "--no-cache-dir", "--disable-pip-version-check", "--no-input",
              "--no-warn-script-location", *_PB_FLAGS]
    extra = []
    if target is not None:
        extra += ["--target", str(target)]
    if repair_audio:
        extra.extend(["--force-reinstall", "--only-binary=:all:"])
    for batch in batches:
        if prog.stopped():
            return False, m("stopped")
        prog.update(base_offset + total_bytes, total_bytes, m("installer_run"), "local")
        rc, tail, reason, _ = _run_pip(
            [*common, *extra, "-r", str(batch)], workdir, "local", prog,
            base_offset, total_bytes, time.monotonic() + PIP_CAP_SEC)
        if rc:
            return False, m("pip_err", why=plain(reason) or " | ".join(tail[-3:]) or str(rc))
    for path in (*batches, *cached):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    prog.update(base_offset + total_bytes, total_bytes, m("done"))
    return True, m("pip_host_ok", host="local")

def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
