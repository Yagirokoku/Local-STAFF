# -*- coding: utf-8 -*-
""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

from . import downloader as dl
from . import integrity as ic

from .bootmsg import m, norm, plain

class Report:
    ""

    def __init__(self):
        self.stop = None
        self.lines: list[dict] = []
        self.done_bytes = 0
        self.total_bytes = 0
        self.cur = ""
        self.cur_msg: dict = {}
        self.cur_host = ""
        self.base = 0
        self.step = 0
        self.steps = 0

    def say(self, msg: str | dict) -> None:
        ""
        self.lines.append({"ts": time.strftime("%H:%M:%S"), **norm(msg)})
        if len(self.lines) > 400:
            del self.lines[:100]

    def start(self, art_id: str) -> None:
        ""
        self.cur = art_id
        self.cur_msg: dict = {}
        self.cur_host = ""

    def finish(self, size: int) -> None:
        ""
        self.base += max(0, int(size or 0))
        self.done_bytes = max(self.done_bytes, self.base)

    def cb(self, art_id: str, done, total, msg: str | dict, url: str):
        if art_id != self.cur:
            self.cur = art_id
        if done is not None:
            self.done_bytes = max(self.done_bytes, int(done))
        if msg:
            self.cur_msg = norm(msg)
        if url:
            self.cur_host = dl.host_of(url)

    def snapshot(self) -> dict:
        mb = 1024 * 1024
        total = self.total_bytes or 0
        done = min(self.done_bytes, total) if total else self.done_bytes
        pct = round(done * 100.0 / total, 1) if total else 0.0
        return {"done_mb": round(done / mb, 1),
                "total_mb": round(total / mb, 1), "pct": pct,
                "step": self.step, "steps": self.steps,
                "cur": self.cur, "msg": self.cur_msg, "host": self.cur_host,
                "log": self.lines[-25:]}

def pack_dir(root: Path) -> Path | None:
    d = root / "pack"
    return d if d.is_dir() else None

def install_pip(art: dict, root: Path, rep: Report) -> tuple[bool, dict]:
    ""
    py = root / "runtime" / "python" / "python.exe"
    req = root / (art.get("requirements") or "requirements-lock.txt")
    if not py.is_file():
        return False, m("no_python")
    if not req.is_file():
        return False, m("no_req", file=req.name)

    cu12_sync = None
    # Older Prism catalogs installed pure Python audio wheels. pip otherwise
    # considers their versions satisfied and keeps the broken installation.
    repair_audio = False
    if art.get("id") == "libs" and art.get("expect") and art.get("imports"):
        broken = any(not ic.check_expect(e, root)[0] for e in art["expect"])
        if broken and not ic.pip_missing(art["imports"], py):
            pins = [line for line in req.read_text("utf8").splitlines()
                    if line.startswith(("sounddevice==", "soundfile=="))]
            if len(pins) == 2:
                repair_audio = True
                req = root / "runtime/.tmp/repair-audio.txt"
                req.parent.mkdir(parents=True, exist_ok=True)
                req.write_text("\n".join(pins) + "\n", encoding="utf8")
    if req.name == "requirements-lock.txt":
        sp = py.parent / "Lib" / "site-packages"

        st_cu, ver_cu = ic.cu12_state(sp)
        if st_cu == "ok":
            cu12_sync = ver_cu
        elif st_cu in ("partial", "conflict"):

            cu12_sync = ic.cu12_target_version(req.parent)
    if cu12_sync:
        txt = req.read_text(encoding="utf-8")
        txt2 = re.sub(r"(?m)^transcribe-cpp==[^\r\n]+$",
                      "transcribe-cpp==" + cu12_sync, txt)
        txt2 = re.sub(r"(?m)^transcribe-cpp-native==[^\r\n]+$",
                      "transcribe-cpp-native==" + cu12_sync, txt2)
        if txt2 != txt:
            tmpdir = root / "runtime" / ".tmp"
            tmpdir.mkdir(parents=True, exist_ok=True)
            req = tmpdir / "requirements-lock-cu12sync.txt"
            req.write_text(txt2, encoding="utf-8")
    target = ic.rpath(root, str(art["target"])) if art.get("target") else None
    prog = dl.Progress(art["id"], rep.cb, stop=rep.stop)
    indexes = art.get("indexes") or ["https://pypi.org/simple"]
    ok, why = dl.pip_install(py, req, indexes, prog,
                             total_bytes=int(art.get("size") or 0),
                             base_offset=rep.base, target=target,
                             no_deps=bool(art.get("no_deps")),
                             **({"repair_audio": True} if repair_audio else {}))
    if ok and art.get("id") == "libs":
        for e in art.get("expect") or []:
            ok, detail = ic.check_expect(e, root)
            if not ok:
                why = m("i_bad_file", path=e["path"], why=plain(detail))
                break
    if cu12_sync and req.is_file() and req.name == "requirements-lock-cu12sync.txt":
        try:
            req.unlink()
        except OSError:
            pass
    if ok:
        rep.say(m("pip_ok"))
    else:
        rep.say(m("pip_err", why=plain(why)))
    if ok:
        for hook in art.get("post") or []:
            if hook.startswith("drop:"):
                p = ic.rpath(root, hook.split(":", 1)[1])
                if p.is_file():
                    try:
                        p.unlink()
                        rep.say(m("dropped", id=art["id"], file=p.name))
                    except OSError as e:
                        rep.say(m("drop_fail", id=art["id"], file=p.name, err=e))
    return ok, why

def install_zip(art: dict, root: Path, rep: Report) -> tuple[bool, dict]:
    ""
    prog = dl.Progress(art["id"], rep.cb, stop=rep.stop)
    off = rep.base
    tmp = root / "runtime" / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    zip_path = tmp / (art["id"] + ".zip")
    ok, why = dl.download(art.get("mirrors") or [], zip_path,
                          size=art.get("size"), sha256=art.get("sha256"),
                          head=art.get("head"), tail=art.get("tail"),
                          progress=prog, pack_dir=pack_dir(root), base_offset=off)
    if not ok:
        return False, why
    off += zip_path.stat().st_size
    written: list[str] = []
    for t in art.get("targets") or []:
        dest = ic.rpath(root, t["dest"])
        w = dl.extract_zip(zip_path, dest, t.get("pick"),
                           strip_top=bool(t.get("strip_top")),
                           strip_repo=bool(t.get("strip_repo")),
                           progress=prog, base_offset=off)
        written.extend(f"{t['dest']}/{x}" for x in w)
        rep.say(m("unpacked", id=art["id"], n=len(w), dir=t["dest"]))
    for hook in art.get("post") or []:
        if hook.startswith("llama_version:"):
            for t in art.get("targets") or []:
                dl.write_text(ic.rpath(root, t["dest"]) / "VERSION.txt",
                              f"llama.cpp {hook.split(':', 1)[1]}\n"
                              f"installed by bootstrap {time.strftime('%Y-%m-%d %H:%M')}\n")
    zip_path.unlink(missing_ok=True)
    return True, m("done")

def install_zip_files(art: dict, root: Path, rep: Report) -> tuple[bool, dict]:
    ""
    prog = dl.Progress(art["id"], rep.cb, stop=rep.stop)
    off = rep.base
    tmp = root / "runtime" / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    last = ""
    for f in art.get("files") or []:
        zp = tmp / (Path(f["path"]).stem + ".zip")
        ok, why = dl.download(f.get("mirrors") or [], zp, size=f.get("size"),
                              sha256=f.get("sha256"), head=f.get("head"),
                              tail=f.get("tail"), progress=prog,
                              pack_dir=pack_dir(root), base_offset=off)
        if not ok:
            return False, m("err_file", file=Path(f["path"]).name, why=plain(why))
        off += zp.stat().st_size
        dest = ic.rpath(root, f["path"]).parent
        w = dl.extract_zip(zp, dest, f.get("pick"), strip_top=bool(f.get("strip_top")),
                           progress=prog, base_offset=off)
        written.extend(f"{dest.relative_to(root).as_posix()}/{x}" for x in w)
        zp.unlink(missing_ok=True)
        last = why
    for hook in art.get("post") or []:
        if hook.startswith("llama_version:"):
            dl.write_text(root / "runtime" / "llama" / "VERSION.txt",
                          f"llama.cpp {hook.split(':', 1)[1]} (CUDA)\n")
    return True, m("done")

def _install_gzip(f: dict, root: Path, dest: Path, prog, off: int):
    """Verify each archive before reading it, then verify the bounded output."""
    from .model_trust import safe_destination
    packed = dest.with_name(dest.name + ".gz")
    if not safe_destination(root, packed):
        return False, m("sha_diff")
    why = m("sha_diff")
    for url, pin in zip(f["url"], f["gzip"], strict=True):
        if prog.stopped():
            return False, m("stopped")
        ok, why = dl.download([url], packed, size=pin["size"], sha256=pin["sha256"],
                              progress=prog, pack_dir=pack_dir(root), base_offset=off)
        if not ok:
            if prog.stopped():
                return False, m("stopped")
            # A partial gzip stream from one host cannot resume on another.
            packed.with_name(packed.name + ".part").unlink(missing_ok=True)
            continue
        stage = None
        try:
            digest = hashlib.sha256()
            left = f["size"]
            with gzip.open(packed, "rb") as src, tempfile.NamedTemporaryFile(
                    dir=dest.parent, delete=False) as out:
                stage = Path(out.name)
                while left and not prog.stopped():
                    block = src.read(min(left, 1 << 20))
                    if not block:
                        break
                    left -= len(block)
                    digest.update(block)
                    out.write(block)
                if prog.stopped():
                    return False, m("stopped")
                if left or src.read(1) or digest.hexdigest() != f["sha256"]:
                    return False, m("sha_diff")
            if not safe_destination(root, dest) or prog.stopped():
                return False, m("stopped") if prog.stopped() else m("sha_diff")
            os.replace(stage, dest)
            return True, "ok"
        except (EOFError, gzip.BadGzipFile, zlib.error):
            return False, m("sha_diff")
        finally:
            if stage:
                stage.unlink(missing_ok=True)
            packed.unlink(missing_ok=True)
    return False, why

def install_files(art: dict, root: Path, rep: Report) -> tuple[bool, dict]:
    ""
    prog = dl.Progress(art["id"], rep.cb, stop=rep.stop)
    off = rep.base
    written = []
    for f in art.get("files") or []:
        if prog.stopped():
            return False, m("stopped")
        dest = ic.rpath(root, f["path"])
        transfer = f["gzip"][0]["size"] if f.get("gzip") else f.get("size")
        if f["path"].startswith("models/"):
            from .model_trust import safe_destination
            if not safe_destination(root, dest):
                return False, m("err_file", file=dest.name, why="Unsafe destination")
        # A retry for a missing companion should not fetch a complete model again.
        if (dest.is_file() and not dest.is_symlink() and f.get("sha256")
                and dest.stat().st_size == f.get("size")):
            prog.update(off, None, m("checking"))
            if dl.verify(dest, f["size"], f["sha256"], None, None, cancelled=prog.stopped)[0]:
                off += transfer
                prog.update(off, None, m("already"))
                written.append(f["path"])
                continue
            if prog.stopped():
                return False, m("stopped")
        if f.get("copy"):
            src = ic.rpath(root, f["copy"])
            if src.is_file():
                ok, why = dl.copy_checked(src, dest, f.get("size"), f.get("sha256"), prog, off)
                if not ok:
                    return False, m("err_file", file=dest.name, why=plain(why))
                off += dest.stat().st_size
                prog.update(off, None, m("from_project", path=f["copy"]))
                written.append(f["path"])
                rep.say(m("copied", id=art["id"], path=f["path"]))
                continue
            if not f.get("url"):
                return False, m("copy_missing", path=f["copy"])

        if f.get("gzip"):
            ok, why = _install_gzip(f, root, dest, prog, off)
        else:
            ok, why = dl.download(f.get("url") or art.get("mirrors") or [], dest,
                                  size=f.get("size"), sha256=f.get("sha256"),
                                  head=f.get("head"), tail=f.get("tail"),
                                  progress=prog, pack_dir=pack_dir(root),
                                  base_offset=off)
        if not ok:
            return False, m("err_file", file=Path(f["path"]).name, why=plain(why))
        off += transfer or dest.stat().st_size
        written.append(f["path"])
    return True, m("ok_files", n=len(written))

def install_exe(art: dict, root: Path, rep: Report) -> tuple[bool, dict]:
    """Launch the verified Visual C++ installer with its own consent dialog."""
    mirrors = art.get("mirrors") or []
    if not mirrors:
        return False, m("no_mirror")
    name = Path(mirrors[0].split("?")[0]).name or "installer.exe"
    tmp = root / "runtime" / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    dst = tmp / name
    prog = dl.Progress(art["id"], rep.cb, stop=rep.stop)
    ok, why = dl.download(mirrors, dst, size=art.get("size"), sha256=art.get("sha256"),
                          head=art.get("head"), tail=art.get("tail"), progress=prog,
                          pack_dir=pack_dir(root), base_offset=rep.base)
    if not ok:
        return False, why
    prog.update(rep.base + dst.stat().st_size, None, m("installer_run"), mirrors[0])
    args = art.get("args") or ["/install", "/norestart"]
    try:
        proc = subprocess.run([str(dst), *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        return False, m("inst_no_start", err=type(e).__name__)
    code = proc.returncode

    if code in (0, 1638, 3010):
        dst.unlink(missing_ok=True)
        return True, m("inst_code", code=code)
    return False, m("inst_code", code=code)

def install_artifact(art: dict, root: Path, rep: Report) -> tuple[bool, dict, list[str]]:
    ""
    kind = art.get("kind")
    rep.say(m("begin_item", id=art["id"], kind=kind))
    if kind in ("pip", "pip-target"):
        ok, why = install_pip(art, root, rep)
        return ok, why, []
    if kind == "zip" and art.get("files"):
        ok, why = install_zip_files(art, root, rep)
    elif kind == "zip":
        ok, why = install_zip(art, root, rep)
    elif kind == "exe":
        ok, why = install_exe(art, root, rep)
    elif kind in ("files", "copy"):
        ok, why = install_files(art, root, rep)
    else:
        return False, m("unknown_kind", kind=kind), []
    if not ok:
        return False, why, []
    rels = [e["path"] for e in art.get("expect") or []]
    return True, why, rels

def run_installs(rows: list[dict], ids: list[str], root: Path,
                 rep: Report, stop: dict | None = None) -> dict:
    ""
    results: dict[str, dict] = {}
    todo = [r for r in rows if r["id"] in ids]
    rep.total_bytes = sum(int(r.get("size") or 0) for r in todo)
    rep.base = 0
    rep.done_bytes = 0
    rep.stop = stop
    rep.steps = len(todo)
    rep.step = 0
    for r in todo:
        if stop and stop.get("stop"):
            rep.say(m("stopped"))
            break
        size = int(r.get("size") or 0)
        rep.step += 1
        rep.start(r["id"])

        st = ic.artifact_status(r, root, ic.load_receipt(root))
        if st["status"] == "ok":
            results[r["id"]] = {"ok": True, "why": m("already")}
            rep.say(m("already_in", id=r["id"]))
            rep.finish(size)
            continue
        ok, why, rels = install_artifact(r, root, rep)
        if stop and stop.get("stop") and not ok:
            rep.say(m("stopped"))
            break
        results[r["id"]] = {"ok": ok, "why": why}
        if ok and rels:
            rec = ic.record_files(root, rels)
            if rec:
                ic.save_receipt(root, rec)
        rep.say(m("item_ok", id=r["id"]) if ok
                    else m("item_err", id=r["id"], why=plain(why)))
        rep.finish(size)
    return results

def free_gb(root: Path) -> float:
    try:
        return shutil.disk_usage(root).free / 2 ** 30
    except OSError:
        return -1.0

def have_nvidia() -> bool:
    ""
    try:
        import subprocess
        if subprocess.run(["nvidia-smi", "-L"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0:
            return True
    except (OSError, ValueError):
        pass
    try:
        from . import gpu
        return any("NVIDIA" in n.upper() for n in gpu._adapter_names())
    except Exception:                        # noqa: BLE001
        return False

def vc_redist_needed() -> bool:
    ""
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return not (sys32 / "msvcp140.dll").is_file()
