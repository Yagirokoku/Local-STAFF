# -*- coding: utf-8 -*-
""
from __future__ import annotations

import hashlib
import importlib.util
import re
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .bootmsg import m, plain

HEAD_BYTES = 1 << 20
RECEIPT_NAME = ".receipt.json"

def hash_file(path: Path, full: bool = False) -> dict | None:
    ""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    try:
        with path.open("rb") as f:
            head = hashlib.sha256(f.read(HEAD_BYTES)).hexdigest()
            if size > HEAD_BYTES:
                f.seek(size - HEAD_BYTES)
                tail = hashlib.sha256(f.read(HEAD_BYTES)).hexdigest()
            else:
                tail = head
            sha = None
            if full:
                f.seek(0)
                h = hashlib.sha256()
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    h.update(b)
                sha = h.hexdigest()
    except OSError:
        return None
    out = {"size": size, "head": head, "tail": tail}
    if full:
        out["sha256"] = sha
    return out

def rpath(root: Path, rel: str) -> Path:
    return root.joinpath(*rel.split("/"))

def check_expect(entry: dict, root: Path, receipt: dict | None = None) -> tuple[bool, dict]:
    ""
    rel = entry["path"]
    p = rpath(root, rel)
    if rel.startswith("models/"):
        from . import model_trust
        if (not model_trust.safe_destination(root, p)
                or (root == model_trust.ROOT and model_trust.models().rejected(p))):
            return False, m("i_hash_diff")
    if not p.is_file():
        return False, m("i_no_file")
    rec = (receipt or {}).get(rel)
    want_size = entry.get("size")
    min_size = entry.get("min_size")
    got = None
    if want_size:
        got = p.stat().st_size
        if got != want_size:
            return False, m("i_size_diff", got=got, want=want_size)
    elif min_size:
        got = p.stat().st_size
        if got < min_size:
            return False, m("i_size_small", got=got, min=min_size)
    want_sha = entry.get("sha256") or (rec or {}).get("sha256")
    want_head = entry.get("head") or (rec or {}).get("head")
    want_tail = entry.get("tail") or (rec or {}).get("tail")
    if want_sha and want_size and want_size <= 8 << 20:

        got_full = hash_file(p, full=True)
        if not got_full:
            return False, m("i_unreadable")
        if got_full["sha256"] != want_sha:
            return False, m("i_hash_diff")
        return True, m("i_intact")
    if want_head or want_tail:
        got2 = hash_file(p)
        if not got2:
            return False, m("i_unreadable")
        if want_head and got2["head"] != want_head:
            return False, m("i_head_diff")
        if want_tail and got2["tail"] != want_tail:
            return False, m("i_tail_diff")
    return True, m("i_intact")

def pip_missing(names: list[str], python: Path | None = None) -> list[str]:
    ""
    py = Path(python) if python else None
    if py is not None and not py.is_file():

        return list(names)
    if py is not None:
        try:
            if py.resolve() != Path(sys.executable).resolve():
                code = ("import importlib.util, sys\n"
                        "def have(n):\n"
                        "    try:\n"
                        "        return importlib.util.find_spec(n) is not None\n"
                        "    except Exception:\n"
                        "        return False\n"
                        "miss = [n for n in sys.argv[1:] if not have(n)]\n"
                        "sys.stdout.write(' '.join(miss))\n")
                proc = subprocess.run([str(py), "-X", "utf8=1", "-c", code, *names],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True,
                                      encoding="utf-8", errors="replace", timeout=30)
                if proc.returncode == 0:
                    return proc.stdout.split()

                return list(names)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    miss = []
    for n in names:
        try:
            if importlib.util.find_spec(n) is None:
                miss.append(n)
        except (ImportError, ValueError, AttributeError):
            miss.append(n)
    return miss

CU12_DISTS = ("transcribe_cpp", "transcribe_cpp_native",
              "transcribe_cpp_native_cu12")

def cu12_state(sp: Path) -> tuple[str, str]:
    ""
    found: dict[str, list[str]] = {}
    for name in CU12_DISTS:
        try:
            dirs = sorted(sp.glob(name + "-*.dist-info"))
        except OSError:
            dirs = []
        vers = []
        for d in dirs:
            mm = re.match(re.escape(name) + r"-(\d[^-]*)\.dist-info$", d.name)
            if mm:
                vers.append(mm.group(1))
        found[name] = vers
    cu = found[CU12_DISTS[2]]
    if not cu:
        return "none", ""
    base, nat = found[CU12_DISTS[0]], found[CU12_DISTS[1]]
    if (len(cu) == 1 and len(base) == 1 and len(nat) == 1
            and cu[0] == base[0] == nat[0]):
        return "ok", cu[0]
    kind = "partial" if not base or not nat else "conflict"
    sheet = ",".join(f"{k.split('_')[-1]}:{'/'.join(v) or '-'}"
                     for k, v in found.items())
    return kind, sheet

def cu12_target_version(base_dir: Path) -> str:
    ""
    f = Path(base_dir) / "requirements-cuda-asr.txt"
    try:
        txt = f.read_text(encoding="utf-8")
    except OSError:
        return ""
    mm = re.search(r"(?m)^transcribe-cpp==([^\r\n]+)$", txt)
    return mm.group(1).strip() if mm else ""

def artifact_status(art: dict, root: Path, receipt: dict | None = None) -> dict:
    ""
    kind = art.get("kind")
    if kind == "pip":
        miss = pip_missing(art.get("imports") or [],
                           rpath(root, "runtime/python/python.exe"))

        bad = []
        for e in art.get("expect") or []:
            ok, why = check_expect(e, root, receipt)
            if not ok:
                bad.append(plain(m("i_bad_file", path=e["path"],
                                   why=plain(why))))

        if "cu12" in (art.get("id") or ""):
            st_cu, sheet = cu12_state(rpath(root, "runtime/python/Lib/site-packages"))
            if st_cu in ("partial", "conflict"):
                return {"status": "missing",
                        "detail": f"cu12 {st_cu}: {sheet}",
                        "missing_files": [], "cu12": st_cu}
        if miss:
            return {"status": "missing",
                    "detail": plain(m("i_pkgs_missing", names=", ".join(miss))),
                    "missing_files": []}
        if bad:
            return {"status": "missing", "detail": "; ".join(bad),
                    "missing_files": bad}
        return {"status": "ok", "detail": plain(m("i_pkgs_ok")),
                "missing_files": []}
    if kind in ("pip-boot", "exe", "python", "pip-target"):

        exp = art.get("expect") or []
        bad = []
        for e in exp:
            ok, why = check_expect(e, root, receipt)
            if not ok:
                bad.append(plain(m("i_bad_file", path=e["path"], why=plain(why))))
        if bad:
            return {"status": "missing", "detail": "; ".join(bad), "missing_files": bad}
        return {"status": "ok", "detail": plain(m("i_present")), "missing_files": []}

    bad = []
    all_missing = True
    for e in art.get("expect") or []:
        ok, why = check_expect(e, root, receipt)
        if not ok:
            bad.append(m("i_bad_file", path=e["path"], why=plain(why)))
            if why.get("k") != "i_no_file":
                all_missing = False
    if bad:
        st = "missing" if all_missing else "damaged"
        lines = [plain(b) for b in bad]
        return {"status": st, "detail": "; ".join(lines), "missing_files": lines}
    return {"status": "ok", "detail": plain(m("i_ok")), "missing_files": []}

def receipt_path(root: Path) -> Path:
    return root / "models" / RECEIPT_NAME

def load_receipt(root: Path) -> dict:
    p = receipt_path(root)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    rec = data.get("files")
    return rec if isinstance(rec, dict) else {}

def save_receipt(root: Path, records: dict) -> None:
    ""
    p = receipt_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if p.is_file():
        try:
            old = json.loads(p.read_text(encoding="utf-8")).get("files") or {}
        except (OSError, ValueError):
            old = {}
    old.update(records)
    body = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": f"{os.sys.version_info[0]}.{os.sys.version_info[1]}",
            "files": old}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)

def record_files(root: Path, rels: list[str], full_limit: int = 8 << 20) -> dict:
    ""
    out = {}
    for rel in rels:
        p = rpath(root, rel)
        if not p.is_file():
            continue
        info = hash_file(p, full=p.stat().st_size <= full_limit)
        if info:
            info["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
            out[rel] = info
    return out

def plan(manifest: dict, root: Path, receipt: dict | None = None,
         have_nvidia: bool = False, vc_needed: bool | None = None) -> list[dict]:
    ""
    out = []
    for art in manifest.get("artifacts") or []:
        if art.get("settings_only"):
            continue
        st = artifact_status(art, root, receipt)
        row = dict(art)
        row["status"] = st["status"]
        row["detail"] = st["detail"]
        row["missing_files"] = st["missing_files"]
        row["optional_tier"] = art.get("tier") in ("optional", "recommended", "nvidia",
                                                   "conditional")
        if art.get("tier") == "nvidia" and not have_nvidia:
            row["status"] = "skip"
            row["detail"] = plain(m("i_nvidia"))
        if art.get("kind") == "exe" and vc_needed:

            row["status"] = "missing"
            row["detail"] = plain(m("i_vc"))
        out.append(row)
    return out
