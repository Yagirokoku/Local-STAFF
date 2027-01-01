# -*- coding: utf-8 -*-
""
from __future__ import annotations

EN: dict[str, str] = {

    "start_host": "starting: {host}",
    "retry_n": "retry {n}/{max}: {file}",
    "resume_host": "resuming from {host}",
    "done": "done",
    "extract_n": "extracting {i}/{n}",
    "packages": "packages",
    "checking": "verifying file",
    "installer_run": "running installer",
    "from_pack": "taken from USB: {file}",
    "from_project": "copied from the project: {path}",

    "begin_item": "item: {id} ({kind})",
    "item_ok": "{id}: done",
    "item_err": "{id}: error — {why}",
    "already_in": "{id}: already in place",
    "stopped": "stopped by user",
    "ok_files": "done ({n} files)",
    "already": "already in place",

    "file_missing": "file did not appear",
    "size_diff": "size {got} ≠ expected {want}",
    "sha_diff": "sha256 mismatch",
    "head_diff": "head hash mismatch",
    "tail_diff": "tail hash mismatch",
    "no_mirrors": "no working mirror",
    "pip_silent": "pip silent for {n} s",

    "pip_ok": "pip: done — {why}",
    "pip_err": "pip: failed — {why}",
    "pip_no_start": "pip did not start: {err}",
    "pip_no_end": "pip did not finish after its output ended",
    "pip_read": "reading pip output failed: {err}",
    "pip_cap": "time limit exceeded ({n} s per index)",
    "dropped": "{id}: removed {file}",
    "drop_fail": "{id}: could not remove {file} ({err})",
    "unpacked": "{id}: unpacked {n} files into {dir}",
    "not_downloaded": "not downloaded: {ids}",
    "stale_worker": "readiness reset: install profile changed during download",
    "crash": "crash: {type}: {msg}",
    "pack_bad": "USB file {file}: {why}",
    "pack_ok": "ok (pack)",
    "pack_err": "pack: {err}",
    "pip_host_ok": "ok ({host})",
    "no_python": "no runtime/python/python.exe — download Python first",
    "no_req": "no {file}",
    "no_mirror": "no mirror for the installer",
    "inst_no_start": "installer did not start: {err}",
    "inst_code": "installer returned code {code}",
    "unknown_kind": "unknown kind={kind}",
    "copy_missing": "{path}: not in the project",
    "copied": "{id}: copied {path}",
    "err_file": "{file}: {why}",
    "errors": "{list}",

    "i_no_file": "missing file",
    "i_size_diff": "size {got} ≠ {want}",
    "i_size_small": "size {got} < {min}",
    "i_unreadable": "cannot be read",
    "i_hash_diff": "hash mismatch (file is damaged)",
    "i_head_diff": "head hash mismatch (file is damaged)",
    "i_tail_diff": "tail hash mismatch (file is damaged)",
    "i_intact": "intact",
    "i_pkgs_ok": "all packages present",
    "i_pkgs_missing": "missing: {names}",
    "i_present": "in place",
    "i_ok": "downloaded and intact",
    "i_nvidia": "needs an NVIDIA GPU — none found on this machine",
    "i_vc": "Windows has no msvcp140.dll — installer needed",
    "i_bad_file": "{path}: {why}",

    "l_console": "opening manually: {url}",
    "l_fail2": "the app exited without opening its port",
    "l_crash": "could not start the app: {type}: {msg}",
    "busy": "already downloading",
    "no_icon": "no icon file",
    "no_boot": "boot.html not found",
    "no_route": "no such address",
    "no_manifest": "manifest.json not found in this folder — copy the whole "
                   "program folder (with manifest.json)",
}

def m(key: str, **args) -> dict:
    ""
    tpl = EN.get(key, key)
    try:
        text = tpl.format(**args)
    except (KeyError, IndexError, ValueError):
        text = tpl
    return {"k": key, "a": args, "t": text}

def plain(v) -> str:
    ""
    if isinstance(v, dict):
        return str(v.get("t") or v.get("k") or "")
    return str(v or "")

def norm(v) -> dict:
    ""
    if isinstance(v, dict):
        return v
    return {"k": "", "a": {}, "t": str(v or "")}
