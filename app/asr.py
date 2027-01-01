# -*- coding: utf-8 -*-
""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

def _register_local_cuda_libs():
    ""
    import ctypes
    for d in (_ROOT / "runtime" / "llama", _ROOT / "runtime" / "cuda12"):
        if not d.exists():
            continue
        try:
            os.add_dll_directory(str(d))       # Python >= 3.8
        except (AttributeError, OSError):
            pass
        os.environ["PATH"] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"
        for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
            p = d / name
            if p.exists():
                try:
                    ctypes.CDLL(str(p))
                except OSError:
                    pass

_register_local_cuda_libs()

_VRAM_TTL = 4.0
_VRAM_AT = -1e9
_VRAM_VAL = -1.0
_SIZES: dict = {}

def free_vram_gb(force: bool = False) -> float:
    ""
    global _VRAM_AT, _VRAM_VAL
    now = time.monotonic()
    if not force and _VRAM_VAL >= 0.0 and now - _VRAM_AT < _VRAM_TTL:
        return _VRAM_VAL
    val = _free_vram_uncached()
    _VRAM_AT, _VRAM_VAL = now, val
    return val

def free_vram_age_s():
    ""
    if _VRAM_VAL < 0.0:
        return None
    return round(time.monotonic() - _VRAM_AT, 1)

def _free_vram_uncached() -> float:
    ""
    try:
        from . import hw
        idx = hw.pin_index()
    except Exception:
        idx = None
    if idx is not None:

        try:
            v = hw.nvidia_smi_gpu(idx, "memory.free")
            if v is not None:
                return float(v)
        except Exception:
            pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        vals = [int(x.strip()) for x in out.stdout.split() if x.strip().isdigit()]
        if vals:
            return max(vals) / 1024
    except Exception:
        pass
    try:
        total = hw.vram_gb()
    except Exception:
        return 0.0
    if total <= 0:
        return 0.0
    held = (_dir_size_gb(_ROOT / "models" / "asr-nemotron") +
            _dir_size_gb(_ROOT / "models" / "langid"))
    return max(0.0, total - min(held, total))

def _dir_size_gb(d: Path) -> float:
    ""
    key = str(d)
    if key in _SIZES:
        return _SIZES[key]
    try:
        v = sum(f.stat().st_size for f in d.rglob("*")
                if f.is_file() and not f.name.startswith(".")) / 2**30
    except Exception:
        return 99.0
    _SIZES[key] = v
    return v
