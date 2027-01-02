# -*- coding: utf-8 -*-
""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import cpu_runtime, gpu

_RAM_KIND = {20: "DDR", 21: "DDR2", 24: "DDR3", 26: "DDR4",
             30: "LPDDR4", 31: "LPDDR4X", 34: "DDR5", 35: "LPDDR5",
             36: "LPDDR5X"}

MT_HEAVY = "mt_idx9b"
MT_MID = "mt_hymt7b"
MT_LITE = "mt_idx2b"          # 2B, minimum size and CPU profile
MT_BY_SIZE = (MT_LITE, MT_MID, MT_HEAVY)

# GiB of dedicated adapter memory for the application only. Each pair is
# (warmed up before Start, working peak). The MT numbers already include
# both slots, KV, recurrent state and scratch at the shipped 6144-token ctx.
# Use the installed file size as a lower bound for non-standard weights.
CUDA_COSTS = {"asr": (1.05, 1.20), "vp": (0.40, 0.55), "diar": (0.0, 0.75),
              MT_LITE: (1.65, 1.70), MT_MID: (5.50, 5.55), MT_HEAVY: (5.50, 5.60)}
MT_WEIGHTS_GB = {MT_LITE: 1.23, MT_MID: 4.31, MT_HEAVY: 5.39}
MEM = {"asr_nemotron": (CUDA_COSTS["asr"][1], 1.5),
       MT_LITE: (CUDA_COSTS[MT_LITE][1], 1.9),
       MT_MID: (CUDA_COSTS[MT_MID][1], 5.2), MT_HEAVY: (CUDA_COSTS[MT_HEAVY][1], 6.4)}
# Maximum *additional* usage for the dedicated streaming copy. The 2/2.5 GiB
# start gate includes free space for ONNX and the OS. Do not add it to peak.
TWIN_GB = {"cuda": 0.90, "vulkan": 1.25}
TWIN_GATE_GB = {"cuda": 2.0, "vulkan": 2.5}
VRAM_MARGIN_GB = 0.40
KV_GB = 0.8  # upper bound for legacy callers without GGUF metadata
ASR_PIN = "asr_nemotron"
ASR_VRAM_MIN = 2.5
MT_VRAM_MIN = 4.5
VP_VRAM_GB = CUDA_COSTS["vp"][1]
DIAR_VRAM_MIN = CUDA_COSTS["diar"][1]

def vram_costs(hw: dict, mt_sizes: dict | None = None) -> dict:
    """Shared by the installer, live preflight and the settings preview."""
    from . import placement
    backend = "cuda" if hw.get("gpu_kind") == "nvidia" else "vulkan"
    costs = dict(CUDA_COSTS)
    if backend == "vulkan":
        # No comparable Windows process counters on our AMD/Intel test set.
        # Keep the Vulkan planner's larger driver allowance, including KV.
        for key in MT_BY_SIZE:
            base = MT_WEIGHTS_GB[key] + placement.OVERHEAD_EST_GB[backend]
            costs[key] = (base + .75, base + placement.KV_UNKNOWN_GB)
    for key in MT_BY_SIZE:
        extra = max(0., float((mt_sizes or {}).get(key) or 0.) - MT_WEIGHTS_GB[key])
        if extra:
            costs[key] = tuple(round(v + extra, 3) for v in costs[key])
    twin = (hw.get("gen") != "polaris" and hw.get("gpu_kind") != "igpu"
            and os.getenv("LOCALSTAFF_ASR_TWIN", "1") == "1"
            and os.getenv("LOCALSTAFF_HYBRID_ASR", "auto") != "0")
    # In a mixed setup both native runtimes still map a small CUDA context,
    # even when one of them has zero model layers assigned to the adapter.
    host = {"asr": (.25, .25), "mt": (.30, .35)} if backend == "cuda" else {}
    margin = max(VRAM_MARGIN_GB, float(hw.get("vram_margin_gb") or 0.))
    reserve = max(0., float(hw.get("vram_reserve_gb") or 0.))
    return dict(costs=costs, host=host, margin=margin, reserve=reserve, backend=backend,
                twin=TWIN_GB[backend] if twin else 0., gate=TWIN_GATE_GB[backend])

def forecast(profile: dict, model: str | None, devices: dict, streaming: bool) -> dict:
    """Application-only peak and free GiB required *before* the first load."""
    idle = peak = 0.
    mixed = "gpu" in devices.values()
    for part in ("asr", "mt", "diar", "vp"):
        if devices.get(part) == "gpu":
            a, b = profile["costs"].get(model if part == "mt" else part, (0., 0.))
        elif mixed and devices.get(part) == "cpu" and (part != "mt" or model):
            a, b = profile.get("host", {}).get(part, (0., 0.))
        else:
            continue
        idle += a
        peak += b
    twin = profile["twin"] if streaming and devices.get("asr") == "gpu" else 0.
    peak += twin
    required = max(peak + profile["margin"] if peak else 0.,
                   idle + profile["gate"] if twin else 0.)
    if peak:
        required += profile.get("reserve", 0.)
    return dict(load=round(idle, 3), peak=round(peak, 3), required=round(required, 3),
                twin=twin)

def asr_device(hw: dict) -> str:
    ""
    kind = hw.get("gpu_kind", "none")
    gen = hw.get("gen", "")
    vram = float(hw.get("vram_gb") or 0)
    if kind not in ("nvidia", "amd", "intel"):
        return "cpu"
    if gen == "polaris":
        # Older Vulkan drivers may load successfully but produce garbage.
        # NemotronASR checks a known speech sample before accepting this device.
        return "gpu" if kind == "amd" and vram >= 3.8 else "cpu"
    return "gpu" if vram >= ASR_VRAM_MIN else "cpu"

def asr_choice(asr_exist: dict[str, bool] | None = None,
               gpu_ok: bool = False) -> tuple[str, str]:
    ""
    return ASR_PIN, ("gpu" if gpu_ok else "cpu")

_HW: dict | None = None

def _ps(cmd: str, timeout: int = 25) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                           capture_output=True, text=True, timeout=timeout)
        return r.stdout or ""
    except Exception:
        return ""

_TAB = "[char]9"

def _ram() -> dict:
    ""
    out = _ps("Get-CimInstance Win32_PhysicalMemory | ForEach-Object { "
              f"'{{0}}{{1}}{{2}}{{1}}{{3}}{{1}}{{4}}' -f $_.Capacity, {_TAB}, "
              "$_.SMBIOSMemoryType, $_.MemoryType, $_.ConfiguredClockSpeed }")
    total = 0
    kind = ""
    clocks: list[int] = []
    n = 0
    for line in out.splitlines():
        p = line.split("\t")
        if len(p) < 3 or not p[0].strip().isdigit():
            continue
        n += 1
        total += int(p[0])
        if not kind:

            for i in (1, 2):
                v = int(p[i]) if p[i].strip().isdigit() else 0
                if v in _RAM_KIND:
                    kind = _RAM_KIND[v]
                    break
        if len(p) > 3 and p[3].strip().isdigit():
            clocks.append(int(p[3]))
    gb = round(total / 2**30)
    if not kind and clocks:

        c = max(clocks)
        kind = "DDR5" if c >= 4800 else "DDR4" if c >= 1600 else "DDR3"
    return {"ram_gb": gb, "ram_kind": kind,
            "ram_mhz": max(clocks) if clocks else 0, "ram_slots": n}

PIN_ENV = "LOCALSTAFF_GPU_INDEX"
_PIN: int | None = None
_EARLY: int | None = None

def pin_index(cfg_index=None) -> int | None:
    ""
    global _PIN
    raw = cfg_index if cfg_index not in (None, "") else os.environ.get(PIN_ENV)
    try:
        idx = int(str(raw).strip())
    except (TypeError, ValueError):
        return _PIN
    if idx < 0:
        return _PIN
    _PIN = idx
    return idx

def apply_pin(idx: int | None) -> str:
    ""
    if idx is None:
        return "карта не закреплена"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    return f"CUDA_VISIBLE_DEVICES={idx}"

def early_pin() -> str:
    ""
    global _EARLY
    idx = pin_index()
    if idx is None:
        try:
            idx = default_pin()
        except Exception:                # noqa: BLE001
            idx = None
    _EARLY = idx
    try:
        return apply_pin(idx)
    except Exception as e:               # noqa: BLE001
        return f"не задан ({e})"

def early_index() -> int | None:
    ""
    return _EARLY

def gpu_list() -> list:
    ""
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8)
    except Exception:                # noqa: BLE001
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            idx = int(p[0])
            free = float(p[2]) / 1024.0
            tot = float(p[3]) / 1024.0
        except (TypeError, ValueError):
            continue
        if tot <= 0.0:
            continue
        out.append((idx, p[1], round(free, 2), round(tot, 2)))
    return out

def default_pin() -> int | None:
    ""
    g = gpu_list()
    if len(g) < 2:
        return None
    return max(g, key=lambda x: (x[2], x[3]))[0]

def gpu_name(index: int | None) -> str:
    ""
    if index is None:
        return ""
    try:
        r = subprocess.run(["nvidia-smi", "-i", str(index),
                            "--query-gpu=name",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=8)
        return r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
    except Exception:
        return ""

def nvidia_smi_gpu(index: int | None, key: str) -> float | None:
    ""
    if index is None:
        return None
    try:
        r = subprocess.run(["nvidia-smi", "-i", str(index),
                            f"--query-gpu={key}",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=8)
        for line in r.stdout.splitlines():
            if line.strip().isdigit():
                return round(int(line.strip()) / 1024.0, 2)
    except Exception:
        pass
    return None

def vram_info(cfg_vram: float = 0.0, gpu_index=None) -> tuple:
    ""
    if cfg_vram and cfg_vram > 0:
        return float(cfg_vram), "config"
    i = gpu.info()
    idx = pin_index(gpu_index)
    if i["kind"] == "nvidia" and idx is not None:
        v = nvidia_smi_gpu(idx, "memory.total")
        if v and v >= 0.5:
            return round(v, 1), f"nvidia-smi:gpu{idx}"
    if i["kind"] == "nvidia":
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=8)
            best = 0.0
            for line in r.stdout.splitlines():
                try:
                    best = max(best, float(line.strip()) / 1024.0)
                except ValueError:
                    pass
            if best >= 0.5:
                return round(best), "nvidia-smi"
        except Exception:
            pass
    g = gpu.vulkan_vram_gb()
    if g:
        return round(g, 1), "vulkan"
    return round(gpu.amd_vram_gb(), 1), "wmi"

def vram_gb(cfg_vram: float = 0.0, gpu_index=None) -> float:
    ""
    return vram_info(cfg_vram, gpu_index)[0]

# ---------------------------------------------------------------------------

_P_LOCK = threading.Lock()
_WARM: threading.Thread | None = None
_W_LOCK = threading.Lock()

def _cache_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "Local STAFF" / "hw.json"

def _load_cache() -> dict | None:
    try:
        j = json.loads(_cache_path().read_text(encoding="utf-8"))
        if time.time() - float(j.get("ts", 0)) > 7 * 86400:
            return None
        h = j.get("hw")
        return h if isinstance(h, dict) and h.get("cpu") else None
    except Exception:
        return None

def _save_cache(h: dict):
    if h.get("cpu", "?") in ("?", "") or not h.get("ram_gb"):
        return
    try:
        p = _cache_path()
        p.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"ts": time.time(), "hw": h},
                                ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

def _collect() -> dict:
    ""
    cpu = ""
    cores_phys = 0

    out = _ps("(Get-CimInstance Win32_Processor | "
              "Select-Object -First 1 | "
              "ForEach-Object { \"$($_.Name)|$($_.NumberOfCores)\" })")
    for line in out.splitlines():
        if "|" in line:
            nm, _, cr = line.partition("|")
            cpu = " ".join(nm.split())
            try:
                cores_phys = int(cr.strip())
            except ValueError:
                cores_phys = 0
            break
        if line.strip() and not cpu:
            cpu = " ".join(line.split())
    i = gpu.info()
    cards = i.get("cards") or []

    name = i["name"]
    if not name and i["kind"] == "nvidia":
        name = next((c["name"] for c in cards
                     if "NVIDIA" in c["name"].upper()), "")
    igpu = i.get("igpu", "") or next(
        (c["name"] for c in cards if c.get("integrated")), "")
    if i["kind"] in ("nvidia", "amd", "intel"):
        v, src = vram_info(0.0)
    else:
        v, src = 0.0, "none"
    return {"cpu": cpu or "?", "cores_phys": cores_phys,
            "gpu": name or ("NVIDIA" if i["kind"] == "nvidia" else ""),
            "gpu_kind": i["kind"], "gen": i["gen"],
            "igpu": igpu, "cards": cards,
            "vram_gb": v, "vram_src": src, "vram_cfg": False,
            **_ram()}

def probe(force: bool = False, cfg_vram: float = 0.0,
          gpu_index=None) -> dict:
    ""
    global _HW
    idx = pin_index(gpu_index)
    if _HW is None or force:
        with _P_LOCK:
            if _HW is None or force:
                h = None if force else _load_cache()
                if h is not None:

                    cur = sorted(c.get("name", "") for c in
                                 (gpu.info().get("cards") or []))
                    old = sorted(c.get("name", "") for c in (h.get("cards") or []))
                    if cur and (cur != old or gpu.info().get("kind") != h.get("gpu_kind")):
                        h = None

                if h is None:
                    h = _collect()
                    _save_cache(h)
                elif h.get("vram_src") == "wmi":

                    g = gpu.vulkan_vram_gb()
                    if g and abs(float(h.get("vram_gb") or 0) - g) >= 0.5:
                        h["vram_gb"], h["vram_src"] = g, "vulkan"
                _HW = h
    cfg = float(cfg_vram or 0)
    if cfg <= 0 and idx is None:
        return _HW
    h = dict(_HW)
    if cfg > 0:
        h["vram_gb"], h["vram_cfg"], h["vram_src"] = cfg, True, "config"
    if idx is not None and h.get("gpu_kind") == "nvidia":
        v, src = vram_info(0.0, idx)
        h["vram_gb"], h["vram_src"], h["vram_cfg"] = v, src, False
        nm = gpu_name(idx)
        if nm:
            h["gpu"] = nm
        h["gpu_pin"] = idx
    return h

_CPU_TABLE: dict | None = None

def _load_cpu_table() -> dict:
    global _CPU_TABLE
    if _CPU_TABLE is not None:
        return _CPU_TABLE
    t: dict = {}
    try:
        pj = Path(__file__).resolve().parent / "cpu_profiles.json"
        j = json.loads(pj.read_text(encoding="utf-8"))
        if isinstance(j, dict) and j.get("version") == 1:
            t = j
    except Exception:
        t = {}
    _CPU_TABLE = t
    return t

def _norm_cpu_brand(s) -> str:
    ""
    s = str(s or "").lower()
    s = s.replace("(r)", " ").replace("(tm)", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*\d[\d.]*\s*ghz\s*$", "", s)
    return s.strip()

def _process_slots():
    """Logical processors actually available to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        if os.name == "nt":
            import ctypes as c
            mask, system = c.c_size_t(), c.c_size_t()
            if c.windll.kernel32.GetProcessAffinityMask(
                    c.c_void_p(-1), c.byref(mask), c.byref(system)):
                return mask.value.bit_count()
    return 0

def _usable_cores(h: dict) -> int:
    ""

    try:
        n = int(h.get("cores_phys") or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        try:

            n = max(1, (os.cpu_count() or 2) // 2)
        except Exception:
            n = 1
    aff = _process_slots()
    if aff > 0:
        n = min(n, aff)
    return max(1, n)

def cpu_tuning(h: dict | None = None) -> dict:
    """CPU product mode only. The table controls partial timing and is also
    the fallback when the OS cannot describe its topology. Explicit hardware
    snapshots stay independent of the local machine's efficiency classes.
    """
    topology = cpu_runtime.detect() if h is None else None
    hh = h if h is not None else probe()
    t = _load_cpu_table()
    brand = _norm_cpu_brand(hh.get("cpu", ""))
    row = None
    rule = ""
    for r in t.get("rows") or []:
        if not isinstance(r, dict):
            continue
        for sku in r.get("match") or []:
            sku_n = _norm_cpu_brand(sku)
            if not sku_n:
                continue
            if re.search(r"(?<![0-9a-z])" + re.escape(sku_n)
                         + r"(?![0-9a-z])", brand):
                row, rule = r, str(sku)
                break
        if row:
            break
    cores = topology.physical if topology else _usable_cores(hh)
    # A known high-end SKU can be restricted by affinity. Don't let ASR
    # and MT each claim almost all available processors at the same time.
    if row:
        try:
            workers = int(row.get("asr_threads", 1)) + int(row.get("mt_threads", 1))
        except (TypeError, ValueError, OverflowError):
            workers = cores + 1
        if workers > cores:
            row, rule = None, ""
            # A large host constrained to eight schedulable processors:
            # favor capture/ASR over the queued translation worker.
            if cores == 8 and _process_slots() == 8:
                row = {"asr_threads": 6, "mt_threads": 2, "partial_interval_s": 1.6}
                rule = "affinity=8"
    if row is None:
        best = None
        for r in t.get("core_fallback") or []:
            if not isinstance(r, dict):
                continue
            try:
                mc = int(r.get("min_cores") or 0)
            except (TypeError, ValueError):
                continue
            if cores >= mc and (best is None
                                or mc >= int(best.get("min_cores") or 0)):
                best = r
        row = best or {"asr_threads": 1, "mt_threads": 1,
                       "partial_interval_s": 3.0}
        rule = rule or f"cores={cores}"

    def _clamp(v, lo, hi, cast):
        try:
            v = cast(v)
        except (TypeError, ValueError):
            return lo
        return max(lo, min(hi, v))

    at = _clamp(row.get("asr_threads"), 1, max(1, cores), int)
    mt = _clamp(row.get("mt_threads"), 1, max(1, cores), int)
    itv = _clamp(row.get("partial_interval_s"), 0.5, 10.0, float)
    plan = {"asr_threads": at, "mt_threads": mt,
            "partial_interval_s": round(itv, 2), "rule": rule}
    if topology:
        return cpu_runtime.tune(topology, plan)
    # The fallback can also run under a restricted process affinity.
    slots = _process_slots()
    if slots and at + mt > slots:
        # Keep ASR ahead of live capture. On four logical slots, cutting
        # recognition to two workers costs turns even if MT finishes sooner.
        plan["asr_threads"] = min(at, max(1, slots - 1))
        plan["mt_threads"] = max(1, slots - plan["asr_threads"])
    return plan

def warm(cfg_vram: float = 0.0, gpu_index=None):
    ""
    global _WARM
    with _W_LOCK:
        if _WARM is not None and _WARM.is_alive():
            return
        _WARM = threading.Thread(target=_warm_run, args=(cfg_vram, gpu_index),
                                 name="hw-warm", daemon=True)
        _WARM.start()

def warm_done() -> bool:
    return _HW is not None

def _warm_run(cfg_vram: float, gpu_index=None):
    try:
        probe(cfg_vram=cfg_vram, gpu_index=gpu_index)
    except Exception:
        pass

def _mt_fit(model_gb, budget_gb, backend, margin=VRAM_MARGIN_GB):
    from . import placement
    return placement.plan_mt(backend=backend, free_gb=budget_gb,
                             free_source="estimate", model_bytes=model_gb * 2**30,
                             shape=None, layers=0, ctx=6144, margin_gb=margin)

def _fits_full_gpu(model_gb, budget_gb, backend="cuda", margin=VRAM_MARGIN_GB):
    return bool(_mt_fit(model_gb, budget_gb, backend, margin)["full_gpu"])

def _select_stack(hw, installed, *, free_gb=None, gpu_ok=None, mt_sizes=None,
                  cpu_mode=False, streaming=True):
    """One device policy. Prefer a full MT + dedicated preview to a larger MT.

    A model is eligible only if both its full placement and the active stack
    fit. The installer does not yet know the mic profile, so assume dual omni.
    """
    vram = max(0., float(hw.get("vram_gb") or 0))
    free = vram * .90 if free_gb is None else min(vram, max(0., float(free_gb)))
    kind = hw.get("gpu_kind")
    card = not cpu_mode and kind in ("nvidia", "amd", "intel")
    polaris = hw.get("gen") == "polaris"
    caps = gpu_ok if gpu_ok is not None else dict.fromkeys(("asr","mt","diar","vp"), True)
    devices = dict.fromkeys(("asr", "mt", "diar", "vp"), "cpu")
    profile = vram_costs(hw, mt_sizes)
    order = MT_BY_SIZE
    if card and vram > 8.5 and not polaris:
        order = MT_BY_SIZE[::-1] if vram >= 15 else (MT_MID, MT_LITE, MT_HEAVY)
    if cpu_mode:
        order = (MT_LITE,)
    models = [x for x in order if installed is None or installed.get(x)]
    model = min(models, key=MT_BY_SIZE.index) if models else None
    if card and caps.get("asr") and asr_device(hw) == "gpu" and free >= ASR_VRAM_MIN:
        devices["asr"] = "gpu"
        if forecast(profile, model, devices, False)["required"] > free:
            devices["asr"] = "cpu"
    want_twin = bool(streaming and devices["asr"] == "gpu" and profile["twin"])
    can_mt = card and caps.get("mt") and vram >= MT_VRAM_MIN and not polaris

    def fits(key, twin):
        used = forecast(profile, key, devices, twin)
        if used["required"] > free:
            return False
        if devices["mt"] != "gpu":
            return True
        # plan_mt includes its own KV and margin. Subtract only the other engines.
        room = free - profile["reserve"] - used["peak"] + profile["costs"][key][1]
        weights = max(MT_WEIGHTS_GB[key], float((mt_sizes or {}).get(key) or 0.))
        return _fits_full_gpu(weights, room, profile["backend"], profile["margin"])

    twin = want_twin
    if can_mt and models:
        devices["mt"] = "gpu"
        for trial in ((True, False) if want_twin else (False,)):
            best = next((key for key in models if fits(key, trial)), None)
            if best:
                model, twin = best, trial
                break
        else:
            devices["mt"] = "cpu"
    if devices["mt"] == "cpu" and forecast(profile, model, devices, twin)["required"] > free:
        twin = False

    # Avoid activating ONNX on small/busy adapters. On the rest, prioritize
    # diarization over the cheaper CPU voice check. Never sacrifice streaming.
    if (card and kind == "nvidia" and vram >= 7.0 and free >= 5.75
            and (twin or not want_twin)):
        for key in ("diar", "vp"):
            if caps.get(key):
                devices[key] = "gpu"
                if not fits(model, twin):
                    devices[key] = "cpu"
    stack = forecast(profile, model, devices, twin)
    stack["budget"] = round(free, 3)
    return model, devices, stack, can_mt

def startup_plan(hw: dict, mt_exist: dict[str, bool] | None = None, *,
                 free_gb: float | None = None, gpu_ok: dict | None = None,
                 cpu_mode: bool = False, mt_sizes: dict[str, float] | None = None) -> dict:
    """Untouched settings and installation defaults. Never replace a manual selection."""
    model, devices, _, _ = _select_stack(hw, mt_exist, cpu_mode=cpu_mode, mt_sizes=mt_sizes,
                                         free_gb=free_gb, gpu_ok=gpu_ok)
    return dict(asr_model="asr_tiny" if cpu_mode else ASR_PIN, mt_model=model,
                **{k + "_dev": v for k, v in devices.items()})

def recommend(hw: dict, mt_exist: dict[str, bool] | None = None,
              asr_exist: dict[str, bool] | None = None,
              free_gb: float | None = None, *, mt_sizes=None, gpu_ok=None) -> dict:
    """Same selection as startup_plan, with details for diagnostics and recovery."""
    if gpu_ok is None:
        gpu_ok = dict(asr=True, mt=True, vp=True,
                      diar=hw.get("gpu_kind") == "nvidia" and gpu.cuda_ready())
    avail = mt_exist or None
    kw = dict(free_gb=free_gb, mt_sizes=mt_sizes, gpu_ok=gpu_ok)
    model, devices, stack, can_mt = _select_stack(hw, avail, **kw)
    ideal, any_dev, ideal_stack, _ = _select_stack(hw, None, **kw)
    download = (ideal if any_dev["mt"] == "gpu" and avail and not avail.get(ideal)
                and (devices["mt"] != "gpu" or (ideal_stack["twin"] and not stack["twin"])
                     or MT_BY_SIZE.index(ideal) > MT_BY_SIZE.index(model))
                else None)
    ctx = headroom = None
    if devices["mt"] == "gpu":
        profile = vram_costs(hw, mt_sizes)
        room = stack["budget"] - profile["reserve"] - stack["peak"] + profile["costs"][model][1]
        weights = max(MT_WEIGHTS_GB[model], float((mt_sizes or {}).get(model) or 0.))
        fit = _mt_fit(weights, room, profile["backend"], profile["margin"])
        ctx = int(fit["ctx_selected"])
        headroom = round(min(fit["headroom_gb"], stack["budget"] - stack["required"]), 2)
        tier = {MT_LITE: "mid", MT_MID: "good", MT_HEAVY: "big"}[model]
        higher = any(avail and avail.get(k) for k in MT_BY_SIZE[MT_BY_SIZE.index(model)+1:])
        why = "not-installed" if download else ("degraded-tight" if higher else "")
    else:
        tier = "asronly" if devices["asr"] == "gpu" else "cpu"
        why = "cpu-tight" if can_mt else "cpu-card"
    return dict(tier=tier, asr_model=ASR_PIN, mt_model=model, diar="diar",
                **{k + "_dev": v for k, v in devices.items()},
                mt_why=why, mt_download=download, mt_ctx=ctx, mt_headroom_gb=headroom,
                free_gb=round(float(free_gb), 2) if free_gb is not None else None,
                free_source="measured" if free_gb is not None else "estimate",
                vram=stack)
