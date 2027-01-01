# -*- coding: utf-8 -*-
""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

VULKAN_HINT = "Не найден Vulkan. Перезапустите приложение и загрузите недостающие компоненты."

_VK_PROPS_BYTES = 4096
_VK_MEM_BYTES = 4096

def _adapter_names() -> list[str]:
    ""
    return [n for n, _, _ in _adapters()]

_ADAPTERS: list | None = None

def _adapters(force: bool = False) -> list[tuple]:
    ""
    global _ADAPTERS
    if _ADAPTERS is not None and not force:
        return _ADAPTERS
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | "
             "ForEach-Object { ('{0}{1}{2}{1}{3}' -f $_.Name, [char]9, "
             "$_.AdapterRAM, $_.DeviceID) }"],
            capture_output=True, text=True, timeout=20)
        res = []
        for line in out.stdout.splitlines():
            parts = line.split("\t")
            if not parts[0].strip():
                continue
            ram = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else 0
            dev = parts[2].strip().upper() if len(parts) > 2 else ""
            res.append((parts[0].strip(), ram, dev))
        _ADAPTERS = res
    except Exception:
        return []
    return _ADAPTERS

def amd_vram_gb(min_gb: float = 3.0) -> float:
    ""
    g = max((ram / 2**30 for n, ram, _ in _adapters()
             if _is_gpu_card(n) and ram), default=0.0)
    return min(g, 4.0) if g >= min_gb else 0.0

def _is_gpu_card(n: str) -> bool:
    u = n.upper()
    return ("RADEON" in u or "ARC" in u
            or ("AMD" in u and "GRAPHICS" not in u))

def _is_igpu(n: str) -> bool:
    ""
    u = n.upper()
    if "UHD GRAPHICS" in u or "IRIS" in u:
        return True
    if "RADEON" in u:
        # Ryzen APUs may carry the RX prefix too (RX Vega 10 Graphics).
        # Keep discrete RX Vega 56/64 eligible even if WMI omits "RX".
        if re.search(r"\bVEGA\s*(?:[23678]|10|11)\b", u):
            return True
        if re.search(r"\bVEGA\s*(?:56|64)\b", u):
            return False

        return not re.search(r"\b(?:RX|WX|PRO|HD)\b", u)
    if "ARC" in u:

        return not re.search(r"\b[AB]\d{3}\b", u)
    return False

def _amd_gen(name: str, dev: str = "") -> str:
    ""
    u = name.upper()
    if "VEGA" in u or "RADEON VII" in u:
        return "vega"

    m = re.search(r"\b(?:RX|W)\s*V?([5-9])\d{3}\b", u)
    if m:
        return {"5": "rdna1", "6": "rdna2"}.get(m.group(1), "rdna3")

    if "POLARIS" in u:
        return "polaris"
    m = re.search(r"\b(?:RX|W)\s*([45])\d{2}\b", u)
    if m:
        return "polaris"

    m = re.search(r"DEV_([0-9A-F]{4})", dev)
    if m:
        did = int(m.group(1), 16)
        if 0x7310 <= did <= 0x731F or did in (0x7340, 0x7341, 0x7343, 0x734B):
            return "rdna1"
        if 0x6860 <= did <= 0x687F:
            return "vega"
        if 0x6700 <= did <= 0x67FF or did == 0x699F:
            return "polaris"
    return ""

_GEN: str | None = None

def amd_gen(force: bool = False) -> str:
    ""
    global _GEN
    if _GEN is None or force:
        g = ""

        for only_d in (True, False):
            for n, _, dev in _adapters():
                if not _is_gpu_card(n):
                    continue
                if only_d and _is_igpu(n):
                    continue
                g = _amd_gen(n, dev)
                if g:
                    break
            if g:
                break
        _GEN = g
    return _GEN

def vk_safe_env(gen: str | None = None) -> dict:
    ""
    g = amd_gen() if gen is None else gen
    if g == "polaris":
        return {"GGML_VK_DISABLE_COOPMAT": "1",
                "GGML_VK_DISABLE_COOPMAT2": "1",
                "GGML_VK_DISABLE_F16": "1",
                "GGML_VK_DISABLE_GRAPH_OPTIMIZE": "1",
                "GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}
    if g == "rdna1":

        return {"GGML_VK_DISABLE_COOPMAT": "1",
                "GGML_VK_DISABLE_COOPMAT2": "1",
                "GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR": "1",
                "GGML_VK_DISABLE_FA_FLIP": "1",
                "GGML_VK_DISABLE_F16": "1"}
    if g == "vega":
        return {"GGML_VK_DISABLE_COOPMAT": "1",
                "GGML_VK_DISABLE_COOPMAT2": "1"}
    return {}

def _vk_types() -> dict:
    ""
    return {str(d.get("name", "")).upper(): d.get("type", "")
            for d in _vk_scan()}

def _integrated(n: str, vk: dict | None = None) -> bool:
    t = (vk or _vk_types()).get(n.upper())
    if t in ("discrete", "integrated"):
        return t == "integrated"
    return _is_igpu(n)

def detect() -> dict:
    names = _adapter_names()
    vk = _vk_types()
    has_n = any("NVIDIA" in n.upper() for n in names)

    amd_d = [n for n in names if ("RADEON" in n.upper() or "AMD" in n.upper())
             and not _integrated(n, vk)]
    intel_d = [n for n in names if "ARC" in n.upper()
               and not _integrated(n, vk)]
    igpus = [n for n in names if _integrated(n, vk)]
    discrete = amd_d + intel_d
    best = ""
    if has_n:
        kind = "nvidia"
    elif discrete:
        kind = "amd" if amd_d else "intel"
        best = discrete[0]
    elif igpus:

        kind = "igpu"
    elif names:
        kind = "other"
    else:
        kind = "none"
    return {"kind": kind, "name": best,

            "discrete": bool(amd_d or intel_d or has_n),
            "igpu": igpus[0] if igpus else "",
            "cards": [{"name": n, "integrated": _integrated(n, vk)}
                      for n in names],
            "gen": amd_gen()}

_INFO: dict | None = None

def info(force: bool = False) -> dict:
    ""
    global _INFO, _ADAPTERS, _GEN
    if _INFO is None or force:
        _ADAPTERS = None
        _GEN = None
        _INFO = detect()
    return _INFO

def mt_backend(cuda_ok: bool, vulkan_ready: bool, force: str = "auto") -> tuple:
    ""
    if force == "cpu":
        return "cpu", ""
    if force == "cuda" and cuda_ok:
        return "cuda", ""
    if force == "vulkan" and vulkan_ready:
        return "vulkan", ""
    if cuda_ok:
        return "cuda", ""
    i = info()
    if i["kind"] == "igpu" and not i.get("discrete"):

        return "cpu", ("Встроенная графика процессора не подходит: "
                       "переводчик будет работать на процессоре")
    if vulkan_ready:
        return "vulkan", ""
    if i["kind"] in ("amd", "intel"):
        return "cpu", VULKAN_HINT
    return "cpu", ""

def onnx_providers(prefer_gpu: bool) -> list:
    ""
    if not prefer_gpu:
        return []
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return []
    out = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
        if p in avail:
            out.append(p)
    if out:
        out.append("CPUExecutionProvider")
    return out

ORT_GPU_REL = "runtime/ortgpu"
_ORT_GPU: Path | None = None
_cuda_off = False

def _nvidia_here() -> bool:
    ""
    try:
        import shutil
        if shutil.which("nvidia-smi"):
            return True
        return Path(r"C:\Windows\System32\nvidia-smi.exe").is_file()
    except Exception:
        return False

def ort_gpu_setup(kill: str | None = None) -> bool:
    ""
    global _ORT_GPU
    if _ORT_GPU is not None:
        return True
    if _cuda_off:
        return False
    if (kill or os.environ.get("LOCALSTAFF_DIAR_CUDA", "")) in ("0", "off"):
        return False
    root = Path(__file__).resolve().parents[1]
    d = root / ORT_GPU_REL.replace("/", os.sep)
    llama = root / "runtime" / "llama"
    if not d.is_dir() or not (llama / "cublas64_12.dll").is_file():

        return False
    if not _nvidia_here():
        return False
    dirs = [str(llama)] + [str(p) for p in sorted((d / "nvidia").glob("*/bin"))]
    os.environ["PATH"] = ";".join(dirs) + ";" + os.environ.get("PATH", "")
    for p in dirs:
        try:
            os.add_dll_directory(p)
        except (OSError, AttributeError):
            pass
    sys.path.insert(0, str(d))
    _ORT_GPU = d
    return True

def ort_gpu_attached() -> bool:
    ""
    return _ORT_GPU is not None

def ort_gpu_present() -> bool:
    ""
    root = Path(__file__).resolve().parents[1]
    d = root / ORT_GPU_REL.replace("/", os.sep)
    llama = root / "runtime" / "llama"
    return d.is_dir() and (llama / "cublas64_12.dll").is_file()

def disable_cuda() -> None:
    ""
    global _cuda_off
    _cuda_off = True

def cuda_ready() -> bool:
    ""
    if _cuda_off:
        return False
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False

_CAP: float | None = None

def nvidia_cap() -> float:
    ""
    global _CAP
    if _CAP is not None:
        return _CAP
    _CAP = 0.0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8,
            creationflags=0x08000000 if os.name == "nt" else 0)
        for line in r.stdout.splitlines():
            try:
                _CAP = max(_CAP, float(line.strip()))
            except ValueError:
                pass
    except Exception:
        pass
    return _CAP

_VK_VRAM: float | None = None
_VK_DEVS: list | None = None

_VK_KIND = {1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}

def _vk_scan(force: bool = False) -> list:
    ""
    global _VK_DEVS
    if _VK_DEVS is not None and not force:
        return _VK_DEVS
    out: list = []
    try:
        import ctypes
        vk = ctypes.CDLL("vulkan-1.dll")

        class _VkInstanceCreateInfo(ctypes.Structure):

            # («pCreateInfo is NULL», VUID-vkCreateInstance-pCreateInfo-

            _fields_ = [("sType", ctypes.c_int32),
                        ("pNext", ctypes.c_void_p),
                        ("flags", ctypes.c_uint32),
                        ("pApplicationInfo", ctypes.c_void_p),
                        ("enabledLayerCount", ctypes.c_uint32),
                        ("ppEnabledLayerNames", ctypes.c_void_p),
                        ("enabledExtensionCount", ctypes.c_uint32),
                        ("ppEnabledExtensionNames", ctypes.c_void_p)]

        ici = _VkInstanceCreateInfo()
        ici.sType = 1        # VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
        inst = ctypes.c_void_p()
        if vk.vkCreateInstance(ctypes.byref(ici), None,
                               ctypes.byref(inst)) != 0:
            raise OSError("vkCreateInstance")
        try:
            n = ctypes.c_uint32(0)
            if vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n),
                                             None) != 0 or n.value == 0:
                raise OSError("нет устройств Vulkan")
            devs = (ctypes.c_void_p * n.value)()
            if vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n),
                                             devs) != 0:
                raise OSError("vkEnumeratePhysicalDevices")
            for handle in devs:

                d = ctypes.c_void_p(handle)

                props = ctypes.create_string_buffer(_VK_PROPS_BYTES)
                vk.vkGetPhysicalDeviceProperties(d, props)
                # VkPhysicalDeviceProperties: apiVersion, driverVersion,
                # vendorID, deviceID, deviceType (5×int32), deviceName[256].
                # Enum: OTHER=0, INTEGRATED_GPU=1, DISCRETE_GPU=2,

                kind = _VK_KIND.get(int.from_bytes(props[16:20], "little"),
                                    "other")
                name = props[20:276].split(b"\x00")[0].decode(
                    "utf-8", "replace").strip()
                gb = 0.0
                if kind == "discrete":
                    mem = ctypes.create_string_buffer(_VK_MEM_BYTES)
                    vk.vkGetPhysicalDeviceMemoryProperties(d, mem)
                    # VkPhysicalDeviceMemoryProperties: memoryTypeCount @0,

                    hc = min(int.from_bytes(mem[260:264], "little"), 16)
                    tot = 0
                    for i in range(hc):
                        off = 264 + 16 * i
                        if int.from_bytes(mem[off + 8:off + 12], "little") & 1:
                            tot += int.from_bytes(mem[off:off + 8], "little")
                    if 2**30 <= tot < 96 * 2**30:

                        gb = float(round(tot / 2**30))
                out.append({"name": name, "type": kind, "vram_gb": gb})
        finally:
            vk.vkDestroyInstance(inst, None)
    except Exception:
        out = []
    _VK_DEVS = out
    return out

def vulkan_devices(force: bool = False) -> list:
    ""
    return _vk_scan(force)

def vulkan_vram_gb(force: bool = False) -> float:
    ""
    global _VK_VRAM
    if _VK_VRAM is None or force:
        _VK_VRAM = max((d["vram_gb"] for d in _vk_scan(True)), default=0.0)
    return _VK_VRAM

_LLAMA_DEVS: dict | None = None
_LLAMA_DEV_RE = re.compile(
    r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)")

def llama_devices(exe) -> list:
    ""
    global _LLAMA_DEVS
    key = str(exe or "")
    if _LLAMA_DEVS is not None and _LLAMA_DEVS.get("exe") == key:
        return _LLAMA_DEVS["devs"]
    devs: list = []
    try:
        flags = 0x08000000 if os.name == "nt" else 0
        out = subprocess.run([key, "--list-devices"], capture_output=True,
                             text=True, timeout=12, creationflags=flags)
        for line in (out.stdout or "").splitlines():
            m = _LLAMA_DEV_RE.match(line)
            if not m or not m.group(1).lower().startswith(("vulkan", "cuda")):
                continue
            tot = int(m.group(3)) / 1024.0
            free = int(m.group(4)) / 1024.0
            if not (0 < tot < 256) or free > tot:
                continue
            devs.append({"idx": m.group(1), "name": m.group(2).strip(),
                         "total_gb": round(tot, 1), "free_gb": round(free, 1)})
    except Exception:
        devs = []
    _LLAMA_DEVS = {"exe": key, "devs": devs}
    return devs

def llama_device_arg(exe, want_name: str = "") -> tuple:
    ""
    devs = llama_devices(exe)
    if len(devs) <= 1:
        d = devs[0] if devs else None
        return "", (d["free_gb"] if d else 0.0), (d["name"] if d else "")
    wn = str(want_name or "").strip().upper()
    if wn:
        for d in devs:
            nm = str(d.get("name") or "").upper()
            if wn in nm or nm in wn:
                return d["idx"], d["free_gb"], d["name"]
    vk = _vk_types()
    pick = None
    for d in devs:
        if vk.get(d["name"].upper()) == "discrete":
            pick = d
            break
    if pick is None:
        for d in devs:
            if not _is_igpu(d["name"]):
                pick = d
                break
    if pick is None:
        return "", 0.0, ""
    return pick["idx"], pick["free_gb"], pick["name"]
