# -*- coding: utf-8 -*-
""
from __future__ import annotations

import json
import os
from contextvars import ContextVar
import re
import subprocess
import threading
import time
from pathlib import Path

import requests

from app.currency import CURRENCIES
from app.langlock import retired_language
from app import tiny_languages

RESERVE_GB = 3.0
TIGHT_TOK_S = 80.0
RESERVE_TIGHT = 0.15
RESERVE_VULKAN_GB = 2.2

_LATIN_RX = "[A-Za-z\u00C0-\u024F\u0259\u1E00-\u1EFF]"

_NO_CJK_CYR = ("[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF"
               "\u0400-\u04FF\uAC00-\uD7AF]")

_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")

def _gguf_shape(path) -> dict:
    ""
    import struct
    tmap = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
            7: "B", 8: "str", 9: "arr", 10: "Q", 11: "q", 12: "d"}
    out: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return out
        ver = struct.unpack("<I", f.read(4))[0]
        cnt = "<I" if ver < 3 else "<Q"
        w = 4 if ver < 3 else 8
        f.read(w)                      # n_tensors
        n_kv = struct.unpack(cnt, f.read(w))[0]
        need = {"general.architecture", "block_count",
                "attention.head_count_kv", "attention.head_count",
                "attention.head_dim", "embedding_length"}

        def val(code):
            t = tmap[code]
            if t == "str":
                n = struct.unpack(cnt, f.read(w))[0]
                if n > 1 << 22:
                    f.seek(n, 1)
                    return None
                return f.read(n).decode("utf-8", "replace")
            if t == "arr":
                et = struct.unpack("<I", f.read(4))[0]
                c = struct.unpack(cnt, f.read(w))[0]
                vals = []
                for i in range(c):
                    v = val(et)
                    if i < 4:
                        vals.append(v)
                return vals
            if code == 7:
                return f.read(1)[0]
            fmt = "<" + t
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(min(n_kv, 400)):
            k = val(8)
            code = struct.unpack("<I", f.read(4))[0]
            arch = out.get("general.architecture") or ""
            tail = k[len(arch) + 1:] if arch and k.startswith(arch + ".") else k
            if not k:
                val(code)
                continue
            if tail == "attention.recurrent_layers" and code == 9:
                et = struct.unpack("<I", f.read(4))[0]
                c = struct.unpack(cnt, f.read(w))[0]
                trues = 0
                for _i in range(min(c, 4096)):
                    if val(et):
                        trues += 1
                out["recurrent_layers"] = {"n": c, "trues": trues}
                continue
            v = val(code)
            if tail in need:
                out[tail] = v
    return out

def _parse_reserve(value):
    ""
    if value is None:
        return "auto", 0.0
    if isinstance(value, str):
        sv = value.strip().lower()
        if sv in ("", "auto"):
            return "auto", 0.0
        try:
            value = float(sv)
        except ValueError:
            return "auto", 0.0
    try:
        gb = float(value)
    except (TypeError, ValueError):
        return "auto", 0.0
    if gb > 0:
        return "fixed", gb
    return "auto", 0.0

class DeadlineExceeded(RuntimeError):
    ""

class GenerationBudgetExceeded(RuntimeError):
    ""

class ConfabFailed(RuntimeError):
    ""

    def __init__(self, reason: str, out: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.out = out or ""

class WrongLangFailed(RuntimeError):
    ""

    def __init__(self, reason: str, out: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.out = out or ""

class BackgroundYield(DeadlineExceeded):
    """A foreground turn needs the local generation slot."""

_background_check = ContextVar("mt_background_check", default=None)

class MT:
    def __init__(self, server_exe: Path, model_dir: Path, fallback_dir: Path | None,
                 port: int = 8181, external_url: str = "", n_gpu_layers="auto",
                 threads="auto", ctx: int = 6144, ngl_mode: str = "auto",
                 server_vulkan: Path | None = None, device: str = "auto",
                 vram_gb: float = 0.0, vk_compat: str = "auto",
                 reserve_gb=0.0, parallel="auto",
                 pending_gb: float = 0.0, margin_gb: float = 0.15,
                 ctx_explicit: bool | None = None):
        self.external_url = external_url.rstrip("/") or None
        self.server_exe = Path(server_exe)
        self.server_vulkan = Path(server_vulkan) if server_vulkan else None
        self.device = device                        # auto|cuda|vulkan|cpu
        self.vram_gb = vram_gb

        self.reserve_gb = _parse_reserve(reserve_gb)[1]

        if reserve_gb is None:
            self.reserve_origin = "default"
        elif self.reserve_gb > 0:
            self.reserve_origin = "config"
        elif isinstance(reserve_gb, str) and reserve_gb.strip().lower() == "auto":
            self.reserve_origin = "config-auto"
        elif isinstance(reserve_gb, str) and reserve_gb.strip():
            self.reserve_origin = "config-invalid"
        else:
            self.reserve_origin = "legacy-zero"

        self.pending_gb = float(pending_gb or 0.0)

        try:
            _mg = float(margin_gb)
        except (TypeError, ValueError):
            _mg = 0.15
        self.margin_gb = _mg if _mg >= 0 else 0.15

        self.ctx_explicit = bool(ctx_explicit) if ctx_explicit is not None \
            else False

        self.last_plan = None
        self.offload_eff = None
        self._unmapped = False
        self._retry_default = False

        self.timings = None

        self.parallel = parallel
        self.slots = 1
        self.vk_compat = str(vk_compat or "auto")   # auto|fast|safe
        self.backend = ""
        self.model = self._find_model(Path(model_dir)) or (
            self._find_model(Path(fallback_dir)) if fallback_dir else None)
        self.port = port
        self.n_gpu_layers = n_gpu_layers
        self.ngl_mode = ngl_mode
        self.threads = threads
        self.http_threads = 0  # leave the vendor default outside normal CPU mode
        self.ctx = ctx
        self.proc: subprocess.Popen | None = None
        self._shape_cache: dict | None = None
        self._vk_step = 0
        self.tok_s = 0.0
        self._errlog = None
        self.state = "off"           # off|loading|ok|error|cancelled|stopped
        self.note = ""
        self.base = None
        self._ready = threading.Event()

        self._gen = 0
        self._stop_ev = threading.Event()
        self._tried: list = []

    @staticmethod
    def _find_model(d: Path):
        from .model_trust import models
        return models().translation(d)

    # ------------------------------------------------------------------
    def _pick_backend(self):
        ""
        from . import gpu
        from .asr import free_vram_gb
        cuda = self.server_exe.exists()
        vulk = bool(self.server_vulkan and self.server_vulkan.exists())
        cuda_ok = cuda and free_vram_gb(force=True) > 0
        if self.ngl_mode == "cpu":

            self.backend = "cpu"
            return self.server_exe if cuda else self.server_vulkan

        force = "auto" if self.ngl_mode == "gpu" else self.device
        be, hint = gpu.mt_backend(cuda_ok, vulk, force=force)
        self.backend = be
        if hint:
            self.note = hint
        exe = {"cuda": self.server_exe if cuda else None,
               "vulkan": self.server_vulkan if vulk else None,
               "cpu": (self.server_vulkan if vulk else
                       self.server_exe if cuda else None)}[be]
        if exe is None:
            self.state, self.note = "off", ("llama-server.exe не найден — "
                "запусти «Local STAFF.exe»: нулевое окно докачает движок")
        return exe

    def start(self):

        self._stop_ev.clear()
        self._ready.clear()
        self._unmapped = self._retry_default = False
        self._gen += 1
        self._tried = []

        self.timings = None

        self.state = "loading"
        if self.external_url:
            self.base = self.external_url
            self.backend = "external"
            threading.Thread(target=self._watch, daemon=True).start()
            return
        if not self.server_exe.exists() and not (
                self.server_vulkan and self.server_vulkan.exists()):
            self.state, self.note = "off", ("llama-server.exe не найден — "
                "запусти «Local STAFF.exe»: нулевое окно докачает движок")
            return
        exe = self._pick_backend()
        if exe is None:
            return
        if not self.model:
            self.state, self.note = "off", "модель переводчика не найдена"
            return
        self._thr = (max(4, (os.cpu_count() or 8) // 2)
                     if self.threads == "auto" else int(self.threads))

        threading.Thread(target=self._launch_chain, args=(exe,),
                         daemon=True).start()

    # ------------------------------------------------------------------

    def _alt_backend(self, tried=None) -> str:
        ""
        if tried is None:
            tried = getattr(self, "_tried", [])
        tried = list(tried)
        order = ["cuda", "vulkan", "cpu"]
        if getattr(self, "ngl_mode", "auto") == "cpu":
            order = ["cpu"]
        for be in order:
            if be == self.backend or be in tried:
                continue
            if be == "cuda":
                if self.server_exe.exists():
                    return be
                continue
            if be == "vulkan":
                if self.server_vulkan and self.server_vulkan.exists():
                    return be
                continue
            if be == "cpu":
                return be
        return ""

    def _exe_for(self, be: str):
        if be == "cuda":
            return self.server_exe
        if be == "cpu" and not (self.server_vulkan and
                                self.server_vulkan.exists()):
            return self.server_exe
        return self.server_vulkan

    _BE_NICE = {"cuda": "CUDA", "vulkan": "Vulkan", "cpu": "процессор"}

    _VK_STEPS = ({},
                 {"GGML_VK_DISABLE_F16": "1"},
                 {"GGML_VK_DISABLE_F16": "1",
                  "GGML_VK_DISABLE_COOPMAT": "1",
                  "GGML_VK_DISABLE_COOPMAT2": "1"},
                 {"GGML_VK_DISABLE_F16": "1",
                  "GGML_VK_DISABLE_COOPMAT": "1",
                  "GGML_VK_DISABLE_COOPMAT2": "1",
                  "GGML_VK_DISABLE_GRAPH_OPTIMIZE": "1"})

    def _vk_start(self) -> int:
        ""
        from . import gpu
        if self.vk_compat == "fast":
            return 0
        if self.vk_compat == "safe" or gpu.vk_safe_env():
            return 2
        return 0

    _GARBAGE_MARKS = ("????", "？？？", "\ufffd\ufffd", "熔", "解码有误")

    def _smoke(self) -> bool:
        ""
        try:
            r = requests.post(f"{self.base}/v1/chat/completions",
                              json={"messages": [{"role": "user",
                                                  "content": "1"}],
                                    "max_tokens": 8, "cache_prompt": False},
                              timeout=120)
            if r.status_code != 200:
                return False
            txt = ((r.json().get("choices") or [{}])[0]
                   .get("message", {}).get("content", "") or "").strip()
        except Exception:
            return False
        if any(m in txt for m in self._GARBAGE_MARKS):
            return False
        return True

    def _kill_proc(self):
        proc = self.proc
        if proc:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None
        if self._errlog not in (None, subprocess.DEVNULL):
            try:
                self._errlog.close()
            except Exception:
                pass
        self._errlog = None

    def _cancelled(self, gen) -> bool:
        ""
        ev = getattr(self, "_stop_ev", None)
        if ev is not None and ev.is_set():
            return True
        return getattr(self, "_gen", 0) != gen

    def _launch_chain(self, exe):

        gen = getattr(self, "_gen", 0)
        prev_be, tried = "", []
        self._tried = tried
        recovery = 2
        if self.backend == "vulkan":
            self._vk_step = self._vk_start()
        while True:
            if self._cancelled(gen):
                self.state = "cancelled"
                self._note("запуск переводчика отменён (stop при старте)")
                return
            tried.append(self.backend)
            if self._spawn(exe) is False:
                return
            unmapped = getattr(self, "_unmapped", False)
            ok = self._wait_ready()
            if self._cancelled(gen):
                self.state = "cancelled"
                return
            if ok and self.backend == "vulkan":
                ok = self._smoke()
            if self._cancelled(gen):
                self.state = "cancelled"
                return
            if ok:
                self._parse_offload()
                generated = self._probe_throughput()
                if self._cancelled(gen):
                    return
                if unmapped:
                    # /health can succeed before the first generation allocation.
                    # Reuse the normal probe before exposing this server.
                    proc = self.proc
                    ok = generated and proc is not None and proc.poll() is None
                    if ok:
                        self.state = "ok"
                        self._ready.set()
            if ok:
                if prev_be:
                    self.note = (f"не удалось включить {self._BE_NICE[prev_be]}"
                                 f" — переводчик на {self._BE_NICE[self.backend]}")
                elif self.backend == "vulkan" and self._vk_step:
                    self.note = "Vulkan в режиме совместимости"
                return
            self._kill_proc()
            if unmapped and not self._retry_default:
                # One retry on the same backend before reducing context,
                # changing Vulkan compatibility flags or moving layers to CPU.
                self._retry_default = True
                self._unmapped = False
                self.offload_eff = None
                self.note = ""
                continue
            if self.backend == "vulkan" and \
                    self._vk_step + 1 < len(self._VK_STEPS):

                self._vk_step += 1
                self.note = "Vulkan в режиме совместимости"
                continue

            if (recovery > 0 and self.backend in ("cuda", "vulkan")
                    and getattr(self, "ngl_mode", "auto") != "cpu"
                    and getattr(self, "n_gpu_layers", "auto") == "auto"
                    and not getattr(self, "ctx_explicit", False)):
                c2 = self._recovery_ctx(self._free_vram())
                if c2:
                    self.ctx = c2
                    recovery -= 1
                    self._note(f"движок не запустился — пробую меньший "
                               f"контекст {c2} (память перепроверена)")
                    continue
            alt = self._alt_backend()
            note_old = self.note
            if not alt or alt in tried:
                self.state = "error"
                self.note = note_old or "llama-server завершился"
                return
            prev_be, exe = self.backend, self._exe_for(alt)
            self.backend, self.note = alt, ""

    def _card_threads(self, ngl: int) -> int:
        ""
        if not 0 < ngl < self._model_layers():
            return max(2, (os.cpu_count() or 8) // 4)
        return min(12, max(4, (os.cpu_count() or 8) // 2))

    def _spawn(self, exe) -> bool:

        from . import gpu, placement, model_trust
        dev_arg, dev_free, dev_name = "", 0.0, ""
        if self.backend == "vulkan":

            try:
                from . import hw as _hw
                want = _hw.gpu_name(_hw.pin_index())
            except Exception:               # noqa: BLE001
                want = ""
            dev_arg, dev_free, dev_name = gpu.llama_device_arg(
                exe, want_name=want)
        free_gb = self._free_vram(dev_free)
        self._free_gb = free_gb
        options = self._server_options(exe)
        np_ok = "--parallel" in options

        p = placement.plan_mt(
            backend=self.backend if self.backend in ("cuda", "vulkan")
            else "cpu",
            free_gb=free_gb,
            free_source=("nvidia-smi" if self.backend == "cuda"
                         else ("engine" if self.backend == "vulkan"
                               else "none")),
            model_bytes=(self.model.stat().st_size if self.model else 0),
            shape=self._shape(), layers=self._model_layers(),
            ctx=self.ctx, parallel=self.parallel,
            reserve_mode=("fixed" if self.reserve_gb > 0 else "auto"),
            reserve_gb=self.reserve_gb,
            pending_gb=getattr(self, "pending_gb", 0.0),
            np_supported=np_ok,
            margin_gb=self.margin_gb,
            explicit_ctx=bool(getattr(self, "ctx_explicit", False)),
            explicit_layers=(None if self.n_gpu_layers == "auto"
                             else int(self.n_gpu_layers)))
        if self.ngl_mode == "cpu":

            p = dict(p)
            p.update(layers=0, full_gpu=False, reason="manual-cpu")
        elif (p["layers"] == 0 and self.ngl_mode == "gpu"
                and free_gb <= (self.reserve_gb or RESERVE_GB)
                + self._kv_cache_gb()):

            p = dict(p)
            p.update(layers=1, reason="manual-gpu-floor")
        self.last_plan = p
        self.slots = p["slots_selected"]
        ngl = p["layers"]

        if not getattr(self, "ctx_explicit", False) and \
                p["ctx_selected"] != self.ctx:
            self.note = ((self.note + "; ") if self.note else "") + (
                f"контекст уменьшен до {p['ctx_selected']}: полный "
                f"план на карте при запрошенном контексте не влезает")
            self.ctx = p["ctx_selected"]
        if self.backend == "cpu" and self.threads == "auto":

            self._thr = min(self._thr,
                            min(12, max(4, (os.cpu_count() or 8) - 4)))
        elif self.backend in ("cuda", "vulkan") and self.threads == "auto":

            self._thr = min(self._thr, self._card_threads(ngl))  # (.160)

        # The GPU owns the weights. Windows can otherwise keep almost all of
        # the mapped GGUF file in the server's working set after the upload.
        self._unmapped = (
            self.backend in ("cuda", "vulkan") and ngl == -1 and p["full_gpu"]
            and p["headroom_gb"] >= 0 and not self._retry_default
            and "--load-mode" in options and "LLAMA_ARG_LOAD_MODE" not in os.environ
            and (self.backend == "cuda" or bool(dev_name and not gpu._integrated(dev_name))))

        self._note(f"mt spawn: {Path(self.model).name} на {self.backend}, "
                   f"слоёв в видеокарту {ngl} из {self._model_layers()}, "
                   f"ядер {self._thr}"

                   + f", свободно {self._free_gb:.1f} ГБ"

                   + f", KV {self._kv_cache_gb():.2f} ГБ на весь "
                     f"контекст, слотов {self.slots}"
                   + f", резерв {self._reserve_phrase()}"
                   + (", --load-mode none" if self._unmapped else
                      ", штатная загрузка после отказа --load-mode none" if self._retry_default else "")

                   + (f", карта «{dev_name}»" if dev_arg else ""))

        try:
            model_trust.models().verify_translation(self.model)
        except model_trust.ModelError:
            self.state, self.note = "error", "Model verification failed"
            return False
        cmd = [str(exe), "-m", str(self.model),
               "--host", "127.0.0.1", "--port", str(self.port),
               "-ngl", str(ngl), "-c", str(self.ctx), "-t", str(self._thr),
               "--no-webui", "-lv", "4"]

        if self.slots and np_ok:
            cmd += ["-np", str(self.slots)]
        if self._unmapped:
            cmd += ["--load-mode", "none"]
        if (self.backend == "cpu" and getattr(self, "http_threads", 0)
                and "--threads-http" in options and "LLAMA_ARG_THREADS_HTTP" not in os.environ):
            cmd += ["--threads-http", str(self.http_threads)]

        if dev_arg:
            cmd += ["--device", dev_arg]
        env = os.environ.copy()
        if self.backend == "vulkan":
            from . import gpu

            env.update(gpu.vk_safe_env())
            env.update(self._VK_STEPS[min(self._vk_step,
                                          len(self._VK_STEPS) - 1)])
        if self.backend == "cuda":
            from . import gpu
            cap = gpu.nvidia_cap()
            if 0 < cap < 7.0:

                env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"

        if getattr(self, "_stop_ev", None) is not None and \
                self._stop_ev.is_set():
            self.state = "cancelled"
            return False
        flags = 0x08000000 if os.name == "nt" else 0

        try:
            ldir = Path(__file__).resolve().parent.parent / "logs"
            ldir.mkdir(exist_ok=True)
            self._errlog = open(ldir / f"llama-{self.backend}.log", "wb")
        except OSError:
            self._errlog = subprocess.DEVNULL
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(self.model.parent),
                                         stdout=subprocess.DEVNULL,
                                         stderr=self._errlog,
                                         creationflags=flags, env=env)
        except OSError as e:

            if getattr(e, "winerror", None) == 4551:
                self.state, self.note = "error", (
                    "Windows (Smart App Control) заблокировал движок перевода. "
                    "Выключите: Параметры → Конфиденциальность и защита → "
                    "Безопасность Windows → Управление приложениями и "
                    "браузером → Smart App Control → Отключить.")
            else:
                self.state, self.note = "error", f"не удалось запустить движок: {e}"
            return False
        self.base = f"http://127.0.0.1:{self.port}"
        self.state = "loading"
        return True

    def _log_tail(self, cap: int = 512 * 1024) -> str:
        ""
        er = getattr(self, "_errlog", None)
        name = None
        if er is None or er is subprocess.DEVNULL:
            return ""
        try:
            name = er.name
        except Exception:
            return ""
        try:
            with open(name, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - cap))
                return f.read().decode("utf-8", "replace")
        except Exception:
            return ""

    def _parse_timings(self) -> None:
        ""
        from . import placement
        text = self._log_tail()
        if not text:
            return
        t = placement.parse_timings(text)
        if t:
            self.timings = t

    def _parse_offload(self) -> None:
        ""
        from . import placement
        self.offload_eff = None
        text = self._log_tail()
        if not text:
            return
        off = placement.parse_offload(text)
        if not off:
            return
        self.offload_eff = off
        lg, lt = off.get("layers_gpu"), off.get("layers_total")
        if lg and lt:
            self._note(f"движок: фактически на GPU {lg}/{lt} слоёв"
                       + (f", KV {off.get('kv_mib', 0.0):.0f} МиБ"
                          if off.get("kv_mib") else ""))
            if lg * 10 < lt * 9:
                self.note = (f"размещение частичное: на карте "
                             f"{lg} из {lt} слоёв — переводчик будет медленным")

    def _recovery_ctx(self, free_gb):
        ""
        from . import placement
        if free_gb is None:
            return None
        for c in sorted(placement.CTX_LADDER, reverse=True):
            if c >= self.ctx:
                continue
            p = placement.plan_mt(
                backend=self.backend, free_gb=free_gb,
                free_source="remeasured",
                model_bytes=(self.model.stat().st_size if self.model else 0),
                shape=self._shape(), layers=self._model_layers(),
                ctx=c, explicit_ctx=True,
                reserve_mode=("fixed" if self.reserve_gb > 0 else "auto"),
                reserve_gb=self.reserve_gb,
                pending_gb=getattr(self, "pending_gb", 0.0),
                margin_gb=getattr(self, "margin_gb", 0.15))
            if p["full_gpu"]:
                return c
        return None

    def _reserve_phrase(self) -> str:
        ""
        o = getattr(self, "reserve_origin", "default")
        if o == "config" and self.reserve_gb > 0:
            return f"{self.reserve_gb:.1f} ГБ (жёсткая граница из конфига)"
        if o == "legacy-zero":
            return "авто (устаревший ноль в конфиге)"
        if o == "config-invalid":
            return "авто (значение в конфиге не распознано)"
        if o == "config-auto":
            return "авто (конфиг)"
        return "авто (по умолчанию)"

    def _free_vram(self, dev_free: float = 0.0) -> float:
        ""
        if self.backend == "vulkan":
            if self.vram_gb:
                return self.vram_gb
            if dev_free > 0:
                return dev_free
            from . import gpu
            from . import hw
            return hw.vram_gb() or gpu.amd_vram_gb() or 3.5
        from .asr import free_vram_gb
        return free_vram_gb(force=True)

    _HELP_CACHE: dict = {}

    @classmethod
    def _server_options(cls, exe) -> frozenset:
        """Probe optional flags once per installed llama-server binary."""
        key = os.path.normcase(os.path.abspath(exe))
        try:
            st = os.stat(exe)
            version = (st.st_size, st.st_mtime_ns)
        except OSError:
            version = None
        cached = cls._HELP_CACHE.get(key)
        if cached and cached[0] == version:
            return cached[1]
        try:
            r = subprocess.run([str(exe), "--help"], capture_output=True,
                               timeout=15,
                               creationflags=0x08000000 if os.name == "nt"
                               else 0)
            if r.returncode:
                return frozenset()
            txt = (r.stdout + r.stderr).decode("utf-8", "replace")
        except (OSError, subprocess.SubprocessError):
            return frozenset()
        flags = set()
        if "--threads-http" in txt:
            flags.add("--threads-http")
        if "--parallel" in txt:
            flags.add("--parallel")
        # Only accept 'none' in the load-mode section of the help output.
        modes = txt.partition("--load-mode")[2]
        if modes and re.search(r"(?m)^[ \t]*-\s+none\s*:", re.split(r"\n\s*-[a-z-]", modes, 1)[0]):
            flags.add("--load-mode")
        options = frozenset(flags)
        cls._HELP_CACHE[key] = version, options
        return options

    def _slots(self, free_gb: float) -> int:
        ""
        want = self.parallel
        if isinstance(want, str) and want.strip().isdigit():
            want = int(want.strip())
        if isinstance(want, int) and want > 0:
            return min(want, 8)
        if self.backend == "cpu":
            return 1
        return 2

    def _shape(self) -> dict:
        ""
        if getattr(self, "_shape_cache", None) is None:
            try:
                self._shape_cache = _gguf_shape(self.model) if self.model else {}
            except Exception:
                self._shape_cache = {}
        return self._shape_cache

    def _model_layers(self) -> int:
        ""
        try:
            n = int(self._shape().get("block_count") or 0)
        except (TypeError, ValueError):
            n = 0
        return n if 1 <= n <= 999 else 40

    def _kv_cache_gb(self) -> float:
        ""
        if not self.model:
            return 0.0
        from . import placement
        sh = self._shape()
        layers = self._model_layers()
        ctx = int(self.ctx or 0)

        par = self.parallel
        if isinstance(par, str) and par.strip().isdigit():
            slots = max(1, int(par.strip()))
        elif isinstance(par, int) and par > 0:
            slots = min(par, placement.MAX_SLOTS)
        else:
            slots = 1
        kv = placement.kv_gb(sh, ctx, layers)
        rs = placement.rs_gb(sh, layers, slots)
        return max(0.0, float(kv or 0.0)) + float(rs or 0.0)

    def _layers_to_gpu(self, free_gb: float | None = None,
                       slots: int | None = None) -> int:
        if free_gb is None:
            free_gb = self._free_vram()
        if self.backend == "vulkan":

            return self._layers_to_gpu_impl(free_gb,
                                            reserve=RESERVE_VULKAN_GB,
                                            adapt=False, slots=slots)
        return self._layers_to_gpu_impl(free_gb, slots=slots)

    def _layers_to_gpu_impl(self, free_gb: float,
                            reserve: float | None = None,
                            adapt: bool | None = None,
                            slots: int | None = None) -> int:

        if self.ngl_mode == "cpu":
            return 0
        if self.n_gpu_layers != "auto":
            return int(self.n_gpu_layers)
        from . import placement

        reserve_floor = reserve if reserve is not None \
            else (self.reserve_gb or RESERVE_GB)
        if free_gb <= reserve_floor + self._kv_cache_gb() \
                and self.ngl_mode == "gpu":
            return 1

        reserve_plan = reserve if reserve is not None else self.reserve_gb

        be = getattr(self, "backend", "") or "cuda"
        p = placement.plan_mt(
            backend=be,
            free_gb=free_gb,
            free_source=("nvidia-smi" if be == "cuda"
                         else ("engine" if be == "vulkan"
                               else "none")),
            model_bytes=(self.model.stat().st_size if self.model
                         else int(4.0 * 2**30)),
            shape=self._shape(), layers=self._model_layers(),
            ctx=getattr(self, "ctx", 6144),
            parallel=getattr(self, "parallel", "auto"),
            reserve_mode=("fixed" if reserve_plan > 0 else "auto"),
            reserve_gb=reserve_plan,
            pending_gb=getattr(self, "pending_gb", 0.0),
            margin_gb=getattr(self, "margin_gb", 0.15))
        return p["layers"]

    def _probe_throughput(self) -> bool:
        ""
        try:
            t0 = time.monotonic()
            r = requests.post(f"{self.base}/v1/chat/completions",
                              json={"messages": [{"role": "user",
                                                  "content": "Переведи: привет"}],
                                    "max_tokens": 24, "cache_prompt": False},
                              timeout=120)
            dt = time.monotonic() - t0
            if r.status_code != 200:
                return False
            data = r.json()
            n = int((data.get("usage") or {}).get("completion_tokens") or 0)
        except Exception:
            return False
        if n <= 0 or dt <= 0:
            return bool(data.get("choices"))
        self.tok_s = n / dt
        self._parse_timings()
        self._note(f"mt темп: {self.tok_s:.0f} ток/с на {self.backend}")
        if self.backend == "cuda" and self.tok_s < TIGHT_TOK_S:

            off = self.offload_eff or {}
            lg, lt = off.get("layers_gpu"), off.get("layers_total")
            if lg and lt and lg >= lt:

                self.note = (f"перевод медленный: ~{self.tok_s:.0f} ток/с"
                             f" ({lg} из {lt} слоёв на карте) — скорость"
                             " модели на этой видеокарте")
            else:
                self.note = (f"перевод медленный: ~{self.tok_s:.0f} ток/с"
                             + (f" ({lg} из {lt} слоёв на карте)"
                                if lg and lt else
                                " (offload неизвестен — см. лог)")
                             + ". Закройте тяжёлые программы или проверьте "
                               "видеопамять")
        return True

    def _watch(self):
        ""
        if not self._wait_ready():

            if getattr(self, "state", "") != "cancelled":
                self.state, self.note = "error", (self.note or
                                                  "движок перевода не отвечает")
            return
        self._probe_throughput()   # (.156)

    def _wait_ready(self, timeout=600) -> bool:
        assert self.base

        gen = getattr(self, "_gen", 0)
        t0 = time.time()
        while time.time() - t0 < timeout:
            ev = getattr(self, "_stop_ev", None)
            if self._cancelled(gen):

                self.state = "cancelled"
                self._note("запуск переводчика отменён (stop при ожидании)")
                return False
            try:
                r = requests.get(f"{self.base}/health", timeout=3)
                if r.ok:

                    p = self.proc
                    if p is None or p.poll() is None:

                        if self._cancelled(gen):
                            self.state = "cancelled"
                            return False
                        if not getattr(self, "_unmapped", False):
                            self.state = "ok"
                            self._ready.set()
                        return True
                    self.note = "health чужого экземпляра на порту"
            except Exception:
                pass
            if self.proc and self.proc.poll() is not None:
                self.note = "llama-server завершился"
                return False

            if ev is not None:
                ev.wait(1.0)
            else:
                time.sleep(1)
        self.note = "таймаут запуска сервера"
        return False

    # ------------------------------------------------------------------

    _SCRIPT = {"ru": "[\u0400-\u04FF]",
               "ja": "[\u3040-\u30FF]", "zh": "[\u4E00-\u9FFF]",
               "ko": "[\uAC00-\uD7AF]", "th": "[\u0E00-\u0E7F]",
               "lo": "[\u0E80-\u0EFF]", "km": "[\u1780-\u17FF]",
               "my": "[\u1000-\u109F]", "ar": "[\u0600-\u06FF]",
               "hi": "[\u0900-\u097F]", "ne": "[\u0900-\u097F]",
               "vi": "[\u1EA0-\u1EFF]",

               **{c: _LATIN_RX for c in
                  ("en", "de", "fr", "es", "pt", "it", "nl", "pl", "cs",
                   "sv", "tr", "id", "ms")}}

    _FORBID = {"ru": "[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]",
               "ja": "[\u0400-\u04FF]",

               **{c: _NO_CJK_CYR for c in
                  ("en", "de", "fr", "es", "pt", "it", "nl", "pl", "cs",
                   "sv", "tr", "id", "ms", "vi")}}

    _HY_T = {"ru": "Russian", "ja": "Japanese",
             "en": "English", "zh": "Chinese", "ko": "Korean",
             "de": "German", "fr": "French", "es": "Spanish",
             "th": "Thai", "vi": "Vietnamese",
             "ar": "Arabic", "cs": "Czech", "hi": "Hindi", "it": "Italian",
             "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
             "tr": "Turkish"}

    @staticmethod
    def _core(s: str) -> str:
        return re.sub(r"\W+", "", s or "", flags=re.UNICODE).lower()

    note_hook = None

    @classmethod
    def _note(cls, msg: str) -> None:
        ""
        print(msg, flush=True)
        hook = cls.note_hook
        if hook is not None:
            try:
                hook(msg)
            except Exception:
                pass

    def _family(self) -> str:
        ""
        n = self.model.name.lower() if self.model else ""
        if "hy-mt" in n or "hy_mt" in n:
            return "hy"
        if "index-translate" in n or "index_translate" in n:
            return "index"
        return "qwen"

    def _hy_prompt(self, text, src, dst) -> str:
        ""
        t_src = self._HY_T.get(src, src)
        t_dst = self._HY_T.get(dst, dst)
        return (f"Please translate the following text from {t_src} to "
                f"{t_dst}:\n\n{text}")

    @classmethod
    def _has_script(cls, out, dst) -> bool:
        pat = tiny_languages.TARGET_SCRIPT.get(dst) or cls._SCRIPT.get(dst)
        return not pat or bool(re.search(pat, out or ""))

    def _looks_translated(self, text, out, dst) -> bool:
        import difflib
        if not out:
            return False
        a, b = self._core(text), self._core(out)
        if not a or not b:
            return True
        if difflib.SequenceMatcher(None, a, b).ratio() > 0.90:
            return False
        if not self._has_script(out, dst) or tiny_languages.mixed_script(text, out, dst):
            return False
        forb = self._FORBID.get(dst)
        return not (forb and re.search(forb, out))

    def _wrong_lang(self, text: str, out: str, dst: str) -> bool:
        ""
        if not out:
            return False
        if tiny_languages.mixed_script(text, out, dst):
            return True
        if self._has_script(out, dst):
            return False
        forb = self._FORBID.get(dst)
        return bool(forb and re.search(forb, out))

    _CJK_DST = {"ja", "zh"}

    _DIG_RX = re.compile(r"\d+(?:[\s.,]\d+)*")

    @classmethod
    def _digits(cls, s: str) -> set:
        return {re.sub(r"[\s.,]", "", d)
                for d in cls._DIG_RX.findall(s or "")}

    _FW2DIG = {ord(c): str(i) for i, c in enumerate("０１２３４５６７８９")}

    _JA_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
               "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    _JA_SCA = {"十": 10, "百": 100, "千": 1000}

    _JA_RUN_RX = re.compile(r"[零〇一二两三四五六七八九十百千万億0-9]+")

    _RU_UNIT_WORDS = {
        "ноль": 0, "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2,
        "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
        "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
        "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
        "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
        "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20,
        "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60,
        "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
        "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
        "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
        "восемьсот": 800, "девятьсот": 900,

        "пяти": 5, "двух": 2, "трёх": 3, "трех": 3, "четырёх": 4,
        "четырех": 4, "шести": 6, "семи": 7, "восьми": 8, "девяти": 9,
        "десяти": 10, "одиннадцати": 11, "двенадцати": 12,
        "тринадцати": 13, "четырнадцати": 14, "пятнадцати": 15,
        "шестнадцати": 16, "семнадцати": 17, "восемнадцати": 18,
        "девятнадцати": 19, "двадцати": 20, "тридцати": 30,
        "ста": 100, "двухсот": 200, "трёхсот": 300,
        "трехсот": 300, "четырёхсот": 400, "пятисот": 500,
        "шестисот": 600, "семисот": 700, "восьмисот": 800,
        "девятисот": 900,

        "сорока": 40, "пятидесяти": 50, "шестидесяти": 60,
        "семидесяти": 70, "восьмидесяти": 80, "девяноста": 90,

        # digit spellings valid»)
        "шестьдесяти": 60,
    }
    _RU_SCALE = {"тысяча": 1000, "тысячи": 1000, "тысяч": 1000,
                 "миллион": 1000000, "миллиона": 1000000,
                 "миллионов": 1000000, "миллиард": 1000000000,
                 "миллиарда": 1000000000, "миллиардов": 1000000000}
    _RU_HUND = {"сто", "двести", "триста", "четыреста", "пятьсот",
                "шестьсот", "семьсот", "восемьсот", "девятьсот"}
    _RU_ALT = "|".join(sorted(set(_RU_UNIT_WORDS) | set(_RU_SCALE),
                              key=len, reverse=True))

    _RU_RUN_RX = re.compile(
        r"\b(?:(?:минус)\s+)?(?:" + _RU_ALT + r")(?:\s+(?:" + _RU_ALT +
        r"))*\b")

    _RU_RANGE_RX = re.compile(
        r"\b(" + _RU_ALT + r")\s*[-–—~〜～]\s*(" + _RU_ALT + r")\b")

    _RU_COEF_SCALE_RX = re.compile(
        r"(?<![\d.])(?<![а-яё])(\d+(?:[\s.,]\d{3})*)\s*"
        r"(тысяча|тысячи|тысяч|миллион|миллиона|миллионов|"
        r"миллиард|миллиарда|миллиардов|тыс\.?)(?![а-яё])", re.I)

    # «二〜三日» (digit sep digit 日).
    # Spoken estimates such as 一日二日で. Check for calendar dates below.
    _JA_REPEAT_DAY_RX = re.compile(
        r"(?<![0-9零〇一二三四五六七八九十百千万億])"
        r"([1-9一二三四五六七八九])日[ \t]*[、,]?[ \t]*([1-9一二三四五六七八九])日")
    _JA_DUR_RANGE_RX = re.compile(
        r"(?<![0-9零〇一二三四五六七八九十百千万億])"
        r"(?:([零〇一二三四五六七八九])([零〇一二三四五六七八九])日"
        r"|([0-9零〇一二三四五六七八九十])[、〜～~-]([零〇一二三四五六七八九])日)")

    @classmethod
    def _ja_single(cls, ch: str):
        ""
        ch = (ch or "").translate(cls._FW2DIG)
        if ch.isdigit():
            return int(ch)
        return cls._JA_DIG.get(ch)

    # Whole words and unambiguous symbols. A language never implies a currency.
    _UNIT_WORDS = {
        "inch": "inch inches",
        "day": "day days tag tage tagen jour jours día días dia dias giorno giorni",
        "week": "week weeks woche wochen semaine semaines semana semanas settimana settimane",
        "hour": "hour hours stunde stunden heure heures hora horas ora ore",
        "eur": "euro euros €", "usd": "dollar dollars dólar dólares",
        "gbp": "£", "rub": "₽", "krw": "₩",
    }
    _UNIT_ALIASES = {word: unit for unit, words in _UNIT_WORDS.items() for word in words.split()}
    # Compound adjectives attach a unit directly to a digit. Only consume
    # known measurements, never a generic dash, model ID, range or sign.
    _COMPOUND_UNITS = (
        ("inch", re.compile(r"дюй?м(?:ов[а-яё]*)?|inch(?:es)?", re.I)),
        ("day", re.compile(r"дневн[а-яё]+|days?", re.I)),
        ("week", re.compile(r"недельн[а-яё]+|weeks?", re.I)),
        ("hour", re.compile(r"часов[а-яё]+|hours?", re.I)),
    )
    _UNIT_WORD_RX = re.compile(r"[^\W\d_]+|[€£₽₩]")
    _PREFIX_RX = re.compile(r"(?<![a-zA-Z])([A-Z]{3}|[€£₽₩])\s*$")
    _UNIT_RX = re.compile(
        r"(円|yen\b|иен\w*|йен\w*|¥|руб(?:л\w*)?|₽|roubles?\b|rubles?\b|\$|"
        r"доллар\w*|€|евро(?![а-я])|юан\w*|юань|"
        r"yuan(?![a-z])|元|грн\b|гривн\w*|₴|₩|вон\w*|"
        r"дюй?м\w*|インチ|"
        r"дней|днём|день|дня|дню|неделя|недели|недель|週間|"

        r"時間|日间?|日|час[а-яё]*)", re.I)
    _CUR_CLASSES = (
        ("jpy", re.compile(r"^(?:円|yen|иен\w*|йен\w*|¥)$")),
        ("rub", re.compile(r"^(?:руб(?:л\w*)?|₽|roubles?|rubles?)$")),
        ("usd", re.compile(r"^(?:\$|доллар\w*|dollar\w*)$")),
        ("eur", re.compile(r"^(?:€|евро|euro\w*)$")),
        ("cny", re.compile(r"^(?:юан\w*|юань|yuan|元)$")),
        ("uah", re.compile(r"^(?:грн|гривн\w*|₴)$")),
        ("krw", re.compile(r"^(?:₩|вон\w*)$")),
    )

    _MEAS_CLASSES = (
        ("inch", re.compile(r"^(?:дюй?м\w*|インチ)$")),

        ("day", re.compile(r"^(?:день|дня|дней|дню|днём|日间?|日|day(?:s)?)$")),
        ("week", re.compile(r"^(?:неделя|недели|недель|週間|week(?:s)?)$")),
        ("hour", re.compile(r"^(?:час[а-яё]*|時間|hour(?:s)?)$")),
    )

    @classmethod
    def _unit_class(cls, tok: str) -> str:
        low = (tok or "").lower()
        if not low:
            return ""
        for name, rx in cls._CUR_CLASSES:
            if rx.match(low):
                return name
        for name, rx in cls._MEAS_CLASSES:
            if rx.match(low):
                return name
        return low

    @classmethod
    def _ja_value(cls, run: str):
        ""
        s = run.translate(cls._FW2DIG)
        if not s:
            return None
        total = sec = num = 0
        seen = False
        i, n = 0, len(s)
        while i < n:
            ch = s[i]
            if ch.isdigit():
                j = i
                while j < n and s[j].isdigit():
                    j += 1
                num = int(s[i:j])
                i = j
                seen = True
                continue
            if ch in cls._JA_DIG:
                num = cls._JA_DIG[ch]
                seen = True
            elif ch in cls._JA_SCA:
                sec += (num or 1) * cls._JA_SCA[ch]
                num = 0
                seen = True
            elif ch in ("万", "億"):
                mult = 10000 if ch == "万" else 100000000
                total = (total + sec + num) * mult
                sec = num = 0
                seen = True
            else:
                return None
            i += 1
        if not seen:
            return None
        return total + sec + num

    @classmethod
    def _ru_value(cls, words):
        ""
        total = cur = 0
        seen = False
        for w in words:
            if w in cls._RU_UNIT_WORDS:
                cur += cls._RU_UNIT_WORDS[w]
                seen = True
            elif w in cls._RU_SCALE:
                sc = cls._RU_SCALE[w]
                if sc >= 1000000:
                    total += (cur or 1) * sc
                    cur = 0
                else:
                    cur = (cur or 1) * sc
                seen = True
            else:
                return None
        if not seen:
            return None
        return total + cur

    @classmethod
    def _num_spans(cls, text: str, *, spoken_durations=False) -> list:
        ""
        if not text:
            return []
        t = text.translate(cls._FW2DIG)
        out = []
        taken = []

        def _taken(pos):
            return any(a <= pos < b for a, b in taken)

        def _unit_at(pos):
            if pos and pos < len(t) and t[pos - 1].isdigit() and t[pos] in "-‐‑–":
                word = cls._UNIT_WORD_RX.match(t, pos + 1)
                if word:
                    for unit, pattern in cls._COMPOUND_UNITS:
                        if pattern.fullmatch(word[0]):
                            return word[0], unit
                return "", ""
            k = pos
            while k < len(t) and t[k].isspace():
                k += 1
            word = cls._UNIT_WORD_RX.match(t, k)
            if word:
                token = word[0]
                if token in CURRENCIES:
                    return token, token.lower()
                alias = cls._UNIT_ALIASES.get(token.lower())
                if alias:
                    return token, alias
            m = cls._UNIT_RX.match(t, k)
            if not m:
                return "", ""
            return m.group(0), cls._unit_class(m.group(0))

        def _prefix_unit(pos):
            m = cls._PREFIX_RX.search(t, max(0, pos - 12), pos)
            if not m:
                return ""
            return m[1].lower() if m[1] in CURRENCIES else cls._UNIT_ALIASES.get(m[1], "")

        _DUR_CTX_RX = re.compile(r"(で|以内|くらい|ぐらい|ほど|程|間|弱)")

        def _is_cal(pos):
            ""
            return pos > 0 and t[pos - 1] in "年月"

        def _sign_before(pos):
            j = pos
            while j > 0 and t[j - 1] == " ":
                j -= 1
            if j >= 1 and t[j - 1] in "-−":

                if (j == pos and pos >= 2 and t[pos - 2].isascii()
                        and t[pos - 2].isalnum()):
                    return 1
                return -1
            if t[max(0, j - 6):j].lower().endswith("минус"):
                return -1
            return 1

        ja_spans = [m.span() for m in cls._JA_RUN_RX.finditer(t)
                    if not m.group(0).isdigit()]

        def _in_ja(pos):
            return any(a <= pos < b for a, b in ja_spans)

        for m in cls._JA_REPEAT_DAY_RX.finditer(t):
            if t[:m.start()].rstrip().endswith(("年", "月")):
                taken.append(m.span())
                continue
            a, b = map(cls._ja_single, m.groups())
            if b == a + 1 and _DUR_CTX_RX.match(t[m.end():].lstrip()):
                taken.append(m.span())
                out.append((m.start(), m.end(), "range", (a, b), "day", "日", True))

        for m in re.finditer(r"(\d+)\s*[-–—~〜～]\s*(\d+)", t):
            a, b = int(m.group(1)), int(m.group(2))
            if a > 999999999 or b > 999999999:
                continue

            if m.start() > 0 and t[m.start() - 1] in "年月":
                taken.append(m.span())
                continue
            taken.append(m.span())
            _, ucls = _unit_at(m.end())
            ucls = ucls or _prefix_unit(m.start())
            out.append((m.start(), m.end(), "range", (a, b), ucls, "", False))

        for m in cls._RU_RANGE_RX.finditer(t):
            if _taken(m.start()):
                continue
            v1 = cls._ru_value([m.group(1)])
            v2 = cls._ru_value([m.group(2)])
            if v1 is None or v2 is None or v1 >= v2:
                continue
            taken.append(m.span())
            _, ucls = _unit_at(m.end())
            out.append((m.start(), m.end(), "range", (v1, v2), ucls, "",
                        False))

        for m in cls._JA_DUR_RANGE_RX.finditer(t):
            if _taken(m.start()):
                continue

            if m.start() > 0 and t[m.start() - 1] in "年月":
                taken.append(m.span())
                continue
            v1 = cls._ja_single(m.group(1) or m.group(3))
            v2 = cls._ja_single(m.group(2) or m.group(4))
            if v1 is None or v2 is None or v1 >= v2:
                continue
            taken.append(m.span())
            out.append((m.start(), m.end(), "range", (v1, v2), "day", "",
                        False))

        for m in cls._RU_COEF_SCALE_RX.finditer(t):
            if _taken(m.start()) or _in_ja(m.start()):
                continue
            coef_s = re.sub(r"[\s.,]", "", m.group(1))
            if not coef_s.isdigit():
                continue
            coef = int(coef_s)
            if coef <= 0 or coef >= 1000:
                continue
            scale = m.group(2).lower().rstrip(".")
            sc = 1000 if scale == "тыс" else cls._RU_SCALE[scale]
            unit_tok, ucls = _unit_at(m.end())
            a, b = m.span()
            tail = t[:a].rstrip()
            for cand in cls._RU_RUN_RX.finditer(t[:a]):
                if cand.end() != len(tail):
                    continue
                if cls._ru_value(cand.group(0).split()) == coef:
                    a = cand.start()
                    break
            taken.append((a, b))
            out.append((a, b, "num", _sign_before(a) * coef * sc, ucls,
                        unit_tok, True))

        for m in cls._DIG_RX.finditer(t):
            if _taken(m.start()) or _in_ja(m.start()):
                continue
            tail = t[m.end():].lstrip()
            if tail.startswith(("年", "月")):
                continue

            dur_day = tail.startswith("日間")
            if tail.startswith("日") and not dur_day:

                if (not _is_cal(m.start())
                        and _DUR_CTX_RX.match(t[m.end() + 1:].lstrip())):
                    _v = int(re.sub(r"[\s.,]", "", m.group(0)))
                    taken.append((m.start(), m.end() + 1))
                    out.append((m.start(), m.end() + 1, "num",
                                _sign_before(m.start()) * _v, "day",
                                "日", False))
                continue
            val = int(re.sub(r"[\s.,]", "", m.group(0)))
            sign = _sign_before(m.start())
            if dur_day:
                ucls = "day"
            else:
                _, ucls = _unit_at(m.end())
                ucls = ucls or _prefix_unit(m.start())
            taken.append(m.span())
            out.append((m.start(), m.end(), "num", sign * val, ucls, "", False))

        for m in cls._JA_RUN_RX.finditer(t):
            if _taken(m.start()):
                continue
            run = m.group(0)
            if run.isdigit():
                continue
            tail = t[m.end():].lstrip()
            if tail.startswith(("年", "月")):
                continue

            dur_day = tail.startswith("日間")
            if tail.startswith("日") and not dur_day:

                if (not _is_cal(m.start())
                        and _DUR_CTX_RX.match(t[m.end() + 1:].lstrip())):
                    _v = cls._ja_value(run)
                    if _v is not None:
                        taken.append((m.start(), m.end() + 1))
                        out.append((m.start(), m.end(), "num",
                                    _sign_before(m.start()) * _v, "day",
                                    "日", True))
                continue
            val = cls._ja_value(run)
            if val is None:
                continue
            if dur_day:
                utok, ucls = "", "day"
            else:
                utok, ucls = _unit_at(m.end())
                if not utok and (len(run) < 2 or not any(
                        c in run for c in "十百千万億")):
                    continue

            sign = _sign_before(m.start())
            taken.append(m.span())
            out.append((m.start(), m.end(), "num", sign * val, ucls, utok,
                        True))

        for m in cls._RU_RUN_RX.finditer(t):
            if _taken(m.start()):
                continue
            words = m.group(0).split()
            sign = 1
            if words and words[0] == "минус":
                sign = -1
                words = words[1:]
            val = cls._ru_value(words)
            if val is None:
                continue
            utok, ucls = _unit_at(m.end())

            real_utok = ("" if not spoken_durations and ucls in ("day", "week", "hour")
                         else utok)

            if not real_utok and len(words) < 2 and val < 10 and not any(
                    w in cls._RU_HUND for w in words):
                continue
            taken.append(m.span())
            out.append((m.start(), m.end(), "num", sign * val, ucls, utok,
                        True))
        out.sort()
        return out

    @classmethod
    def _num_facts(cls, s: str) -> list:
        ""
        facts = []
        for span in cls._num_spans(s or ""):
            kind, val, ucls = span[2], span[3], span[4]
            vstr = (f"{val[0]}-{val[1]}" if kind == "range" else str(val))
            facts.append((kind, vstr, ucls or ""))
        return facts

    @classmethod
    def _num_vals(cls, s: str, *, spoken_durations=False) -> list:
        ""
        out = []
        for span in cls._num_spans(s or "", spoken_durations=spoken_durations):
            if span[2] == "num":
                out.append((span[3], bool(span[6]), span[4] or ""))
        return out

    @classmethod
    def _subset_sum(cls, vals, target):
        ""
        def rec(k, acc, chosen):
            if acc == target:
                return chosen
            if k >= len(vals):
                return None
            r = rec(k + 1, acc + vals[k], chosen + [k])
            if r is not None:
                return r
            return rec(k + 1, acc, chosen)
        return rec(0, 0, [])

    @classmethod
    def _facts_ok(cls, s_vals, o_vals) -> bool:
        ""
        sv = [v for v, _sp, _u in s_vals]
        ov = [v for v, _sp, _u in o_vals]
        if sorted(sv) == sorted(ov):
            return True
        if sum(sv) != sum(ov):
            return False

        rem = list(ov)
        pend = []
        for v in sorted(sv, reverse=True):
            if v in rem:
                rem.remove(v)
                continue
            comp = cls._subset_sum(rem, v)
            if comp is None:
                pend.append(v)
                continue
            for i in sorted(comp, reverse=True):
                rem.pop(i)

        sp_map = {}
        for v, sp, _u in s_vals:
            sp_map.setdefault(v, sp)
        pend_sp = [(v, sp_map.get(v, False)) for v in pend]
        for o in list(rem):
            idxs = [i for i, (_v, sp) in enumerate(pend_sp) if sp]
            svals = [pend_sp[i][0] for i in idxs]
            comp = cls._subset_sum(svals, o) if svals else None
            if comp is not None:
                for k in sorted(comp, reverse=True):
                    pend_sp.pop(idxs[k])
                rem.remove(o)
        return not pend_sp and not rem

    _JA_CASE_COUNT = re.compile(
        r"((?<!物)件数(?:が|は|も)?\s*(?:約|およそ)?\s*)"
        r"([零〇一二三四五六七八九十百千万億0-9０-９]+)軒")

    @classmethod
    def normalize_amounts(cls, text: str, src: str = "") -> str:
        ""
        # 件 (cases) and 軒 (buildings) are homophones. Only correct a
        # counter explicitly introduced by 件数. Exclude 物件数 (properties).
        if src == "ja" and text and "件数" in text and "軒" in text:
            def case_count(match):
                digits = match[2]
                val = cls._ja_value(digits)
                if val is not None and val >= 10 and cls._num_facts(digits) == [("num", str(val), "")]:
                    digits = str(val)
                return match[1] + digits + "件"
            text = cls._JA_CASE_COUNT.sub(case_count, text)
        spans = cls._num_spans(text or "")
        if not spans:
            return text
        pieces = []
        pos = 0
        for start, end, kind, val, ucls, utok, spelled in spans:
            if kind == "range" and spelled and utok == "日":
                pieces.extend((text[pos:start], f"{val[0]}〜{val[1]}日"))
                pos = end
                continue
            # Missing counter in speech. Keep an explicit compound magnitude
            # together for the translator, without inferring any currency.
            compound = (src == "ja" and not utok and kind == "num" and val >= 10000
                        and re.fullmatch(r"[一二三四五六七八九十百千]+万[一二三四五六七八九十百千]+",
                                         text[start:end]))
            if kind != "num" or not spelled or not (utok or compound):
                continue
            pieces.append(text[pos:start])

            pieces.append(str(val))
            pos = end
        pieces.append(text[pos:])
        return "".join(pieces)

    _ANCHOR_GROUPS = (
        ("battery", ("аккумулятор", "батар", "batter", "バッテリー")),
        ("screen", ("экр", "дисплей", "screen", "画面")),
    )
    _ANCHOR_WIN = 16

    @classmethod
    def _anchor_amounts(cls, s: str) -> dict:
        ""
        text = s or ""
        low = text.translate(cls._FW2DIG).lower()
        anchors = []
        for gname, stems in cls._ANCHOR_GROUPS:
            for stem in stems:
                i = low.find(stem)
                while i != -1:

                    ws = i
                    while ws > 0 and low[ws - 1].isalpha():
                        ws -= 1
                    we = i + len(stem)
                    while we < len(low) and low[we].isalpha():
                        we += 1
                    anchors.append((ws, we, gname))
                    i = low.find(stem, i + 1)
        groups = {}
        if not anchors:
            return groups
        for span in cls._num_spans(text):
            if span[2] != "num":
                continue
            a, b = span[0], span[1]
            gaps = []
            for ast, ae, gname in anchors:
                if ast >= b:
                    gap = ast - b
                elif a >= ae:
                    gap = a - ae
                else:
                    gap = 0
                if gap <= cls._ANCHOR_WIN:
                    gaps.append((gap, gname))
            if not gaps:
                continue
            mg = min(g for g, _gn in gaps)
            near = {gn for g, gn in gaps if g == mg}
            if len(near) == 1:
                groups.setdefault(near.pop(), set()).add(span[3])
        return groups

    def _confab(self, text: str, out: str, dst: str):
        ""

        s_vals, o_vals = self._num_vals(text), self._num_vals(out)
        # Some translations put a queue number directly before a duration.
        # Check the two tokens separately only when the source has exactly
        # those two plain numbers, in order. Never reinterpret prices, ranges,
        # thousands, decimals or an output that really merged the digits.
        if (dst in tiny_languages.EXTENDED and len(s_vals) == 2 and len(o_vals) == 1
                and all(not spoken and not unit and 0 < v < 100
                        for v, spoken, unit in s_vals)
                and not o_vals[0][1] and not o_vals[0][2]):
            values = [str(row[0]) for row in s_vals]
            if values == re.findall(r"\d+", text) == re.findall(r"\d+", out):
                separated = re.sub(r"(?<=\d) (?=\d)", " · ", out)
                if separated != out:
                    o_vals = self._num_vals(separated)

        _DURS = ("day", "week", "hour")

        # without turning every standalone spoken count into a price.
        if any(u in _DURS for _, _, u in s_vals) and re.search("[а-яё]", out or "", re.I):
            o_vals = self._num_vals(out.lower(), spoken_durations=True)
        if any(u in _DURS for _, _, u in o_vals) and re.search("[а-яё]", text or "", re.I):
            s_vals = self._num_vals(text.lower(), spoken_durations=True)
        s_rng = sorted(tuple(f) for f in self._num_facts(text)
                       if f[0] == "range")
        o_rng = sorted(tuple(f) for f in self._num_facts(out)
                       if f[0] == "range")
        if s_rng != o_rng:
            sv = [f[1] for f in s_rng]
            ov = [f[1] for f in o_rng]
            if sv == ov:
                return "числа"

            if not ov and not o_vals and all(f[2] in _DURS for f in s_rng):
                pass
            elif not sv and not s_vals and all(f[2] in _DURS for f in o_rng):
                pass
            else:
                return "числа"
        if s_vals or o_vals:
            if not s_vals:

                if not all(v == 1 and not u for v, _sp, u in o_vals) \
                        and not all(u in ("day", "week", "hour")
                                    for _v, _sp, u in o_vals):
                    return "числа"
            else:

                _dur_prose = (not o_vals
                              and all(u in ("day", "week", "hour")
                                      for _v, _sp, u in s_vals))
                if not o_vals and not _dur_prose:
                    return "числа"
                if o_vals and not self._facts_ok(s_vals, o_vals):
                    return "числа"

                su = {u for _v, _sp, u in s_vals
                      if u and u not in ("day", "week", "hour")}
                ou = {u for _v, _sp, u in o_vals
                      if u and u not in ("day", "week", "hour")}
                if su and ou and su != ou:
                    return "валюта"
                if su and not ou:
                    return "валюта"

                sd = {u for _v, _sp, u in s_vals
                      if u in ("day", "week", "hour")}
                od = {u for _v, _sp, u in o_vals
                      if u in ("day", "week", "hour")}
                if sd and od and sd != od:
                    return "валюта"
                # A price elsewhere in the sentence can hide a day→yen
                # substitution. Compare explicit units at the same value.
                for v in {v for v, _, u in s_vals if u}:
                    left = sorted(u for n, _, u in s_vals if n == v)
                    right = sorted(u for n, _, u in o_vals if n == v)
                    if right and all(left + right) and left != right:
                        return "валюта"

        s_anch = self._anchor_amounts(text)
        o_anch = self._anchor_amounts(out)
        gnames = sorted(s_anch)
        for gi in range(len(gnames)):
            for gj in range(gi + 1, len(gnames)):
                ga, gb = gnames[gi], gnames[gj]
                oa, ob = o_anch.get(ga), o_anch.get(gb)
                if not oa or not ob:
                    continue
                for x in s_anch[ga]:
                    for y in s_anch[gb]:
                        if x != y and y in oa and x in ob:
                            return "числа"
        t0 = len((text or "").strip())
        if t0 >= 12:
            cap = (2.5 if dst in self._CJK_DST else 3.2) * t0 + 20
        else:

            cap = (2.5 if dst in self._CJK_DST else 3.2) * t0 + 24
        if len(out or "") > cap:
            return "длина"
        return None

    @staticmethod
    def _ctx_block(ctx, lang_names: dict) -> str:
        ""
        rows = []
        for t, l in ctx or []:
            t = (t or "").strip()
            if t:
                rows.append(f"[{lang_names.get(l, l) if l else '?'}] "
                            f"{t[:300]}")
        return "\n".join(rows[:10])

    def translate(self, text: str, src: str, dst: str, lang_names: dict,
                  timeout=90, hint: str = "", ctx=None, prev=None,
                  echo_sim: float = 0.85, max_tokens: int = 256,
                   prev2: tuple = None, deadline: float = None,
                   ask_gate=None) -> str:
        ""
        if any(retired_language(c) and c not in getattr(self, "speech_codes", ()) for c in (src, dst)):
            return ""

        ntext = self.normalize_amounts(text, src)
        try:
            out = self._translate_body(text, src, dst, lang_names, timeout,
                                       hint, ctx, max_tokens, deadline=deadline,
                                       ask_gate=ask_gate)
        except ConfabFailed as cf:

            raw = cf.out or ""
            if not raw:
                raise
            s1, cut = self._strip_ctx(raw, ctx, text)
            if cut:
                self._note(f"[mt] контекст в переводе ({len(text)} зн.): "
                           f"убран абзацев {cut}, дословно совпадают с "
                           f"репликой контекста (приватность .166)")
            if prev and src != dst:

                apart = self._sim(text, prev[0])
                plan = self._echo_plan(text, prev[0], echo_sim)
                if apart <= self.MT_TIER_SRC:
                    plan = min(plan, self.MT_ECHO_TIER)

                if apart < self.MT_SRC_SIM:
                    s1, nbad = self._strip_echo(s1, prev[0], prev[1], plan)
                    if nbad:

                        if "\n" in raw:
                            frag = "вычёркнут абзац, похожий на прошлую фразу"
                        elif nbad == 1:
                            frag = ("вычёркнута предняя фраза, похожая на "
                                    "прошлую фразу")
                        else:
                            frag = ("вычёркнуты предние фразы, похожие на "
                                    "прошлую фразу")
                        self._note(f"[mt] анти-эхо: ({len(text)} зн.) — из "
                                   f"ответа {frag} ({nbad}), показан "
                                   f"остаток (приватность .84; спасение "
                                   f".179)")

                    if (self._is_fragment(text, prev[0])
                            and self._sim(raw, prev[1]) >= plan):
                        self._note(f"[mt] анти-эхо: ({len(text)} зн.) — "
                                   f"обрывок, его перевод = перевод прошлой "
                                   f"фразы; зелёная строка пустая "
                                   f"(приватность .166)")
                        return ""

                    if self._confab(text, s1, dst) and max(
                            self._sim(raw, prev[1]),
                            self._sim(raw, prev[0])) >= plan:
                        fam = self._family()
                        bare = (self._hy_prompt(ntext, src, dst)
                                if fam == "hy" else
                                f"Переведи с {lang_names.get(src, src)} на "
                                f"{lang_names.get(dst, dst)}:\n\n{ntext}")
                        if hint:
                            bare += ("\n\n" + hint) if fam == "hy" else hint

                        tmo2 = timeout
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            tmo2 = min(timeout, rem) if rem > 0 else 0
                        out2 = ""
                        if tmo2 > 0:
                            try:
                                out2 = self._ask(
                                    bare, 0.7 if fam == "hy" else 0.0,
                                    tmo2, family=fam,
                                    max_tokens=max_tokens)
                            except Exception:
                                out2 = ""
                        if (out2 and self._looks_translated(text, out2, dst)
                                and max(self._sim(out2, prev[1]),
                                        self._sim(out2, prev[0])) < plan
                                and self._strip_ctx(out2, ctx, text)[1] == 0
                                and not self._confab(text, out2, dst)):
                            self._note(f"[mt] анти-эхо: ({len(text)} зн.) — "
                                       f"отклонённый гардом ответ был эхом "
                                       f"прошлой фразы, голый перезапрос "
                                       f"(планка .82) дал свой перевод "
                                       f"(спасение .179)")
                            return out2

            if (s1 and not self._confab(text, s1, dst)
                    and not self._wrong_lang(text, s1, dst)):
                out = s1
            else:
                raise

        out, cut = self._strip_ctx(out, ctx, text)
        if cut:
            self._note(f"[mt] контекст в переводе ({len(text)} зн.): убран "
                       f"абзацев {cut}, дословно совпадают с репликой "
                       f"контекста (приватность .166)")

        pairs = [] if (src == dst or not out) else (
            ([(prev[0], prev[1], True)] if prev else [])
            + ([(prev2[0], prev2[1], False)] if prev2 else []))
        for p_src, p_out, foreign in pairs:
            plan = self._echo_plan(text, p_src, echo_sim)

            sim_out = self._sim(out, p_out)
            sim_src = self._sim(out, p_src)
            apart = self._sim(text, p_src)

            if apart <= self.MT_TIER_SRC:
                plan = min(plan, self.MT_ECHO_TIER)
            if (max(sim_out, sim_src) >= plan
                    and apart < self.MT_SRC_SIM):
                self._note(f"[mt] анти-эхо: ({len(text)} зн.) ответ "
                           f"совпадает с прошлой фразой "
                           f"(перевод sim={sim_out:.2f}, "
                           f"исходник sim={sim_src:.2f}, планка "
                           f"{plan:.2f}) — перезапрос без контекста")
                fam = self._family()
                bare = (self._hy_prompt(ntext, src, dst) if fam == "hy"
                        else f"Переведи с {lang_names.get(src, src)} на "
                             f"{lang_names.get(dst, dst)}:\n\n{ntext}")
                if hint:
                    bare += ("\n\n" + hint) if fam == "hy" else hint

                tmo2 = timeout
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return out
                    tmo2 = min(timeout, rem)
                try:
                    out2 = self._ask(bare, 0.7 if fam == "hy" else 0.0,
                                     tmo2, family=fam,
                                     max_tokens=max_tokens)
                except Exception:
                    return out
                if (self._looks_translated(text, out2, dst)
                        and max(self._sim(out2, p_out),
                                self._sim(out2, p_src)) < plan
                        and self._strip_ctx(out2, ctx, text)[1] == 0
                        and not self._confab(text, out2, dst)):
                    out = out2
                else:

                    self._note(f"[mt] анти-эхо: и без контекста повтор "
                               f"({len(out2)} зн., приватность .166)")
                    if foreign and self._is_fragment(text, p_src):
                        self._note(f"[mt] анти-эхо: ({len(text)} зн.) — "
                                   f"обрывок, его перевод = перевод прошлой "
                                   f"фразы; зелёная строка пустая "
                                   f"(приватность .166)")
                        return ""

            if foreign and apart < self.MT_SRC_SIM:
                cut, nbad = self._strip_echo(out, p_src, p_out, plan)
                if nbad:

                    if "\n" in out:
                        frag = "вычёркнут абзац, похожий на прошлую фразу"
                    elif nbad == 1:
                        frag = "вычёркнута предняя фраза, похожая на прошлую фразу"
                    else:
                        frag = "вычёркнуты предние фразы, похожие на прошлую фразу"
                    self._note(f"[mt] анти-эхо: ({len(text)} зн.) — из "
                               f"ответа {frag} ({nbad}), показан остаток "
                               f"(приватность .166)")
                    out = cut

        if out:
            bad = self._confab(text, out, dst)
            if bad:
                self._note(f"[mt] гард домысла ({bad}): вырезанный ответ "
                           f"потерял факты — не публикуем")
                raise ConfabFailed(bad, out)

            if src != dst and self._wrong_lang(text, out, dst):
                raise WrongLangFailed("письмо ответа не соответствует "
                                      "целевому языку", out)
        return out

    MT_SHORT_SRC = 10

    MT_ECHO_SHORT = 0.60

    MT_ECHO_TIER = 0.62
    MT_TIER_SRC = 0.35

    MT_CTX_SIM = 0.80
    MT_CTX_MIN = 8

    def _strip_ctx(self, out: str, ctx, text: str) -> tuple:
        ""
        if not out or not ctx:
            return out, 0
        paras = [p for p in re.split(r"\n+", out) if p.strip()]
        if len(paras) < 2:
            return out, 0
        bad = []
        for p in paras:
            if len(self._core(p)) < self.MT_CTX_MIN:
                continue
            for t, _l in ctx or []:
                if not t or len(self._core(t)) < self.MT_CTX_MIN:
                    continue

                if self._sim(text, t) >= self.MT_SRC_SIM:
                    continue
                if self._sim(p, t) >= self.MT_CTX_SIM:
                    bad.append(p)
                    break
        if not bad:
            return out, 0
        keep = [p for p in paras if p not in bad]
        if not keep:
            return out, 0
        return "\n\n".join(keep), len(bad)

    def _strip_echo(self, out: str, p_src: str, p_out: str,
                    plan: float) -> tuple:
        ""
        if not out:
            return out, 0

        def alike(s: str) -> bool:
            return max(self._sim(s, p_out), self._sim(s, p_src)) >= plan

        paras = [p for p in re.split(r"\n+", out) if p.strip()]
        if len(paras) < 2:
            if not paras or alike(paras[0]):
                return out, 0
            sents = [s for s in _SENT_SPLIT.split(paras[0]) if s.strip()]
            k = 0
            while (k < len(sents) - 1 and
                   len(self._core(sents[k])) >= self.MT_CTX_MIN and alike(sents[k])):
                k += 1
            rest = " ".join(sents[k:])
            if k and len(self._core(rest)) >= self.MT_CTX_MIN and not alike(rest):
                return rest, k
            return out, 0
        bad = []
        for p in paras:
            if len(self._core(p)) < self.MT_CTX_MIN:
                continue
            if alike(p):
                bad.append(p)
        if not bad:
            return out, 0
        keep = [p for p in paras if p not in bad]
        if not keep:
            return out, 0
        return "\n\n".join(keep), len(bad)

    @classmethod
    def _is_fragment(cls, text: str, p_src: str) -> bool:
        n, m = len(cls._core(text or "")), len(cls._core(p_src or ""))
        return 0 < n <= cls.MT_SHORT_SRC and m >= 3 * n

    @classmethod
    def _echo_plan(cls, text: str, p_src: str, echo_sim: float) -> float:
        ""
        return cls.MT_ECHO_SHORT if cls._is_fragment(text, p_src) else echo_sim

    MT_SRC_SIM = 0.60

    @classmethod
    def _sim(cls, a: str, b: str) -> float:
        import difflib
        ca, cb = cls._core(a), cls._core(b)
        if not ca or not cb:
            return 0.0
        return difflib.SequenceMatcher(None, ca, cb).ratio()

    def _translate_body(self, text: str, src: str, dst: str, lang_names: dict,
                  timeout=90, hint: str = "", ctx=None,
                  max_tokens: int = 256, deadline: float = None,
                  ask_gate=None) -> str:
        if not self.base:
            raise RuntimeError(self.note or "translation engine not configured")

        def _tmo(t: float) -> float:

            if deadline is None:
                return t
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise DeadlineExceeded("deadline exceeded (ready/prompt)")
            return min(t, rem)

        if self.state in ("loading", "off"):
            if not self._ready.wait(_tmo(timeout)):
                raise RuntimeError(self.note or f"translator: {self.state}")
        src_n = lang_names.get(src, src)
        dst_n = lang_names.get(dst, dst)
        fam = self._family()

        ntext = self.normalize_amounts(text, src)
        # Keep conversation history except for conflicting older quotes and
        # measurements in a turn that already provides its own numeric facts.
        if ctx:
            current = set(MT._num_facts(text))
            if current:
                ctx = [(line, lang) for line, lang in ctx
                       if current.issuperset(MT._num_facts(line))]
        cblk = self._ctx_block(ctx, lang_names)
        if fam == "hy":
            ask, temp = self._hy_prompt(ntext, src, dst), 0.7
            bare = ask
            if cblk:
                ask = ("Conversation context (do not translate):\n" + cblk
                       + "\n\n" + ask)
            if hint:
                ask += "\n\n" + hint
        else:
            ask, temp = f"Переведи с {src_n} на {dst_n}:\n\n{ntext}", 0.2
            bare = ask
            if cblk:
                ask = ("Контекст разговора (не переведи его):\n" + cblk
                       + "\n\n" + ask)
            if hint:
                ask += hint
        def _ask_gate_ok():

            return True if ask_gate is None else bool(ask_gate())
        if not _ask_gate_ok():

            raise GenerationBudgetExceeded(
                "бюджет родных запросов на ревизию исчерпан")
        out = self._ask(ask, temp, _tmo(timeout), family=fam, max_tokens=max_tokens)
        if src != dst and not self._looks_translated(text, out, dst):
            self._note(f"[mt] эхо-гард: ({len(text)} зн. → {len(out)} зн.) "
                       f"не похоже на перевод на {dst_n} — требую заново "
                       f"(приватность .166)")

            try:

                retry = bare
                if (fam == "index" and dst in tiny_languages.EXTENDED
                        and src in tiny_languages.INDEX_RETRY_NAMES
                        and (not self._has_script(out, dst)
                             or tiny_languages.mixed_script(text, out, dst))):
                    names = tiny_languages.INDEX_RETRY_NAMES
                    retry = (f"请将以下{names[src]}文本翻译为{names[dst]}，"
                             f"直接输出翻译结果，不要进行任何解释。\n\n{ntext}")
                out2 = (self._ask(retry, 0.7 if fam == "hy" else 0.0,
                                  _tmo(timeout), family=fam,
                                  max_tokens=max_tokens)
                        if _ask_gate_ok() else "")
            except DeadlineExceeded:
                out2 = ""
            if out2 and self._looks_translated(text, out2, dst):
                out = out2
            elif self._has_script(out2, dst):

                out = out2

        if src != dst and self._wrong_lang(text, out, dst):
            raise WrongLangFailed("письмо ответа не соответствует целевому "
                                  "языку", out)
        bad = self._confab(text, out, dst)
        if bad:
            self._note(f"[mt] гард домысла ({bad}): {len(text)} зн. → "
                       f"{len(out)} зн. — холодный перезапрос "
                       f"(приватность .166)")
            cold = bare + ("\n\nTranslate only the text above, add nothing."
                          if fam == "hy" else
                          "\n\nПереведи ровно эту фразу, ничего не добавляй.")
            try:

                out2 = (self._ask(cold, 0.2 if fam == "hy" else 0.0,
                                  _tmo(timeout), family=fam,
                                  max_tokens=max_tokens)
                        if _ask_gate_ok() else "")
            except DeadlineExceeded:

                raise
            except Exception:

                # (audit: «a failed validation must not display an unsafe

                raise ConfabFailed(bad, out) from None
            if (self._looks_translated(text, out2, dst)
                    and not self._confab(text, out2, dst)):
                return out2

            if (out2 and len(out2) < len(out)
                    and not self._confab(text, out2, dst)
                    and not self._wrong_lang(text, out2, dst)):
                return out2

            raise ConfabFailed(
                bad, out2 if (out2 and len(out2) < len(out)) else out)
        return out

    # ------------------------------------------------------------------

    #

    #

    _FIX_T = ("Please translate the following text from {lang} to "
              "{lang}:\n\n")

    FIX_SIM = 0.55

    FIX_NEW_WORDS = 2

    FIX_SIM_LOOSE = 0.42

    FIX_NEW_WORDS_LOOSE = 5

    FIX_TRUST_P = 0.86

    @staticmethod
    def _stems(s: str) -> list:
        ""
        return [w[:4] for w in re.findall(r"[\w]+", (s or "").lower(),
                                          flags=re.UNICODE)
                if len(w) >= 3]

    @classmethod
    def _new_words(cls, t0: str, out: str) -> int:
        ""
        base = cls._stems(t0)
        fresh = 0
        for w in cls._stems(out):
            if not any(b.startswith(w) or w.startswith(b) for b in base):
                fresh += 1
        return fresh

    def fix_ok(self, text: str, out: str, lang: str,
               loose: bool = False) -> bool:
        ""
        import difflib
        out = (out or "").strip()
        t0 = (text or "").strip()
        if not out or out == t0:
            return False
        if not self._has_script(out, lang):
            return False
        forb = self._FORBID.get(lang)
        if forb and re.search(forb, out):
            return False
        if self._digits(text) and (self._digits(out) - self._digits(text)):
            return False
        if len(out) > 1.7 * len(t0) + 12 or len(out) < 0.45 * len(t0):
            return False
        if lang not in ("ja", "zh") and \
                len(re.findall(r"[^\s,.!?;:]+", out)) > \
                len(re.findall(r"[^\s,.!?;:]+", t0)) + 1:
            return False

        sim = self.FIX_SIM_LOOSE if loose else self.FIX_SIM
        nw = self.FIX_NEW_WORDS_LOOSE if loose else self.FIX_NEW_WORDS
        if difflib.SequenceMatcher(None, self._core(t0),
                                   self._core(out)).ratio() < sim:
            return False
        if self._new_words(t0, out) > nw:
            return False
        return True

    def fix_asr(self, text: str, lang: str, lang_names: dict,
                timeout: int = 12, ctx=None, loose: bool = False) -> str:
        ""
        if ((retired_language(lang) and lang not in getattr(self, "speech_codes", ()))
                or not self.base or self.state in ("loading", "off")):
            return text
        fam = self._family()

        ask = self._FIX_T.format(lang=self._HY_T.get(lang, lang)) + text
        cblk = self._ctx_block(ctx, self._HY_T)
        if cblk:
            ask = ("Conversation context (do not translate):\n" + cblk
                   + "\n\n" + ask)
        temp = 0.7 if fam == "hy" else 0.0

        cap = min(256, int(len(text) * 2.0) + 24)
        try:
            out = self._ask(ask, temp, timeout, family=fam, max_tokens=cap)
        except Exception:
            return text

        out = " ".join(out.split())
        return out if self.fix_ok(text, out, lang, loose) else text

    @staticmethod
    def fix_worthy(text: str, lang: str = "", prob=None) -> bool:
        ""
        t = (text or "").strip()
        if len(t) < 8:
            return False
        if lang in ("ja", "zh"):
            return True

        try:
            p = float(prob) if prob is not None else None
        except (TypeError, ValueError):
            p = None
        if p is not None and p < MT.FIX_TRUST_P:
            return True
        if len(t) < 12:
            return False
        if re.search(r"\b[a-z\u0430-\u044F][\w'\u0400-\u04FF\u00C0-\u024F]*"
                     r"[A-Z\u0410-\u042F]", t):
            return True
        words = re.findall(r"[^\s,.!?;:]+", t.lower())
        stems = [w[:4] for w in words]
        for i in range(len(words) - 1):
            if words[i] == words[i + 1]:
                return True
            if stems[i] == stems[i + 1] and len(stems[i]) >= 3:
                return True
            if i + 2 < len(words) and stems[i] == stems[i + 2] and len(stems[i]) >= 3:
                return True
        return False

    def translate_background(self, *args, interrupted, **kwargs):
        # Only the RT worker sets this. Normal requests keep the JSON API.
        handle = _background_check.set(interrupted)
        try:
            return self.translate(*args, **kwargs)
        finally:
            _background_check.reset(handle)

    def _background_stream(self, req, timeout, interrupted):
        """Close local llama.cpp's stream on preemption. Never publish partial RT."""
        end = time.monotonic() + timeout
        def check():
            if interrupted():
                raise BackgroundYield("foreground translation")
            if time.monotonic() >= end:
                raise DeadlineExceeded("background deadline")
        check()
        parts = []
        req["stream"] = True
        with requests.post(f"{self.base}/v1/chat/completions", json=req,
                           timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(chunk_size=256):
                check()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                choices = json.loads(payload).get("choices") or []
                if not choices:
                    continue
                row = choices[0]
                parts.append((row.get("delta") or {}).get("content") or "")
                if row.get("finish_reason") == "length":
                    raise DeadlineExceeded("truncated background translation")
            else:
                raise RuntimeError("incomplete background stream")
        check()
        return "".join(parts).strip()

    def _ask(self, user_text: str, temperature: float, timeout: int,
             family: str = "", max_tokens: int = 256) -> str:
        req = {"model": "qwen",
               "messages": [{"role": "user", "content": user_text}],

               "temperature": temperature, "max_tokens": max_tokens}
        if family == "hy":

            req.update({"top_p": 0.6, "top_k": 20,
                        "repetition_penalty": 1.05})
        else:

            req["chat_template_kwargs"] = {"enable_thinking": False}
        # The CPU decoder may borrow idle workers. Keep nested/overlapping
        # requests separate, including background streams and cancelled calls.
        pending = getattr(self, "_cpu_requests", None)
        if pending is not None:
            token = object()
            pending.add(token)
        try:
            interrupted = _background_check.get()
            if interrupted is not None and not self.external_url:
                return self._background_stream(req, timeout, interrupted)
            resp = requests.post(f"{self.base}/v1/chat/completions",
                                 json=req, timeout=timeout)
            resp.raise_for_status()

            self._parse_timings()
            return resp.json()["choices"][0]["message"]["content"].strip()
        finally:
            if pending is not None:
                pending.discard(token)

    def info(self) -> dict:
        if self.external_url:
            backend = "external"
        else:
            backend = {"cuda": "llama.cpp CUDA", "vulkan": "llama.cpp Vulkan"}.get(
                self.backend, "llama.cpp")

        off = self.offload_eff or {}
        lp = self.last_plan or {}
        return {"state": self.state, "note": self.note,
                "model": self.model.name if self.model else None,
                "backend": backend,
                "ctx": self.ctx, "slots": self.slots,
                "slot_ctx": lp.get("slot_ctx"),
                "threads": getattr(self, "_thr", 0),
                "layers_requested": lp.get("layers"),
                "load_mode_requested": "none" if getattr(self, "_unmapped", False) else "default",
                "offload": off,

                "timings": getattr(self, "timings", None),
                "kv_gb": round(self._kv_cache_gb(), 2),
                "free_gb_at_spawn": round(getattr(self, "_free_gb", 0.0), 2)}

    def stop(self):

        ev = getattr(self, "_stop_ev", None)
        if ev is None:
            ev = self._stop_ev = threading.Event()
        ev.set()
        self._gen = getattr(self, "_gen", 0) + 1

        p = getattr(self, "proc", None)
        if p:
            try:
                p.terminate()
                p.wait(2.0)
            except Exception:
                pass
            try:
                if p.poll() is None:
                    p.kill()
                    p.wait(2.0)
            except Exception:
                pass
        self._kill_proc()

        if getattr(self, "state", "") != "off":
            self.state = "stopped"
        rd = getattr(self, "_ready", None)
        if rd is not None:
            rd.clear()
