# -*- coding: utf-8 -*-
""
from __future__ import annotations

import hashlib
import os
import re
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from .gpu import vk_safe_env, _amd_gen
from .langlock import LOCALE, SUPPORTED, inline_identifier, plausible, script_ok
from .domainvocab import terms as domain_terms, configured_terms

_ROOT = Path(__file__).resolve().parents[1]

GGUF_NAME = "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
LID_NAME = "lang-id-voxlingua107-ecapa-F32.gguf"
SR = 16000
MIN_AUDIO = 1600
MIN_LID = 8000

TRUST_P = 0.86
INLINE_TRUST_P = 0.95

def _reject_tail(text: str) -> str:
    ""
    digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:10]
    return f"{len(text)} знаков, sha256:{digest} (текст не сохранён, .181)"

VK_ENV_ALWAYS = ("TRANSCRIBE_NO_FLASH",)

_PIN_NAME_CACHE: dict = {}

def pin_card_name() -> str:
    ""
    if "name" in _PIN_NAME_CACHE:
        return _PIN_NAME_CACHE["name"]
    nm = ""
    try:
        from . import hw as _hw
        idx = _hw.pin_index()
        if idx is not None:
            nm = (_hw.gpu_name(idx) or "").strip().lower()
    except Exception:               # noqa: BLE001
        nm = ""
    _PIN_NAME_CACHE["name"] = nm
    return nm

def card_tokens(name) -> set:
    ""
    stop = {"nvidia", "geforce", "graphics", "tm", "radeon", "amd", "intel",
            "iris", "xe", "uhd", "pro", "series", "for", "laptop", "gpu",
            "with", "max", "quantum", "drive", "the", "of", "and"}
    return {t for t in re.findall(r"[a-z0-9]+", str(name or "").lower())
            if t not in stop}

def _nums(ts: set) -> set:
    ""
    return {t for t in ts if any(c.isdigit() for c in t)}

def on_pinned_card(dev, want: str = "") -> bool:
    ""
    w = str(want or "").strip().lower() or pin_card_name()
    if not w:
        return True
    wt = card_tokens(w)
    if not wt:
        return True
    dt = card_tokens(getattr(dev, "description", "")
                     or getattr(dev, "name", ""))
    if not dt:
        return False
    pn, dn = _nums(wt), _nums(dt)
    if pn and dn:
        return pn == dn
    if pn or dn:
        return False
    return wt == dt

def normalize_want(device) -> str:
    ""
    w = str(device or "cpu").strip().lower()
    return w if w in ("cpu", "gpu", "igpu", "vulkan", "cuda") else "cpu"

_token_tap = threading.local()

class CpuProbeRead:
    """Transfer one successful language probe to the matching ordinary read."""

    def __init__(self):
        self.saved = None

    @contextmanager
    def bind(self, *, record=False):
        previous = getattr(_token_tap, "probe", None)
        _token_tap.probe = self, record
        try:
            yield
        finally:
            _token_tap.probe = previous

    def covers(self, code, size, minimum):
        if not self.saved:
            return False
        key, res = self.saved
        return (key[1] == code and key[3] == size and res.tokens
                and minimum <= decode_p(res) <= 1.)

    def match(self, model, code, vocab, pcm, record):
        # The result is materialized by the binding. Keep no audio or model
        # reference between reads. Only a matching pin gets a single attempt.
        key = (id(model), code, tuple(vocab or ()), pcm.size, hashlib.sha256(pcm).digest())
        saved, self.saved = self.saved, None
        return key, saved[1] if not record and saved and saved[0] == key else None

@contextmanager
def capture_asr_tokens(enabled):
    """Observe approved results in this thread and scope only, never a global last result."""
    target = [] if enabled else None
    previous = getattr(_token_tap, "target", None)
    _token_tap.target = target
    try:
        yield target
    finally:
        _token_tap.target = previous

def _capture_tokens(result, stable=""):
    target = getattr(_token_tap, "target", None)
    if target is not None:
        target.append((getattr(result, "tokens", None), stable))

def decode_p(res) -> float:
    ""
    toks = getattr(res, "tokens", None) or []
    ps = [float(t.p) for t in toks if any(c.isalpha() for c in (t.text or ""))]
    if not ps:
        return 1.0
    return sum(ps) / len(ps)

def vk_env(want: str, gen: str | None = None) -> dict:
    ""
    if want == "cpu":
        return {}
    out = dict(vk_safe_env(gen))
    for key in VK_ENV_ALWAYS:
        out.setdefault(key, "1")
    return out

def _polaris(dev):
    return (getattr(dev, "kind", "") == "vulkan" and
            _amd_gen(str(getattr(dev, "description", "") or getattr(dev, "name", ""))) == "polaris")

def _unsupported_cuda(dev):
    """transcribe_cpp_native_cu12 0.6.0 ships PTX and cubins from SM 75 up.

    Avoid native abort on first kernel launch. Match by PCI id, never by
    ordinal (CUDA_VISIBLE_DEVICES can remap it), or by legacy GeForce name.
    """
    if getattr(dev, "kind", "") != "cuda":
        return False
    name = getattr(dev, "description", "") or getattr(dev, "name", "")
    if re.search(r"\bGTX\s*(?:[6-9]\d{2}|10\d{2})|\bGT\s*1030", name or "", re.I):
        return True
    pci = getattr(dev, "device_id", None)
    if pci and re.fullmatch(r"[\da-fA-F]{4,8}:[\da-fA-F]{2}:[\da-fA-F]{2}\.\d", pci):
        import subprocess
        try:
            capability = subprocess.check_output(
                ["nvidia-smi", "-i", pci, "--query-gpu=compute_cap", "--format=csv,noheader"],
                timeout=2, stderr=subprocess.DEVNULL, creationflags=0x08000000 if os.name == "nt" else 0)
            return 0 < float(capability.strip()) < 7.5
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return False

def _check_speech(session, *, streaming=False):
    """Detect silent GPU failures with bundled synthetic speech, never a microphone."""
    import soundfile as sf
    pcm, rate = sf.read(str(_ROOT / "app" / "speech-check.wav"),
                        always_2d=True, dtype="float32")
    x = pcm.mean(axis=1)
    count = round(len(x) * SR / rate)
    x = np.interp(np.linspace(0., len(x)-1., count), np.arange(len(x)), x).astype("f")[:4*SR]
    if streaming:
        with session.stream(language=LOCALE["en"]) as stream:
            for i in range(0, len(x), 5120):
                stream.feed(x[i:i+5120])
            stream.finalize()
            text = stream.snapshot().text
    else:
        text = session.run(x, language=LOCALE["en"]).text
    words = set(re.findall("[a-z]+", (text or "").lower()))
    if len(words & {"laptop", "hot", "fan", "strange", "noise"}) < 3:
        raise RuntimeError("ASR device failed bundled speech check")

class _Gate:
    ""

    __slots__ = ("_r",)

    def __init__(self) -> None:
        self._r = threading.RLock()

    def __enter__(self):
        self._r.__enter__()
        return self

    def __exit__(self, *exc) -> bool:
        return self._r.__exit__(*exc)

    def locked(self) -> bool:
        locked = getattr(self._r, "locked", None)
        if locked is not None:
            return locked()
        # Older CPython RLock allows its owner to re-enter the lock.
        if getattr(self._r, "_is_owned", lambda: False)():
            return True
        if not self._r.acquire(False):
            return True
        self._r.release()
        return False

class NemotronASR:
    ""

    pinned = True
    domain_vocab = True

    def __init__(self, model_dir=None, langid_dir=None, log_fn=None,
                 device="cpu", domain_vocab=True, lid=True, threads=0, terms_by_language=None, trust=None):
        self._trust = trust

        self.log = log_fn or (lambda msg: None)
        self.model_dir = Path(model_dir or _ROOT / "models" / "asr-nemotron")
        self.langid_dir = Path(langid_dir or _ROOT / "models" / "langid")
        self.gguf_path = self.model_dir / GGUF_NAME
        self.lid_path = self.langid_dir / LID_NAME
        self._want = normalize_want(device)   # cpu|gpu|igpu|vulkan|cuda (.215)
        guard = vk_env(self._want)
        for k, v in guard.items():

            os.environ.setdefault(k, v)
        if guard:
            self.log("nemotron: страховки Vulkan " + ", ".join(
                f"{k}={os.environ.get(k)}" for k in sorted(guard)))
        self.lock = _Gate()
        self.domain_vocab = bool(domain_vocab)
        self.terms_by_language = configured_terms(terms_by_language, LOCALE)
        self.english_hints = {}
        self.dialog_languages = ()
        self.lid_enabled = bool(lid)
        try:
            self.threads = max(0, int(threads or 0))
        except (TypeError, ValueError):
            self.threads = 0

        self.cur_words: list[str] | None = None
        self.available = False
        self.device = ""
        self.device_desc = ""
        self.compute_type = ""

        self._want_req = self._want
        self.fallback_reason = ""
        self.adapter = ""
        self._lid_device = ""
        self._err = ""

        self._last_empty = ("", "", 0.0)
        self._tc = None
        self._model = None
        self._live_owner = self._live_stream = None
        self._preview_cache = None
        self._preview_model = self._preview_session = None
        self.preview_shared = False
        self.cpu_hybrid = False
        self.cpu_opening_stream = False
        self.cpu_pressure = None
        self.cpu_preview_after = 0.
        self._stream_checked = None
        self._preview_lock = self.lock
        self._sess = None
        self._lid_model = None
        self._lid_sess = None

        self._dev_obj = None

        try:
            import transcribe_cpp as tc
            self._tc = tc
        except Exception as e:
            self._err = f"transcribe_cpp недоступен: {e}"
            self.log(f"nemotron: {self._err} — движок выключен")
            return
        if not self.gguf_path.is_file():
            self._err = f"нет весов {self.gguf_path.name}"
            self.log(f"nemotron: {self._err} — движок выключен")
            return
        self.available = True

    def _pick(self, want: str):
        ""
        tc = self._tc
        devs = [d for d in tc.backends() if not _unsupported_cuda(d)]
        if want != "cpu":
            if want in ("cuda", "vulkan"):
                pool = [d for d in devs if d.kind == want]
            else:
                pool = [d for d in devs if d.kind in ("cuda", "vulkan")]
                pool.sort(key=lambda d: 0 if d.kind == "cuda" else 1)
            if want != "igpu":

                pool = [d for d in pool if on_pinned_card(d)]
            if want == "igpu":
                for d in pool:
                    if d.device_type == "igpu":
                        return d
            else:
                for d in pool:
                    if d.device_type != "igpu":
                        return d
        for d in devs:
            if d.device_type == "cpu":
                return d
        return None

    def _device_chain(self) -> list:
        ""
        tc = self._tc
        try:
            devs = list(tc.backends())
        except Exception:
            return []
        w = self._want
        if w == "cpu":

            return [d for d in devs if d.device_type == "cpu"]

        def key(d):
            if w == "igpu":
                if d.kind in ("cuda", "vulkan") and d.device_type == "igpu":
                    return (0, 0)
                if d.device_type == "cpu":
                    return (2, 0)
                return (1, 0)
            if w in ("cuda", "vulkan"):
                kr = (0 if d.kind == w
                      else 1 if d.kind in ("cuda", "vulkan") else 3)
            else:
                kr = (0 if d.kind == "cuda"
                      else 1 if d.kind == "vulkan" else 3)
            dt = 0 if d.device_type != "igpu" else 1
            cpu_last = 0 if d.device_type == "cpu" else 1
            return (kr, dt, cpu_last)

        devs = [d for d in devs if d.device_type == "cpu"
                or (d.device_type == "igpu" and w == "igpu")
                or (d.device_type != "igpu" and on_pinned_card(d))]
        compatible = [d for d in devs if not _unsupported_cuda(d)]
        if len(compatible) < len(devs) and hasattr(self, "log"):
            self.log("nemotron: ASR CUDA requires SM 7.5+, skipping legacy CUDA device")
        return sorted(compatible, key=key)

    def _ensure(self) -> bool:
        ""
        if self._sess is not None:
            return True
        tc = self._tc
        chain = self._device_chain()

        _pn = pin_card_name()
        if _pn and self._want in ("gpu", "cuda", "vulkan"):
            if any(d.kind in ("cuda", "vulkan") for d in chain):
                self.log(f"nemotron: карта закреплена — «{_pn}»")
            else:
                self.log(f"nemotron: закреплённая карта «{_pn}» не найдена "
                         f"в списке ggml — распознаватель на процессоре, "
                         f"чужая карта не берётся")
        for idx, dev in enumerate(chain):
            model = sess = None
            try:
                if getattr(self, "_trust", None):
                    self._trust.verify("asr_nemotron", self.gguf_path)
                model = tc.Model(self.gguf_path, device=dev)

                try:
                    sess = (model.session(n_threads=self.threads)
                            if self.threads > 0 else model.session())
                except TypeError:
                    sess = model.session()
                if _polaris(dev):
                    _check_speech(sess)
                    self.log("nemotron: Polaris Vulkan speech check passed")
            except Exception as e:

                for obj in (sess, model):
                    try:
                        if obj is not None:
                            obj.close()
                    except Exception:
                        pass
                self._err = f"загрузка модели на {dev.kind}: {e}"
                self.log(f"nemotron: {self._err}"
                         + ("" if idx == len(chain) - 1 else " — пробую следующее устройство"))
                continue
            self._model, self._sess = model, sess
            self.device = dev.kind

            self._dev_obj = dev
            self.device_desc = str(dev.description or dev.name or "").strip()
            self.compute_type = f"{self.gguf_path.stem.split('-')[-1]}/{dev.kind}"
            self._want = dev.kind
            self.adapter = self.device_desc

            req = self._want_req
            if req == "gpu":
                self.fallback_reason = (
                    "" if dev.kind in ("cuda", "vulkan")
                    else "запрошена видеокарта, фактически процессор")
            elif req == "igpu":
                self.fallback_reason = (
                    "" if dev.device_type == "igpu"
                    else f"запрошена встроенная графика, фактически {dev.kind}")
            elif req == dev.kind:
                self.fallback_reason = ""
            else:
                self.fallback_reason = f"запрошено {req}, фактически {dev.kind}"
            self.log(f"nemotron: {self._model.arch} {self._model.variant} "
                     f"на {self.device} ({self.device_desc})")
            return True
        if not chain and self._want == "cpu":

            self._err = ("процессорный бэкенд недоступен: в списке нет "
                         "CPU-устройства — распознаватель выключен "
                         "(состояние восстановимое)")
        self.available = False
        return False

    def _ensure_lid(self) -> bool:

        if not getattr(self, "lid_enabled", True):
            return False
        ""
        if self._lid_sess is not None:
            return True
        tc = self._tc
        if not self.lid_path.is_file():
            self.log("nemotron: нет весов langid — авто-детект выключен")
            return False
        try:
            pool = list(tc.backends())
        except Exception:
            pool = []
        attempts = []

        if self._dev_obj is not None and pool and not _polaris(self._dev_obj):
            for d in pool:
                if d is self._dev_obj:
                    attempts.append(d)
                    break
            else:
                for d in pool:
                    if (d.kind == self._dev_obj.kind
                            and str(getattr(d, "description", "") or "")
                            == str(getattr(self._dev_obj, "description",
                                                 "") or "")):
                        attempts.append(d)
                        break

        if self._dev_obj is None or self._dev_obj.kind != "cpu":
            for d in pool:
                if d.device_type == "cpu":
                    attempts.append(d)
                    break
        for dev in attempts:
            model = None
            try:
                if getattr(self, "_trust", None):
                    self._trust.verify("langid", self.lid_path)
                model = tc.Model(self.lid_path, device=dev)
                sess = model.langid_session()
            except Exception as e:
                try:
                    if model is not None:
                        model.close()
                except Exception:
                    pass
                self._lid_device = ""
                self.log(f"nemotron: загрузка langid на {dev.kind} не "
                         f"удалась ({e}) — пробую следующее")
                continue
            self._lid_model, self._lid_sess = model, sess
            self._lid_device = dev.kind
            return True
        return False

    def warm(self) -> bool:
        ""
        with self.lock:
            ok = self._ensure()
            if ok:
                self._ensure_lid()
            return ok

    @staticmethod
    def _pcm(audio) -> np.ndarray:
        ""
        x = np.asarray(audio)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return np.ascontiguousarray(x, dtype=np.float32)

    def _preview_free_mib(self):
        """Refresh this exact adapter. A different GPU's budget is unusable."""
        dev = getattr(self, "_dev_obj", None)
        if dev is not None:
            for d in self._tc.backends():
                if (d.kind == dev.kind and d.name == dev.name
                        and d.device_id == dev.device_id and d.description == dev.description):
                    if d.memory_free and d.memory_total:
                        return min(d.memory_free, d.memory_total) // (1024 * 1024)
        pci = getattr(dev, "device_id", None)
        if self.device != "cuda" or not pci:
            return 0
        import subprocess
        args = ["nvidia-smi", "-i", pci, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        return int(subprocess.check_output(args, timeout=2, stderr=subprocess.DEVNULL,
                                           creationflags=0x08000000 if os.name == "nt" else 0).strip())

    def prepare_shared_preview(self):
        """Stream on the main session only between ordinary reads."""
        if self._preview_session is not None or not self.available:
            return
        with self.lock:
            if self._stream_checked is None:
                try:
                    _check_speech(self._sess, streaming=True)
                    self._stream_checked = True
                except Exception as exc:
                    self._stream_checked = False
                    self.log(f"ASR preview disabled: {type(exc).__name__}")
            self.preview_shared = self._stream_checked
            if self.preview_shared:
                self.log(f"ASR preview: shared {self.device} session")

    def prepare_preview(self):
        """Optional independent GPU lease. Called before starting capture."""
        if self.device not in ("cuda", "vulkan") or not self.available or self._preview_session is not None:
            return
        model = session = None
        try:
            dev = getattr(self, "_dev_obj", None)
            if _polaris(dev) or getattr(dev, "device_type", "") == "igpu":
                return
            free = self._preview_free_mib()
            from .hw import TWIN_GATE_GB
            if free < int(TWIN_GATE_GB[self.device] * 1024):
                self.log(f"ASR preview single: {free} MiB free")
                return
            with self.lock:
                if not self.available or self._preview_session is not None:
                    return
                if getattr(self, "_trust", None):
                    self._trust.verify("asr_nemotron", self.gguf_path)
                model = self._tc.Model(self.gguf_path, device=self._dev_obj)
                session = model.session(n_threads=self.threads) if self.threads else model.session()
                if self.device == "vulkan":
                    _check_speech(session, streaming=True)
                else:
                    with session.stream(language=LOCALE["ru"]) as st:
                        st.feed(np.zeros(20480, "f"))
                        st.finalize()
                self._preview_model, self._preview_session = model, session
                self.preview_shared = False
                self._preview_lock = _Gate()
                model = session = None
                self.log(f"ASR preview: dedicated {self.device.upper()} model")
        except Exception as exc:
            self.log(f"ASR preview shared: {type(exc).__name__}")
        finally:
            for obj in (session, model):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

    def cancel_preview(self, owner=None):
        """One model-wide lease. A normal decode always has priority."""
        with getattr(self, "_preview_lock", self.lock):
            if owner is not None and owner is not getattr(self, "_live_owner", None):
                return
            st = getattr(self, "_live_stream", None)
            self._live_stream = self._live_owner = None
            self._preview_cache = None
            self._draft_prefix = ("", -1)
            self._draft_stable = ""
            if st is not None:
                st.reset()

    def _stable_draft(self, result, committed, update):
        """Recover a stalled draft only across distinct decoder revisions."""
        full = result.text.strip()
        def complete(prefix):
            i = len(prefix)
            return full.startswith(prefix) and not (0 < i < len(full) and re.fullmatch(
                r"[a-zа-яё0-9]{2}", full[i-1:i+1], re.I))

        stable = getattr(self, "_draft_stable", "")
        if stable.startswith(committed) and complete(stable):
            committed = stable
        else:
            self._draft_stable = ""
        mark = getattr(update, "audio_committed_ms", 0)
        revision = getattr(update, "revision", None)
        if not isinstance(mark, int) or not isinstance(revision, int) or mark < 160:
            return committed
        old, prev_rev = getattr(self, "_draft_prefix", ("", -1))
        if revision <= prev_rev:
            return committed
        parts = []
        for token in result.tokens or ():
            end = getattr(token, "t1_ms", -1)
            if end is None or end <= 0 or end > mark - 160:
                break
            parts.append(token.text or "")
        current = "".join(parts).strip()
        if not full.startswith(current):
            # Word pieces can have two spaces at a sentence join, whereas
            # snapshot.text normalizes them. Never change the published text.
            current = " ".join(current.split())
        if not full.startswith(current):
            current = ""
        if not complete(current):
            current = re.sub(r"[a-zа-яё0-9]+$", "", current, flags=re.I).rstrip()
        self._draft_prefix = (current, revision)
        if (len(old) > len(committed) and current.startswith(old)
                and old.startswith(committed) and complete(old)):
            self._draft_stable = old
            return old
        return committed

    def _script_match(self, text, code, confidence):
        if script_ok(text, code):
            return True
        return (code in getattr(self, "dialog_languages", ())
                and INLINE_TRUST_P <= confidence <= 1. and inline_identifier(text, code))

    def preview(self, owner, pcm, code, *, start=False, final=False):
        """Return None on preemption, otherwise (text, confidence, stable prefix)."""
        with self._preview_lock:
            if not self.available or code not in LOCALE:
                return None
            try:
                if start and self._live_stream is None:
                    self._preview_cache = None
                    self._live_stream = (self._preview_session or self._sess).stream(
                        language=LOCALE[code])
                    self._live_owner = owner
                if self._live_owner is not owner:
                    return None
                st = self._live_stream
                update = None
                for i in range(0, len(pcm), 5120):
                    update = st.feed(self._pcm(pcm[i:i+5120]))
                # A snapshot copies every token through the native API. Audio
                # still advances on every feed. Reuse only one validated draft
                # on an unchanged single packet in the same stream lease.
                revision = getattr(update, "revision", None)
                cached = self._preview_cache
                if (not final and cached is not None and len(pcm) <= 5120
                        and type(revision) is int and cached[:2] == (code, revision)
                        and getattr(update, "result_changed", None) is False
                        and getattr(update, "committed_changed", None) is False
                        and getattr(update, "tentative_changed", None) is False):
                    return cached[2]
                self._preview_cache = None
                if final:
                    st.finalize()
                result = st.snapshot()
                text = (result.text or "").strip()
                if not text:
                    return "", 0., ""
                score = decode_p(result)
                if (not any(any(c.isalpha() for c in (t.text or ""))
                            for t in (result.tokens or ()))
                        or not TRUST_P <= score <= 1.
                        or not self._script_match(text, code, score) or not plausible(text, code)):
                    return "", 0., ""
                stable = "" if final else self._stable_draft(
                    result, st.text().committed.strip(), update)
                draft = text, score, stable
                if final and cached and cached[0] == code and cached[2][2]:
                    _capture_tokens(result, cached[2][2])
                elif not final and stable and getattr(self, "cpu_hybrid", False):
                    _capture_tokens(result, stable)
                if not final and type(revision) is int and revision > 0:
                    self._preview_cache = code, revision, draft
                return draft
            except Exception as exc:
                self.log(f"native preview unavailable: {type(exc).__name__}")
                self.cancel_preview(owner)
                return None
            finally:
                if final:
                    self.cancel_preview(owner)

    def _fit_cpu_session(self):
        """Resize only between independent CPU runs, under the ASR lock.

        transcribe-cpp binds n_threads to the session, not to run(). Keep the
        weights resident and replace only the scratch context on a budget change.
        """
        select = getattr(self, "_cpu_threads", None)
        if (not select or self.device != "cpu" or getattr(self, "_preview_session", None)
                or getattr(self, "_live_stream", None)):
            return
        try:
            threads = select()
            cap = getattr(getattr(self, "cpu_pressure", None), "limit", 0)
            if cap:
                threads = min(threads, cap)
            if threads == getattr(self, "_session_threads", self.threads):
                return
            new = self._model.session(n_threads=threads)
            if new is None or new is self._sess:
                self._cpu_threads = None
                return
        except Exception:
            # Older runtimes can ignore or reject explicit thread counts.
            self._cpu_threads = None
            return
        old, self._sess = self._sess, new
        self._session_threads = threads
        try:
            old.close()
        except Exception:
            pass

    def transcribe(self, audio, language: str | None = None):
        ""
        if not self.available:
            return None
        x = self._pcm(audio)
        if x.size < MIN_AUDIO:
            return self._mark_empty("no_audio", language, 0.0, None)
        with self.lock:
            if getattr(self, "_preview_session", None) is None:
                self.cancel_preview()
            if not self._ensure():
                return None
            code = str(language).strip().lower() if language else ""
            if code:
                if code not in LOCALE:
                    self.log(f"nemotron: язык «{code}» не в списке — молчим")
                    return self._mark_empty("no_lang", code, 0.0, None)
            else:

                code, _p = self.detect(x, None)
                if not code:
                    self.log("nemotron: язык не определён — молчим")
                    return self._mark_empty("no_lang", "", 0.0, None)
            try:

                terms = ()
                if self.domain_vocab and language and code in getattr(self, "dialog_languages", ()):
                    hints = getattr(self, "english_hints", {})
                    terms = (*getattr(self, "terms_by_language", {}).get(code, ()),
                             *hints.get(code, hints.get("en", ())))
                if terms:
                    vocab = domain_terms(code, [*(self.cur_words or ()), *terms])
                else:
                    vocab = (domain_terms(code, self.cur_words)
                             if self.domain_vocab else None)
                scope = getattr(_token_tap, "probe", None)
                res = key = None
                if scope and language and self.device == "cpu":
                    probe, record = scope
                    key, res = probe.match(self._model, code, vocab, x, record)
                if res is None:
                    # Resize and yield fast cores only for actual native work.
                    self._fit_cpu_session()
                    with getattr(self, "_cpu_overlap", nullcontext)():
                        res = self._sess.run(x, language=LOCALE[code],
                                             vocabulary=vocab)
                text = (res.text or "").strip()
                conf = decode_p(res) if text else 0.0
            except Exception as e:
                self._err = f"сбой распознавания: {e}"
                self.log(f"nemotron: {self._err}")
                return None
            if not text:

                return self._mark_empty("no_speech", code, 0.0, code)
            if not ((self._script_match(text, code, conf) if language else script_ok(text, code))
                    and plausible(text, code)):
                # A short opening may be mostly a product name. Keep it rejected,
                # but let the paired channel retry with more speech before skipping.
                if (language and TRUST_P <= conf <= 1.
                        and getattr(self, "hybrid_enabled", False)
                        and self.device in ("cuda", "vulkan")
                        and code in getattr(self, "dialog_languages", ())
                        and (inline_identifier(text, code) or inline_identifier(text, code, partial=True))
                        and plausible(text, code)):
                    return self._mark_empty("conf_low", code, conf, code)
                self.log(f"nemotron: пин {code} — текст не прошёл гейт: "
                         f"{_reject_tail(text)}")
                return self._mark_empty("script_veto", code, conf, code)
            if conf < TRUST_P:

                self.log(f"nemotron: пин {code} — уверенность декодера "
                         f"{conf:.2f} ниже {TRUST_P} — текст выброшен: "
                         f"{_reject_tail(text)}")
                return self._mark_empty("conf_low", code, conf, code)
            if key is not None and record and .90 <= conf <= 1.:
                probe.saved = (key, res)
            self._last_empty = ("", code, float(conf))
            _capture_tokens(res)
            return text, code, conf

    def _mark_empty(self, code, language, conf_raw, iso=None):
        ""
        self._last_empty = (str(code), str(language or ""),
                            float(conf_raw or 0.0))
        return "", iso, 0.0

    def empty_reason(self):
        ""
        try:
            return tuple(self._last_empty)
        except Exception:                       # noqa: BLE001
            return ("", "", 0.0)

    def reset_empty(self):
        ""
        self._last_empty = ("", "", 0.0)

    def detect(self, audio, allowed=None):
        ""
        if not self.available:
            return "", 0.0
        x = self._pcm(audio)
        if x.size < MIN_LID:
            return "", 0.0
        with self.lock:
            if not self._ensure_lid():
                return "", 0.0
            return self._detect_locked(x, allowed)

    def detect_topk(self, audio, allowed=None, k: int = 3):
        ""
        if not self.available:
            return []
        x = self._pcm(audio)
        if x.size < MIN_LID:
            return []
        with self.lock:
            if not self._ensure_lid():
                return []
            return self._detect_cands(x, allowed)[:max(1, k)]

    def _detect_cands(self, x: np.ndarray, allowed) -> list[tuple[str, float]]:
        ""
        codes = [c for c in (allowed or SUPPORTED) if isinstance(c, str) and c in LOCALE]
        codes = [c for c in dict.fromkeys(codes)
                 if self._lid_model.langid_label_index(c) is not None]
        if not codes:
            return []
        try:
            res = self._lid_sess.run(x, allowed=codes)
        except Exception as e:
            self.log(f"nemotron: детект не удался ({e})")
            return []
        out = []
        for c in (res.candidates or []):
            if c.code in codes:
                out.append((c.code, float(c.p)))
        return out

    def _detect_locked(self, x: np.ndarray, allowed) -> tuple[str, float]:
        ""
        cands = self._detect_cands(x, allowed)
        return cands[0] if cands else ("", 0.0)

    def offline_ok(self, text: str, code: str) -> bool:
        ""
        return script_ok(text or "", code) and plausible(text or "", code)

    def release_preview(self):
        """Release only the optional second session between conversations."""
        with self.lock, getattr(self, "_preview_lock", self.lock):
            self.cancel_preview()
            for obj in (getattr(self, "_preview_session", None),
                        getattr(self, "_preview_model", None)):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
            self._preview_session = self._preview_model = None
            self._preview_lock = self.lock
            self.preview_shared = False
            self.cpu_hybrid = False
            self.cpu_opening_stream = False
            self.cpu_pressure = None
            self._stream_checked = None

    def shutdown(self):
        ""
        with self.lock:
            self.available = False
            self.release_preview()
        for sess in (self._sess, self._lid_sess, getattr(self, "_cpu_counter", None)):
            try:
                if sess is not None:
                    sess.close()
            except Exception:
                pass
        for model in (self._model, self._lid_model):
            try:
                if model is not None:
                    model.close()
            except Exception:
                pass
        self._sess = self._lid_sess = self._model = self._lid_model = None
        self._cpu_threads = self._cpu_counter = None
        self._cpu_overlap = nullcontext
        self.available = False

    def stop(self):
        self.shutdown()
