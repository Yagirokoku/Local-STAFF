# -*- coding: utf-8 -*-
""
from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from typing import NamedTuple

import numpy as np

from app.audio_core import core as _audio_rs
import sounddevice as sd

from app import win_endpoints

SR = 16000
BLOCK = 512
RAW_BLOCKS = 64
GRID_CAP = 96000

HOST_PREF = {"Windows WASAPI": 0, "Windows WDM-KS": 1, "ASIO": 2,
             "Windows DirectSound": 3, "MME": 4}
_OPEN_TRIES = 2
_OPEN_DELAY = 1.2

def _wasapi_raw(device):
    """Best effort per stream. A successful open does not certify firmware DSP."""
    if os.environ.get("LOCALSTAFF_WASAPI_RAW", "1") == "0":
        return None
    try:
        dev = sd.query_devices(int(device))
        if _hostapi_names().get(dev["hostapi"]) != "Windows WASAPI":
            return None
        # sounddevice 0.5.x exposes this PortAudio option only via CFFI.
        settings = sd.WasapiSettings()
        settings._streaminfo.streamOption = sd._lib.eStreamOptionRaw
        return settings
    except Exception:
        return None

def _norm(name) -> str:
    ""
    return str(name or "").strip().lower()

_VIRTUAL_WORDS = ("переназнач", "input redirector", "リダイレクト",
                  "primary sound capture", "первичный драйвер",
                  "secondary sound capture", "вторичный драйвер",
                  "sound mapper", "stereo mix", "микшер",
                  "what u hear", "what you hear", "loopback",

                  "キャプチャ ドライバ", "キャプチャドライバ",
                  "サウンド キャプチャ", "サウンドキャプチャ",
                  "サウンド マッパー", "サウンドマッパー", "マッパー",
                  "ステレオ ミキサー", "ステレオ ミックス",
                  "ラウンド キャプチャ", "ラウンドキャプチャ")

def _virtual_input(name) -> bool:
    ""
    s = _norm(name)
    return any(w in s for w in _VIRTUAL_WORDS)

def _core(name) -> str:
    ""
    s = str(name or "")
    lo = s.rfind("(")
    hi = s.rfind(")")
    if lo >= 0 and hi > lo:
        s = s[lo + 1:hi]
    return _norm(s)

def _port_split(core: str) -> tuple[str, str]:
    ""
    k = 0
    while k < len(core) and core[k].isdigit():
        k += 1
    if k == 0:
        return "", core
    rest = core[k:]
    if rest[:1] in ("-", "\u2013"):
        return core[:k], rest[1:].lstrip()
    return "", core

_endpoint_lock = threading.RLock()
_endpoint_cache = None

def _endpoint_table(devices, hosts):
    """Build once per PortAudio enumeration. False marks an ambiguous alias."""
    global _endpoint_cache
    with _endpoint_lock:
        if _endpoint_cache is not None and _endpoint_cache[0] is sd:
            return _endpoint_cache[1]
        verified = win_endpoints.read(sd, devices, hosts)
        keys = dict(verified)
        names, counts = {}, {}
        for i, dev in enumerate(devices):
            if not dev.get("max_input_channels") or _virtual_input(dev.get("name")):
                continue
            base = _core(dev.get("name"))
            group = (base, dev.get("hostapi"))
            counts[group] = counts.get(group, 0) + 1
            if i in verified:
                names.setdefault(base, set()).add(verified[i])
        for i, dev in enumerate(devices):
            if i in verified or not dev.get("max_input_channels") or _virtual_input(dev.get("name")):
                continue
            base = _core(dev.get("name"))
            candidates = names.get(base, set())
            if candidates:
                # DS/KS expose no reliable endpoint handle here. A unique
                # name may be a fallback, a twin must never be guessed.
                ambiguous = any(n > 1 for (label, _), n in counts.items() if label == base)
                keys[i] = (next(iter(candidates)) if len(candidates) == 1 and not ambiguous
                           else False)
        result = keys, verified
        _endpoint_cache = (sd, result)
        return result

def _input_snapshot():
    with _endpoint_lock:
        devices = sd.query_devices()
        hosts = _hostapi_names()
        return devices, hosts, _endpoint_table(devices, hosts)

def endpoint_key(index):
    """Opaque UI key. None means legacy device, False means unsafe alias."""
    try:
        return _input_snapshot()[2][0].get(resolve_index(index))
    except Exception:
        return None

def endpoint_matches(index, expected):
    if expected == "missing":
        return False
    if expected is None:
        return True  # Legacy clients specify only a PortAudio index.
    return index is not None and endpoint_key(index) == expected

def _group_inputs(skip_virtual: bool = True):
    ""

    try:
        devices, hosts, (keys, verified) = _input_snapshot()
    except Exception:
        return {}, {}
    groups: dict[str | tuple, dict[int, list[int]]] = {}
    pos: dict[int, tuple[str | tuple, int, int]] = {}
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) <= 0:
            continue
        name = str(d.get("name") or "")
        if skip_virtual and _virtual_input(name):
            continue
        hi = d.get("hostapi")
        rank = HOST_PREF.get(hosts.get(int(hi) if hi is not None else -1), 5)
        token = keys.get(i)
        if token is False:
            continue
        if token and i not in verified:
            rank += 10
        key = ("endpoint", token) if token else _core(name)
        bucket = groups.setdefault(key, {}).setdefault(rank, [])
        pos[i] = (key, rank, 0 if token else len(bucket))
        bucket.append(i)
    return groups, pos

def _best_variants(groups, core) -> list[int]:
    ""
    buckets = groups.get(core) or {}
    if not buckets:
        return []
    order = sorted(buckets.items(), key=lambda kv: int(kv[0]))
    if isinstance(core, tuple):
        return [order[0][1][0]]
    out: list[int] = []
    for p in range(max(len(idxs) for idxs in buckets.values())):
        for _rank, idxs in order:
            if p < len(idxs) and idxs[p] not in out:
                out.append(int(idxs[p]))
                break
    return out

def open_candidates(native, ch: int) -> list[tuple[int, str, int]]:
    ""
    ch = max(1, int(ch or 1))
    out: list[tuple[int, str, int]] = [(SR, "float32", 1)]
    if native and native != SR:
        out.append((native, "float32", 1))
    if ch > 1:
        out.append((native or SR, "float32", ch))
    out.append((SR, "int16", 1))
    if native and native != SR:
        out.append((native, "int16", 1))
    if ch > 1:
        out.append((native or SR, "int16", ch))
    return out

def _hostapi_names() -> dict[int, str]:
    ""
    try:
        return {i: str(h.get("name") or "")
                for i, h in enumerate(sd.query_hostapis())}
    except Exception:
        return {}

def _dev_name(i) -> str:
    try:
        return str(sd.query_devices(int(i)).get("name") or "")
    except Exception:
        return ""

_CONSENT = (r"SOFTWARE\Microsoft\Windows\CurrentVersion"
            r"\CapabilityAccessManager\ConsentStore")
_ACCESS_KEYS = (
    (_CONSENT + r"\microphone", "allow", "глобальный доступ к микрофону"),
    (_CONSENT + r"\microphone\NonPackaged", "desktop",
     "доступ для приложений рабочего стола"),
)

def mic_access() -> dict:
    ""
    out = {"allow": None, "desktop": None, "text": ""}
    if os.name != "nt":
        return out
    try:
        import winreg
    except Exception:
        return out
    parts = []
    for key, field, label in _ACCESS_KEYS:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                val = str(winreg.QueryValueEx(k, "Value")[0])
        except OSError:
            continue
        out[field] = val.lower() == "allow"
        parts.append(f"{label} {val}")
    out["text"] = ", ".join(parts)
    return out

def mic_access_note() -> str:
    ""
    acc = mic_access()
    if acc["allow"] is False:
        return ("Windows запретила доступ к микрофону: Параметры → "
                "Конфиденциальность и безопасность → Микрофон")
    if acc["desktop"] is False:
        return ("у приложений рабочего стола доступ к микрофону выключен: "
                "Параметры → Конфиденциальность и безопасность → Микрофон")
    return ""

def device_label(i) -> str:
    ""
    if i is None:
        return ""
    try:
        d = sd.query_devices(int(i))
    except Exception:
        return ""
    hi = d.get("hostapi")
    host = _hostapi_names().get(int(hi) if hi is not None else -1, "")
    sr = int(d.get("default_samplerate") or 0)
    return " \u00b7 ".join(x for x in (str(d.get("name") or ""), host,
                                f"{sr / 1000:g} kHz" if sr else "") if x)

def pick_device(sel=None):
    ""
    groups, pos = _group_inputs()
    rows = [(c, _best_variants(groups, c)) for c in groups]
    try:
        d0 = sd.default.device[0]
    except Exception:
        d0 = None
    if sel is None or str(sel).strip() in ("", "default", "-1"):
        if d0 is not None and endpoint_key(d0) is False:
            return None
        if d0 is not None and int(d0) in pos:
            core, _, ordinal = pos[int(d0)]
            return int(_best_variants(groups, core)[ordinal])
        want = _core(_dev_name(d0)) if d0 is not None else ""
        for core, best in rows:
            if core == want and best:
                return int(best[0])
        return None
    try:
        i = int(sel)
    except (TypeError, ValueError):
        want = _norm(sel)
        for _core_name, best in rows:
            if best and _norm(_dev_name(best[0])) == want:
                return int(best[0])
        for _core_name, best in rows:
            if best and want and want in _norm(_dev_name(best[0])):
                return int(best[0])

        try:
            for j, dd in enumerate(sd.query_devices()):
                if _norm(dd.get("name")) == want:
                    return int(j)
        except Exception:
            pass
        return None
    if i < 0:
        return pick_device(None)
    at = pos.get(i)
    if at is None:
        return None if endpoint_key(i) is False else i
    core, _rank, k = at
    best = _best_variants(groups, core)
    return int(best[min(k, len(best) - 1)]) if best else i

SILENCE_S = 3.0
ZERO_S = 6.0
SILENT_PEAK = 1e-4

_registry: dict[str, "_Capture"] = {}
_reg_lock = threading.Lock()

_probes: list = []

def _read_wav(path: str) -> tuple[np.ndarray, int]:
    ""
    import soundfile as sf
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    return np.clip(x.mean(axis=1), -1.0, 1.0), int(sr)

def _lowpass(sr: float, cutoff: float = 7400.0, n: int = 63) -> np.ndarray:
    ""
    fc = min(cutoff, sr * 0.45) / sr
    k = np.arange(n) - (n - 1) / 2.0
    h = np.empty(n, dtype=np.float64)
    nz = k != 0
    h[nz] = np.sin(2 * np.pi * fc * k[nz]) / (np.pi * k[nz])
    h[~nz] = 2 * fc
    h *= np.kaiser(n, 6.0)
    return (h / h.sum()).astype(np.float32)

_TAPS: dict[int, np.ndarray] = {}

class _Resampler:
    ""
    def __init__(self, in_sr: int):
        self.in_sr = int(in_sr)
        self.step = self.in_sr / SR
        self.taps = _TAPS.setdefault(self.in_sr, _lowpass(self.in_sr))
        self.n = len(self.taps)
        self._tail = np.zeros(self.n - 1, dtype=np.float32)
        self._y = np.zeros(0, dtype=np.float32)

        self._y0 = -((self.n - 1) // 2)
        self._pos = 0.0
        self._next = 0

    def feed(self, x: np.ndarray) -> np.ndarray:
        ""
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        in0 = self._next
        self._next += x.size
        z = np.concatenate((self._tail, x))
        self._tail = z[-(self.n - 1):].copy()
        y = np.convolve(z, self.taps, "valid")
        self._y = np.concatenate((self._y, y))

        last = self._y0 + self._y.size - 2
        k = int((last - self._pos) // self.step) + 1
        if k <= 0:
            return np.zeros(0, dtype=np.float32)
        idx = (self._pos - self._y0) + self.step * np.arange(k, dtype=np.float64)
        lo = np.floor(idx).astype(np.int64)
        fr = (idx - lo).astype(np.float32)
        out = self._y[lo] * (1.0 - fr) + self._y[lo + 1] * fr
        self._pos += self.step * k
        cut = int(lo[0])
        if cut > 0:
            self._y = self._y[cut:].copy()
            self._y0 += cut
        return out

class CaptureTime(NamedTuple):
    end: float              # end of this exact 512-sample interval, monotonic seconds
    adc: bool
    gap: int                # estimated missing 16 kHz blocks, at least one on loss

def timed_input(callback):
    """Opt in to capture metadata. Legacy meters and replay use plain PCM."""
    callback._timed_input = True
    return callback

class _InputClock:
    """Convert a single stream's ADC clock to monotonic seconds.

    Anchor using the age of the first sample at the callback. Never compare
    absolute driver clocks. Preserve sample cadence through callback jitter.
    """
    def __init__(self):
        self._clock = _audio_rs.InputClock() if _audio_rs else None
        self.end = self.adc_end = self.host = None
        self.late = 0
        self.last_late = 0.
        self.offset = None
        self.last_adc = self.epoch_offset = None

    def advance(self, info, now, duration, overflow=False):
        if self._clock is not None:
            try:
                times = (float(info.inputBufferAdcTime), float(info.currentTime))
            except (AttributeError, TypeError, ValueError, OverflowError):
                times = None
            return CaptureTime(*self._clock.advance(now, duration, overflow, BLOCK / SR, times))
        adc = None
        try:
            first, current = float(info.inputBufferAdcTime), float(info.currentTime)
            age = current - first
            if (math.isfinite(first) and first > 0 and 0 <= age < 2.
                    and (self.host is None or current >= self.host)
                    and (self.last_adc is None or first > self.last_adc)
                    and (self.epoch_offset is None or abs(now-current-self.epoch_offset) < .15)):
                adc = first
                self.host = current
                self.last_adc = first
                if self.epoch_offset is None:
                    self.epoch_offset = now - current
            elif current < (self.host or 0.) or (self.epoch_offset is not None
                                                  and abs(now-current-self.epoch_offset) >= .15):
                self.host = self.last_adc = self.epoch_offset = None
        except (AttributeError, TypeError, ValueError, OverflowError):
            pass
        expected = now if self.end is None else self.end + duration
        delta = adc - self.adc_end if adc is not None and self.adc_end is not None else None
        if delta is not None and (delta < -.5 * duration or delta > 2.):
            adc = None  # reset, frozen or unusable driver clock
        self.adc_end = None if adc is None else adc + duration
        if adc is not None:
            # Some shared-mode hosts report an age smaller than a buffer.
            # Preserve the relative ADC interval even in that case.
            if self.offset is None:
                self.offset = now - current - max(0., duration - age)
            target = adc + duration + self.offset
        else:
            self.offset = None
            target = now
        late = target - expected
        # A delayed callback may be followed immediately by queued blocks.
        # Only a driver xrun is conclusive on its own.
        # During a backlog drain the offset falls by about a block per call.
        catching_up = self.last_late - late > duration * .55
        self.late = self.late + 1 if late > max(.022, .7 * duration) and not catching_up else 0
        self.last_late = late
        gap = 0
        if self.end is None:
            end = target
        elif overflow or self.late >= 5:
            gap = max(1, round(max(0., late) * SR / BLOCK))
            end = max(expected, target)
            self.late = 0
        else:
            # ADC timestamps have millisecond jitter on Windows. Track slow
            # drift without feeding that jitter to the acoustic aligner.
            error = late if adc is not None else min(0., late) + max(0., late - .010)
            end = expected + max(-.00001, min(.00001, .01 * error))
        self.end = end
        return CaptureTime(end, adc is not None, gap)

class _Mono:
    """Preserve coherent stereo. Avoid halving a one-sided line input or
    cancelling an inverted channel. Hold the selected channel across silence."""
    def __init__(self):
        self.channel = None

    def mix(self, x):
        if x.ndim == 1 or x.shape[1] == 1:
            return x.reshape(-1)
        power = np.mean(x * x, axis=0)
        best = int(np.argmax(power))
        if power[best] < 1e-12:
            return x[:, self.channel if self.channel is not None else best]
        mean = x.mean(axis=1)
        if (np.min(power) < .01 * power[best] or
                np.mean(mean * mean) < .12 * power[best]):
            if self.channel is None or power[self.channel] < .04 * power[best]:
                self.channel = best
        elif self.channel is not None and power[self.channel] < .04 * power[best]:
            self.channel = best
        return mean if self.channel is None else x[:, self.channel]

class CaptureGate:
    ""

    def __init__(self, n: int, timeout: float = 5.0):
        self._n = max(1, int(n))
        self._timeout = float(timeout)
        self._cv = threading.Condition()
        self._ready = 0
        self._opened = False
        self._assigned = {}
        self.t0 = 0.0

    def claim(self, owner, device):
        """Reserve an actual input, including during a backend retry."""
        with self._cv:
            if endpoint_key(device) is False or _virtual_input(_dev_name(resolve_index(device))):
                return False
            if any(same_physical(device, other) for cap, other in self._assigned.items()
                   if cap is not owner):
                return False
            self._assigned[owner] = device
            return True

    def arrive(self) -> None:
        ""
        with self._cv:
            self._ready += 1
            self._cv.notify_all()
            deadline = time.monotonic() + self._timeout
            while not self._opened:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    break
                self._cv.wait(remain)

    def drop(self) -> None:
        ""
        with self._cv:
            self._ready += 1
            self._cv.notify_all()

    def open(self) -> float:
        ""
        with self._cv:
            deadline = time.monotonic() + self._timeout
            while self._ready < self._n:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    break
                self._cv.wait(remain)
            self.t0 = time.monotonic()
            self._opened = True
            self._cv.notify_all()
            return self.t0

class _AudioThread(threading.Thread):
    def run(self):
        # WASAPI StartStream needs COM initialized on the calling thread.
        com = None
        if os.name == "nt":
            import ctypes
            ole = ctypes.windll.ole32
            if ole.CoInitializeEx(None, 0) in (0, 1):
                com = ole
        try:
            self._run_devices()
        finally:
            if com is not None:
                com.CoUninitialize()

class _Capture(_AudioThread):
    def __init__(self, device, fallbacks: list[int] | None = None,
                 gate: "CaptureGate | None" = None):
        super().__init__(daemon=True, name=f"mic-{device}")
        self.device = device

        self.gate = gate
        self.key = str(device)

        self.fallbacks = [int(x) for x in (fallbacks or [])]
        self.attempts: list[str] = []
        self.switched = False
        self._stream_settings = None
        self._first = 0.0

        self._try_blocks = 0
        self._try_peak = 0.0
        self.cbs: dict[int, object] = {}
        self._n = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.error = None

        self.blocks = 0
        self.peak = 0.0

        self.fmt = {"sr": SR, "dtype": "float32", "ch": 1}

        self.out_sr = SR
        self.path = "direct"

        self._real_sr = SR

        self._raw = deque(maxlen=RAW_BLOCKS)
        self._last_block = self._last_signal = 0.
        self.started_audio = threading.Event()
        self._last_end = None
        self._mono_channel = None
        self._lost = self._reopens = self._callback_errors = 0
        self._overflows = 0
        self._adc = False

    def _emit(self, data: np.ndarray, timing=None):
        if data.size:
            if (_audio_rs is not None and data.ndim == 1 and data.dtype == np.float32
                    and data.flags.c_contiguous):
                p = _audio_rs.peak(data)
            else:
                p = float(np.abs(data).max())
            with self._lock:
                if self._try_blocks == 0:
                    self._first = time.monotonic()
                    if timing is not None and self._last_end is not None:
                        n = round((timing.end - self._last_end) * SR / BLOCK) - 1
                        timing = timing._replace(gap=max(1, n, timing.gap))
                        self._reopens += 1
                self._last_block = time.monotonic()
                self.started_audio.set()
                if p > SILENT_PEAK:
                    self._last_signal = self._last_block
                if timing is not None:
                    self._last_end, self._adc = timing.end, timing.adc
                    self._lost += timing.gap
                self._try_blocks += 1
                self.blocks += 1
                if p > self.peak:
                    self.peak = p
                if p > self._try_peak:
                    self._try_peak = p
                listeners = list(self.cbs.values())
        else:
            with self._lock:
                listeners = list(self.cbs.values())
        for f in listeners:
            try:
                if timing is not None and getattr(f, "_timed_input", False) is True:
                    f(data, timing=timing)
                else:
                    f(data)
            except Exception:
                self._callback_errors += 1

    def _native_sr(self):
        ""
        try:
            i = self.device if self.device is not None else sd.default.device[0]
            if i is None:
                return None
            sr = int(sd.query_devices(int(i)).get("default_samplerate") or 0)
            return sr if sr > 0 else None
        except Exception:
            return None

    def _native_ch(self) -> int:
        ""
        try:
            i = self.device if self.device is not None else sd.default.device[0]
            if i is None:
                return 1
            c = int(sd.query_devices(int(i)).get("max_input_channels") or 1)
            return max(1, c)
        except Exception:
            return 1

    def _candidates(self) -> list[tuple[int, str, int]]:
        ""
        native, channels = self._native_sr(), self._native_ch()
        modes = open_candidates(native, channels)
        try:
            d = sd.query_devices(int(self.device))
            if _hostapi_names().get(d["hostapi"]) == "Windows WASAPI":
                # Shared WASAPI sometimes rejects mono only at StartStream.
                modes.sort(key=lambda v: (v[0] != native, v[2] != channels, v[1] != "float32"))
        except Exception:
            pass
        return modes

    def _open(self, sr: int, dtype: str, ch: int, tries: int):
        ""
        blk = BLOCK if sr == SR else max(1, int(round(BLOCK * sr / SR)))
        err = None

        holder = {"sr": sr, "rs": None}
        cb = self._cb(holder, dtype)
        for k in range(max(1, tries)):
            if self._stop.is_set():
                break
            try:
                extra = ({"extra_settings": self._stream_settings}
                         if self._stream_settings is not None else {})
                st = sd.InputStream(device=self.device, samplerate=sr,
                                    channels=ch, dtype=dtype, blocksize=blk,
                                    callback=cb, **extra)
            except Exception as e:
                err = e
                if k + 1 >= tries or self._stop.wait(_OPEN_DELAY):
                    break
                continue
            got = int(getattr(st, "samplerate", sr) or sr)
            holder["sr"] = got
            holder["rs"] = None
            self._real_sr = got
            return st
        raise err if err is not None else RuntimeError("нет устройства")

    def _cb(self, holder, dtype: str):
        """Timestamp the delivered samples, including FIR lookahead and pending PCM."""
        acc = np.empty(0, dtype=np.float32)
        scale = 1.0 / 32768.0 if dtype == "int16" else 1.0
        clock, mono = _InputClock(), _Mono()
        native = None
        input_n = output_n = pending_gap = 0

        def cb(indata, frames, time_info, status):
            nonlocal acc, input_n, output_n, pending_gap, native
            if not len(indata):
                return
            sr = int(holder.get("sr") or SR)
            overflow = bool(getattr(status, "input_overflow", False))
            if overflow:
                self._overflows += 1
            stamp = clock.advance(time_info, time.monotonic(), len(indata) / sr, overflow)
            if stamp.gap:
                pending_gap += stamp.gap
                holder["rs"] = None
                input_n = output_n = 0
                acc = np.empty(0, dtype=np.float32)
            if _audio_rs is not None:
                if native is None:
                    taps = _lowpass(sr).tolist() if sr != SR else []
                    native = _audio_rs.CaptureBuffer(sr / SR, BLOCK, taps)
                holder["rs"] = native if sr != SR else False
                arr = np.ascontiguousarray(indata, dtype=np.float32)
                channels = 1 if arr.ndim == 1 else arr.shape[1]
                data, blocks = native.feed(arr.reshape(-1), channels, scale, bool(stamp.gap))
                with self._lock:
                    self._raw.append(data)
                    self._mono_channel = native.channel
                input_n += len(data)
                for head in blocks:
                    output_n += BLOCK
                    end = stamp.end - (input_n / sr - output_n / SR)
                    self._emit(head, CaptureTime(end, stamp.adc, pending_gap))
                    pending_gap = 0
                return
            arr = np.asarray(indata, dtype=np.float32)
            data = np.clip(mono.mix(arr) * scale, -1., 1.)
            with self._lock:
                self._raw.append(data.copy())
                self._mono_channel = mono.channel
            if holder.get("rs") is None:
                holder["rs"] = _Resampler(sr) if sr != SR else False
            rs = holder["rs"]
            input_n += len(data)
            got = rs.feed(data) if rs else data
            if got.size:
                acc = np.concatenate((acc, got)) if acc.size else got
                while acc.size >= BLOCK:
                    head, acc = acc[:BLOCK], acc[BLOCK:]
                    output_n += BLOCK
                    end = stamp.end - (input_n / sr - output_n / SR)
                    self._emit(head, CaptureTime(end, stamp.adc, pending_gap))
                    pending_gap = 0
        return cb

    def _devices(self) -> list:
        ""
        out = [self.device]
        out += [d for d in self.fallbacks if d != self.device]
        return out

    def _note(self, why: str):
        with self._lock:
            self.attempts.append(f"#{self.device} {self.path}: {why}")

    def _await_audio(self) -> bool:
        ""
        t0 = time.monotonic()
        while not self._stop.is_set():
            with self._lock:

                blocks, peak, first = (self._try_blocks, self._try_peak,
                                       self._first)
            tm = time.monotonic()
            if blocks == 0:
                if tm - t0 >= SILENCE_S:
                    self._note("поток открылся, блоков нет")
                    return False
            elif peak <= SILENT_PEAK:
                if tm - first >= ZERO_S:
                    if self.gate is not None:
                        return True  # a noise gate can output exact zeros at rest
                    self._note("блоки идут нулями")
                    return False
            else:
                return True
            self._stop.wait(0.2)
        return True

    def _run_devices(self):
        err = None
        try:
            devices = deque(self._devices())
            reopened = set()
            no_raw = set()
            while devices:
                dev = devices.popleft()
                if self._stop.is_set():
                    break
                if self.gate is not None and not self.gate.claim(self, dev):
                    self._note("вход уже занят второй стороной")
                    continue
                if dev != self.device:
                    self.switched = True
                self.device = dev
                modes = list(enumerate(self._candidates()))
                raw = None if dev in no_raw else _wasapi_raw(dev)
                if raw is not None and modes:
                    # Keep the exact same native format as first fallback, even
                    # if the driver rejects RAW only when starting callbacks.
                    native = modes[0][1]
                    # Some stereo endpoints expose only mono in RAW mode.
                    modes[:0] = [(-1, fmt) for _, fmt in modes
                                 if fmt[:2] == native[:2] and fmt[2] in (native[2], 1)]
                for k, (sr, dtype, ch) in modes:
                    self._stream_settings = raw if k == -1 else None
                    if self._stop.is_set():
                        break
                    try:
                        st = self._open(sr, dtype, ch,
                                        _OPEN_TRIES if k == 0 else 1)
                    except Exception as e:
                        err = e
                        continue
                    actual = int(getattr(st, "samplerate", sr) or sr)

                    ich = int(getattr(st, "channels", ch) or ch)
                    self.fmt = {"sr": actual,
                                "dtype": str(getattr(st, "dtype", dtype)),
                                "ch": ich}
                    self.preferred_format = (k <= 0 and actual == sr and ich == ch
                                             and not self.switched)
                    self.out_sr = SR
                    side = f" {ich}ch" if ich > 1 else ""
                    self.path = ("direct" if actual == SR and dtype == "float32"
                                 and ich <= 1
                                 else f"{actual} Hz {dtype}{side} \u2192 {SR} Hz float32")
                    if actual != sr:

                        self._note(f"поток принял {actual} Hz вместо "
                                   f"запрошенных {sr} Hz — "
                                   "ресемпл по фактической частоте")
                    with self._lock:

                        self._try_blocks = 0
                        self._try_peak = 0.0
                        self._first = 0.0
                    if self.gate is not None:

                        self.gate.arrive()
                    try:
                        with st:
                            if self._await_audio():

                                while not self._stop.is_set():
                                    if self._stop.wait(.25):
                                        return
                                    if (not getattr(st, "active", True)
                                            or time.monotonic() - self._last_block > max(.75, SILENCE_S)):
                                        self._note("поток перестал отдавать блоки")
                                        if k == -1:
                                            no_raw.add(dev)
                                        if dev not in reopened:
                                            devices.appendleft(dev)
                                            reopened.add(dev)
                                        break
                                if self._stop.is_set():
                                    return

                    except Exception as e:
                        err = e
                        self._note(f"поток оборвался: {e}")
                        # __exit__ does not run if StartStream failed in __enter__.
                        try:
                            st.close()
                        except Exception:
                            pass
                        continue
                    if k == -1 and dev not in reopened and not self._stop.is_set():
                        continue  # opened but never delivered usable callbacks
                    break
            if self._stop.is_set():
                return
            self.error = str(err) if err is not None else "нет устройства"
            self.started_audio.set()
        finally:
            if self.gate is not None:

                self.gate.drop()
            with _reg_lock:
                if _registry.get(self.key) is self:
                    _registry.pop(self.key, None)

    def health(self) -> dict:
        ""
        with self._lock:
            return {"path": self.path, "blocks": int(self.blocks),
                    "raw_requested": self._stream_settings is not None,
                    "last_block": self._last_block, "last_signal": self._last_signal,
                    "lost_blocks": self._lost, "adc": self._adc, "overflows": self._overflows,
                    "mono_channel": self._mono_channel, "reopens": self._reopens,
                    "callback_errors": self._callback_errors,
                    "peak": float(self.peak), "err": self.error,
                    "device": self.device, "switched": bool(self.switched),
                    "attempts": list(self.attempts)}

    def raw_bits(self) -> float:
        ""
        with self._lock:
            blocks = list(self._raw)
        if not blocks:
            return 0.0
        return grid_bits(np.concatenate(blocks))

    def subscribe(self, cb) -> int:
        with self._lock:
            key = self._n
            self._n += 1
            self.cbs[key] = cb
        return key

    def unsubscribe(self, key: int):
        with self._lock:
            self.cbs.pop(key, None)
            if not self.cbs:
                self._stop.set()

class _FileCapture(_Capture):
    ""

    def __init__(self, device, path: str, key: str | None = None,
                 gate: "CaptureGate | None" = None):
        super().__init__(device, gate=gate)
        self.path = path
        self.key = key or str(device)

        self.eof = False

    def run(self):
        try:
            x, sr = _read_wav(self.path)
            if sr != SR:
                idx = np.linspace(0, len(x) - 1, int(len(x) * SR / sr))
                x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
            speed = max(1.0, float(os.environ.get("LOCALSTAFF_REPLAY_SPEED", "1")))
            per = max(1, int(speed))
            n = (len(x) + BLOCK - 1) // BLOCK

            if self.gate is not None:

                # origin after both files are decoded/resampled»)
                self.gate.arrive()
            clock = time.perf_counter()
            for i in range(n):
                if self._stop.is_set():
                    break
                chunk = x[i * BLOCK:(i + 1) * BLOCK]
                if len(chunk) < BLOCK:
                    chunk = np.pad(chunk, (0, BLOCK - len(chunk)))

                with self._lock:
                    self._raw.append(chunk)
                self._emit(chunk)
                if i % per == per - 1 or i == n - 1:
                    d = clock + (i + 1) * BLOCK / SR / speed \
                        - time.perf_counter()
                    if d > 0:
                        time.sleep(d)

            z = np.zeros(BLOCK, np.float32)
            tail = int(3.0 * SR / BLOCK)
            for i in range(tail):
                if self._stop.is_set():
                    break
                self._emit(z)
                if i % per == per - 1:
                    d = clock + (n + i + 1) * BLOCK / SR / speed \
                        - time.perf_counter()
                    if d > 0:
                        time.sleep(d)

            if not self._stop.is_set():
                self.eof = True
        except Exception as e:
            self.error = str(e)
        finally:
            if self.gate is not None:
                self.gate.drop()
            with _reg_lock:
                _registry.pop(self.key, None)

def replay_path(role: str | None = None) -> str:
    ""
    if role:
        p = os.environ.get("LOCALSTAFF_REPLAY_WAV_"
                           + str(role).upper().replace("/", "_"), "").strip()
        if p:
            return p
    return os.environ.get("LOCALSTAFF_REPLAY_WAV", "").strip()

def replay_mode() -> bool:
    ""
    return any(k.startswith("LOCALSTAFF_REPLAY_WAV") and os.environ.get(k, "").strip()
               for k in os.environ)

def _twin_position(ia: int, ib: int):
    ""
    try:
        _groups, pos = _group_inputs(skip_virtual=False)
    except Exception:
        return None
    ka, kb = pos.get(int(ia)), pos.get(int(ib))
    if ka is None or kb is None:
        return None
    if isinstance(ka[0], tuple) and isinstance(kb[0], tuple):
        return ka[0] == kb[0]
    na, nb = _dev_name(ia), _dev_name(ib)
    if _norm(na) != _norm(nb):
        return None
    if ka[0] != _core(na) or kb[0] != _core(nb):
        return None
    return ka[2] == kb[2]

def same_physical(a, b) -> bool:
    ""
    try:
        ia, ib = resolve_index(a), resolve_index(b)
        if ia == ib:
            return True
    except Exception:
        return False
    twin = _twin_position(ia, ib)
    if twin is not None:
        return twin
    na, nb = _dev_name(ia), _dev_name(ib)
    (pa, ca), (pb, cb) = _port_split(_core(na)), _port_split(_core(nb))
    if not ca or ca != cb:
        return False

    return pa == pb or not pa or not pb

def sibling_devices(device) -> list[int]:
    ""
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    try:
        i = int(device) if device is not None else int(sd.default.device[0])
    except (TypeError, ValueError):
        return []
    if i < 0 or i >= len(devices):
        return []
    groups, pos = _group_inputs(skip_virtual=False)
    core = pos[i][0] if i in pos else _core(devices[i].get("name"))
    k = (pos.get(i) or (None, None, None))[2]
    out: list[int] = []

    def add(j):
        try:
            j = int(j)
        except (TypeError, ValueError):
            return
        if j == i or not (0 <= j < len(devices)) or j in out:
            return

        p = pos.get(j)
        if isinstance(core, tuple) and (p is None or p[0] != core):
            return
        if p is not None and k is not None and p[0] == core and p[2] != k:
            return
        out.append(j)

    buckets = groups.get(core) or {}
    for _rank, idxs in sorted(buckets.items(), key=lambda kv: int(kv[0])):
        for j in sorted(idxs):
            add(j)
    try:
        add(sd.default.device[0])
    except Exception:
        pass
    for j, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0 and _virtual_input(d.get("name")):
            add(j)
    return out[:5]

def _safe_alternate(device, other):
    """Do not change inputs based on the ordinal of an unidentified twin."""
    if not same_physical(device, other) or _virtual_input(_dev_name(other)):
        return False
    keys, verified = _input_snapshot()[2]
    a, b = resolve_index(device), resolve_index(other)
    if a in verified and b in verified:
        return verified[a] == verified[b]
    if keys.get(a) is False or keys.get(b) is False:
        return False
    groups, positions = _group_inputs()
    for i in (a, b):
        if i not in positions or any(len(bucket) > 1 for bucket in
                                     groups[positions[i][0]].values()):
            return False
    return True

def get_capture(device, role: str | None = None, gate=None):
    ""
    rep = replay_path(role)
    key = f"replay:{rep}" if rep else str(device)
    with _reg_lock:
        cap = _registry.get(key)

        if cap is None or not cap.is_alive() or cap._stop.is_set():
            if rep:
                cap = _registry[key] = _FileCapture(device, rep, key,
                                                    gate=gate)
            else:
                paths = sibling_devices(device)
                if gate is not None:
                    # Dual capture must never default to the other microphone.
                    paths = [j for j in paths if _safe_alternate(device, j)]
                cap = _registry[key] = _Capture(device, paths, gate=gate)
            cap.start()
        elif not rep and gate is not None and cap.gate is not gate:
            raise RuntimeError("Input already in use by another capture session")
        return cap

def subscribe(device, cb, role: str | None = None, gate=None):
    ""
    cap = get_capture(device, role, gate=gate)
    return cap, cap.subscribe(cb)

def release(cap, key):
    try:
        cap.unsubscribe(key)
    except Exception:
        pass

def resolve_index(device) -> int:
    ""
    try:
        if device is None:
            d = sd.default.device[0]
            return int(d) if d is not None else -1
        return int(device)
    except Exception:
        return -2

def list_input_devices() -> list[dict]:
    with _endpoint_lock:
        return _list_input_devices()

def _list_input_devices() -> list[dict]:
    ""
    out: list[dict] = []
    try:
        devices = sd.query_devices()
        default = sd.default.device[0]
    except Exception:
        return out
    hosts = _hostapi_names()
    groups, _pos = _group_inputs()
    if not groups:
        groups, _pos = _group_inputs(skip_virtual=False)
    for core, buckets in groups.items():
        best = _best_variants(groups, core)
        hidden = sum(len(b) for b in buckets.values()) - len(best)
        for i in best:
            d = devices[i]

            hi = d.get("hostapi")
            host = hosts.get(int(hi) if hi is not None else -1, "")
            out.append({"index": int(i), "name": d["name"],
                        "endpoint": core[1] if isinstance(core, tuple) else None,
                        "default": i == default or (default in _pos and
                            _pos[default][::2] == _pos[i][::2]),
                        "sr": int(d.get("default_samplerate") or 0),
                        "ch": int(d.get("max_input_channels") or 0),
                        "hostapi": host,
                        "rank": HOST_PREF.get(host, 5), "alt": hidden})
    return out

_refresh_at = 0.0

def refresh_input_devices(min_gap: float = 3.0) -> list[dict]:
    ""
    global _refresh_at, _endpoint_cache
    now = time.monotonic()
    with _reg_lock:
        busy = any(c.is_alive() for c in _registry.values())
        probes = list(_probes)
    if busy or now - _refresh_at < min_gap:
        return list_input_devices()
    _refresh_at = now
    for p in probes:
        try:
            p.pause()
        except Exception:
            pass
    # No borrowed IMMDevice can survive Pa_Terminate. Recheck captures
    # after pausing the meter threads, in the same lock order as get_capture.
    with _reg_lock, _endpoint_lock:
        if not any(c.is_alive() for c in _registry.values()):
            _endpoint_cache = None
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass
    for p in probes:
        try:
            p.resume()
        except Exception:
            pass
    return list_input_devices()

def bits_of(step: float) -> float:
    ""
    if step <= 0:
        return 0.0
    return float(min(32.0, max(4.0, 1.0 - math.log2(step))))

def grid_bits(vals) -> float:
    ""
    v = np.abs(np.asarray(vals, dtype=np.float32))
    if v.size > GRID_CAP:

        per = 2000
        step = max(1, (v.size - per) // max(1, GRID_CAP // per))
        chunks = [v[i:i + per] for i in range(0, v.size - per, step)]
        v = np.concatenate(chunks[:GRID_CAP // per])
    u = np.unique(v)
    u = u[u > 0]
    if u.size == 0:
        return 0.0
    iv = np.round(u[:256] * 16777216.0).astype(np.int64)
    iv = iv[iv > 0]
    if iv.size == 0:
        return 32.0
    g = 0
    for x in iv.tolist():
        g = math.gcd(g, int(x))
        if g == 1:
            break
    return bits_of(g / 16777216.0)

def feed_format(aud, cap=None) -> dict:
    ""
    a = np.asarray(aud, dtype=np.float32)
    if a.ndim > 1:
        a = a[:, 0]
    out = {"sr": SR, "dtype": str(a.dtype), "ch": 1, "bits": 0.0,
           "dur": round(float(a.size) / SR, 2)}
    st = getattr(cap, "fmt", None)
    if isinstance(st, dict):
        out["sr"] = int(st.get("sr") or SR)
        out["dtype"] = str(st.get("dtype") or "float32")
        out["ch"] = int(st.get("ch") or 1)

    osr = getattr(cap, "out_sr", None)
    if isinstance(osr, int) and osr > 0:
        if osr != out["sr"]:
            out["sr_dev"] = out["sr"]
        out["sr"] = osr
        out["sr_in"] = osr
    p = getattr(cap, "path", None)
    if isinstance(p, str) and p and p != "direct":
        out["path"] = p
    key = getattr(cap, "key", None)
    try:
        out["dev"] = int(key)
    except (TypeError, ValueError):
        pass
    if a.size:
        out["bits"] = grid_bits(a)
    raw = getattr(cap, "raw_bits", None)
    if callable(raw):
        try:
            b = float(raw())
        except Exception:
            b = 0.0
        if b > 0:
            out["bits_in"] = b
    return out

class LevelProbe(_AudioThread):
    ""

    STALE = 0.4

    def __init__(self, indices, emit, max_dev: int = 10):
        super().__init__(daemon=True, name="mic-probe")
        self.indices = [int(i) for i in indices][:max_dev]
        self.emit = emit
        self._stop = threading.Event()
        self.peak: dict[int, float] = {}
        self.rms: dict[int, float] = {}
        self.busy: list[int] = []
        self.dead: list[int] = []
        self.fmt: dict[int, dict] = {}
        self.error = None
        self._stream: dict[int, object] = {}
        self._last: dict[int, float] = {}
        self._grid: dict[int, float] = {}
        self._scale: dict[int, float] = {}
        self._blk: dict[int, int] = {}
        self._fails: dict[int, int] = {}
        self._next_try: dict[int, float] = {}

        self._lock = threading.RLock()
        self._paused = False

    def _callback(self, idx: int):
        def cb(indata, frames, _t, _s):

            # access violation.
            if self._paused or self._stop.is_set():
                return

            m = np.abs(np.asarray(indata, dtype=np.float32))
            n = int(m.size) if frames else 0
            sc = self._scale.get(idx, 1.0)
            amax = float(m.max()) * sc if n else 0.0
            self._last[idx] = time.monotonic()
            self._fails[idx] = 0
            self._blk[idx] = self._blk.get(idx, 0) + 1
            if n and self._blk[idx] % 4 == 0:
                g = grid_bits(m * sc)
                if g > self._grid.get(idx, 0.0):
                    self._grid[idx] = g
            db = 20.0 * math.log10(amax) if amax > 1e-5 else -80.0
            prev = self.peak.get(idx, -80.0)

            self.peak[idx] = db if db > prev else max(-80.0, prev - 0.4)
            r = float(np.sqrt(np.mean(np.square(m)))) * sc if n else 0.0
            rdr = 20.0 * math.log10(r) if r > 1e-5 else -80.0
            pr = self.rms.get(idx, -80.0)

            self.rms[idx] = rdr if rdr > pr else max(-80.0, pr - 0.15)
        return cb

    def _cand(self, i: int):
        ""
        try:
            d = sd.query_devices(int(i))
        except Exception:
            return open_candidates(None, 1)
        return open_candidates(int(d.get("default_samplerate") or 0),
                               int(d.get("max_input_channels") or 1))

    def _open(self, i: int) -> bool:
        ""
        with self._lock:
            if self._paused or self._stop.is_set():
                return False
            return self._open_locked(i)

    def _open_locked(self, i: int) -> bool:
        ""
        with _reg_lock:
            if str(i) in _registry:
                return False
        err = None
        for sr, dt, ch in self._cand(i):
            blk = BLOCK if sr == SR else max(1, int(round(BLOCK * sr / SR)))
            st = None
            try:
                st = sd.InputStream(device=i, channels=ch, samplerate=sr,
                                    blocksize=blk, dtype=dt,
                                    callback=self._callback(i))
                st.start()
            except Exception as e:
                err = e
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass
                continue
            self._stream[i] = st
            self._scale[i] = 1.0 / 32768.0 if dt == "int16" else 1.0
            self.peak.setdefault(i, -80.0)
            self.rms.setdefault(i, -80.0)
            self._last[i] = time.monotonic()
            self.fmt[i] = {"sr": int(getattr(st, "samplerate", sr) or sr),
                           "dtype": str(getattr(st, "dtype", dt)),
                           "ch": int(getattr(st, "channels", ch) or ch)}
            return True
        if err is not None:
            self.error = str(err)
        return False

    def _close(self, i: int):
        with self._lock:
            self._close_locked(i)

    def _close_locked(self, i: int):
        st = self._stream.pop(i, None)
        if st is None:
            return
        try:
            st.stop()
            st.close()
        except Exception:
            pass

    def _revive(self):
        ""
        with self._lock:
            if self._paused:
                return
            self._revive_locked()

    def _revive_locked(self):
        now = time.monotonic()
        for i in self.indices:
            st = self._stream.get(i)
            with _reg_lock:
                held = str(i) in _registry
            if held:
                self._close(i)
                continue
            if st is not None and now - self._last.get(i, 0.0) < self.STALE:
                continue
            if st is not None:
                self._close(i)
                self._fails[i] = self._fails.get(i, 0) + 1
            if now < self._next_try.get(i, 0.0):
                continue
            if self._open(i):
                self._next_try[i] = 0.0
            else:
                self._fails[i] = self._fails.get(i, 0) + 1
                self._next_try[i] = now + min(2.0, 0.5 * self._fails[i])

    def _run_devices(self):
        with _reg_lock:
            _probes.append(self)
        try:
            self._revive()
            while not self._stop.wait(0.15):
                self._revive()
                busy, dead = [], []
                for i in self.indices:
                    with _reg_lock:
                        if str(i) in _registry:
                            busy.append(i)
                        elif i not in self._stream:
                            dead.append(i)
                self.busy, self.dead = busy, dead
                self.emit({"type": "levels",
                           "levels": {str(i): round(float(v), 1)
                                      for i, v in self.peak.items()},
                           "rms": {str(i): round(float(v), 1)
                                   for i, v in self.rms.items()},
                           "busy": list(self.busy),
                           "dead": list(self.dead),
                           "fmt": {str(i): dict(f, bits=self._grid.get(i, 0.0))
                                   for i, f in self.fmt.items()}})
        finally:
            self._close_all()
            with _reg_lock:
                if self in _probes:
                    _probes.remove(self)

    def _close_all(self):
        ""
        with self._lock:
            for i in list(self._stream):
                self._close_locked(i)

    def pause(self):
        ""
        self._paused = True
        self._close_all()

    def resume(self):
        ""
        self._fails.clear()
        self._next_try.clear()
        self._paused = False

    def stop(self):
        ""
        self._stop.set()
        self._close_all()
        with _reg_lock:
            if self in _probes:
                _probes.remove(self)
