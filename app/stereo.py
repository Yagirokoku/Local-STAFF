# -*- coding: utf-8 -*-
""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from app.audio_core import core as _audio_rs

SR = 16000
FRAME = 512

def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * np.log10(r + 1e-9)

class StereoTracker:
    ""

    def __init__(self, ring_s: float = 3.0, win_s: float = 0.6,
                 band_lo: float = 120.0, band_hi: float = 3600.0,
                 max_lag: int = 48, noise_ema: float = 0.04,
                 learn_ema: float = 0.30, min_learn_n: int = 3,
                 speak_margin_db: float = 6.0, align_s: float = 0.15,
                 align_min_peak: float = 6.0, align_on: bool = True):
        self.win_s = win_s
        self.band_lo, self.band_hi = band_lo, band_hi
        self.max_lag = max_lag
        self.noise_ema, self.learn_ema = noise_ema, learn_ema
        self.min_learn_n = min_learn_n
        self.speak_margin_db = speak_margin_db

        self.align_on = bool(align_on)
        self.align_samp = int(align_s * SR)
        self.align_min_peak = float(align_min_peak)
        self._off = 0.0
        self._cand: list[float] = []
        self.calibrated = False
        n = int(ring_s * SR / FRAME) + 2
        self._m: deque[tuple[float, np.ndarray]] = deque(maxlen=n)  # (t_end, pcm)
        self._a: deque[tuple[float, np.ndarray]] = deque(maxlen=n)
        if _audio_rs is not None:
            self._m = _audio_rs.PcmRing(n, stereo=True)
            self._a = _audio_rs.PcmRing(n, stereo=True)
        self._lock = threading.Lock()

        self._lag0 = 0.0
        self._ild0 = 0.0
        self._noise_n = 0

        self._cent = {"staff": None, "client": None}
        self._seen = {"staff": 0, "client": 0}

        self._verdict: tuple[str | None, float] = (None, 0.0)
        self._judge_t = 0.0
        self._last_dev: tuple[float, float] | None = None

    # ------------------------------------------------------------------
    def reset(self) -> None:
        with self._lock:
            self._m.clear()
            self._a.clear()
        self._lag0 = self._ild0 = 0.0
        self._noise_n = 0
        self._off = 0.0
        self._cand = []
        self.calibrated = False
        self._cent = {"staff": None, "client": None}
        self._seen = {"staff": 0, "client": 0}
        self._verdict = (None, 0.0)
        self._last_dev = None

    def feed_main(self, t_end: float, block: np.ndarray) -> None:
        with self._lock:
            if hasattr(self._m, "recent"):
                self._m.append((t_end, np.ascontiguousarray(block, dtype=np.float32)))
                return
            self._m.append((t_end, block.astype(np.float32, copy=True)))

    def feed_aux(self, t_end: float, block: np.ndarray) -> None:
        with self._lock:
            if hasattr(self._a, "recent"):
                self._a.append((t_end, np.ascontiguousarray(block, dtype=np.float32)))
                return
            self._a.append((t_end, block.astype(np.float32, copy=True)))

    # ------------------------------------------------------------------
    def _window(self):
        ""
        need = max(4, int(self.win_s * SR / FRAME))
        if hasattr(self._m, "recent"):
            with self._lock:
                if len(self._m) < need or len(self._a) < 2:
                    return None
                main = self._m.recent(need, SR)
                aux = self._a.recent(len(self._a), SR)
            axes = main.stereo_axes(aux, self._off)
            if axes is None:
                return None
            x, grid, at, ax = axes
            # Old host timestamps can overlap. Preserve the reference interpolation
            # in that case instead of assuming a strictly increasing auxiliary grid.
            y = (_audio_rs.interpolate(grid, at, ax) if np.all(at[1:] > at[:-1])
                 else np.interp(grid, at, ax))
            return x, y
        with self._lock:
            mf = list(self._m)
            af = list(self._a)
        if len(mf) < need or len(af) < 2:
            return None
        mf = mf[-need:]
        x = np.concatenate([b for _t, b in mf])
        t0 = mf[0][0] - mf[0][1].size / SR
        if af[0][0] - af[0][1].size / SR > t0 + 0.05 or \
                af[-1][0] < t0 + x.size / SR - 0.15:

            return None
        at = np.concatenate([np.arange(b.size, dtype=np.float64) / SR
                             + t - b.size / SR for t, b in af])
        ax = np.concatenate([b for _t, b in af]).astype(np.float64)
        grid = t0 + np.arange(x.size, dtype=np.float64) / SR
        if self._off:

            grid = grid + self._off
        y = np.interp(grid, at, ax)
        return x.astype(np.float64), y

    @property
    def offset_ms(self) -> float:
        return self._off * 1000.0

    def _gcc_ild(self, x, y):
        ""
        if (_audio_rs is not None and x.dtype == y.dtype == np.float64 and
                x.flags.c_contiguous and y.flags.c_contiguous and self.max_lag < x.size <= 524288):
            result = _audio_rs.stereo_lag(x, y, self.max_lag, SR, self.band_lo, self.band_hi, False)
            if result is None:
                return None
            lag, peak = result
            return lag, _rms_db(y) - _rms_db(x), peak
        n = 1 << x.size.bit_length()
        w = np.hanning(x.size)
        fx = np.fft.rfft((x - x.mean()) * w, n)
        fy = np.fft.rfft((y - y.mean()) * w, n)
        f = np.fft.rfftfreq(n, 1.0 / SR)
        cross = fx * np.conj(fy)
        mag = np.abs(cross)
        band = (f >= self.band_lo) & (f <= self.band_hi) & (mag > 1e-12)
        if not np.any(band):
            return None
        cross[band] /= mag[band]
        cc = np.fft.irfft(cross, n)
        ml = self.max_lag
        pos = cc[:ml + 1]
        neg = cc[-ml:]
        kp = int(np.argmax(pos))
        kn = int(np.argmax(neg))
        if pos[kp] >= neg[kn]:
            k = float(kp)
            if 0 < kp < ml:
                den = pos[kp - 1] - 2 * pos[kp] + pos[kp + 1]
                k -= float(np.clip(0.5 * (pos[kp - 1] - pos[kp + 1]) / (den + 1e-12), -1.0, 1.0))
        else:
            k = float(kn - ml)
            if 0 < kn < ml - 1:
                den = neg[kn - 1] - 2 * neg[kn] + neg[kn + 1]
                k -= float(np.clip(0.5 * (neg[kn - 1] - neg[kn + 1]) / (den + 1e-12), -1.0, 1.0))
        peak = float(cc.reshape(-1)[int(np.argmax(cc))]) / (
            float(np.abs(cc).mean()) + 1e-9)
        ild = _rms_db(y) - _rms_db(x)
        return k, ild, peak

    # ------------------------------------------------------------------
    def _wide_lag(self, x, y):
        ""
        ml = self.align_samp
        win = x.size
        if ml <= 0 or win < 2 * ml:
            return None
        if (_audio_rs is not None and x.dtype == y.dtype == np.float64 and win <= 524288
                and x.flags.c_contiguous and y.flags.c_contiguous):
            return _audio_rs.stereo_lag(x, y, ml, SR, self.band_lo, self.band_hi, True)
        n = 1 << (win + 2 * ml).bit_length()
        w = np.hanning(win)
        a = np.zeros(n)
        a[:win] = (x - x.mean()) * w
        b = np.zeros(n)
        b[:win] = y - y.mean()
        cc = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), n)
        pos = cc[:ml + 1]
        neg = cc[-ml:]
        kp = int(np.argmax(pos))
        kn = int(np.argmax(neg))
        if pos[kp] >= neg[kn]:
            k = float(kp)
        else:
            k = float(kn - ml)
        peak = float(cc.reshape(-1)[int(np.argmax(cc))]) / (
            float(np.abs(cc).mean()) + 1e-9)
        return k, peak

    def _align(self, x, y) -> None:
        ""
        if not self.align_on or self.calibrated:
            return
        if float(np.sqrt(np.mean(x * x))) < 5e-4:
            return
        g = self._wide_lag(x, y)
        if g is None or g[1] < self.align_min_peak:
            return
        self._cand.append(g[0])
        if len(self._cand) < 3:
            return
        tail = self._cand[-3:]
        if max(tail) - min(tail) <= 12.0:
            self._off = float(np.median(tail)) / SR
            self.calibrated = True
        else:
            self._cand = []

    # ------------------------------------------------------------------
    def analyze(self, noise_main_db: float, noise_aux_db: float):
        ""
        win = self._window()
        if win is None:
            return None
        if not self.calibrated:
            self._align(win[0], win[1])
            win = self._window()
            if win is None:
                return None
        g = self._gcc_ild(*win)
        if g is None:
            return None
        lag, ild, peak = g
        d_lag = lag - self._lag0
        d_ild = ild - self._ild0
        self._last_dev = (d_lag, d_ild)
        loud = max(_rms_db(win[0]), _rms_db(win[1]))
        if loud < max(noise_main_db, noise_aux_db) + self.speak_margin_db:

            self._lag0 += self.noise_ema * (lag - self._lag0)
            self._ild0 += self.noise_ema * (ild - self._ild0)
            self._noise_n += 1
            self._verdict = (None, 0.0)
            self._judge_t = time.monotonic()
            return None
        self._verdict = self._judge(d_lag, d_ild, peak)
        self._judge_t = time.monotonic()
        return (d_lag, d_ild)

    def _judge(self, d_lag, d_ild, peak):
        ""
        if self._noise_n < 10 or peak < 3.0:
            return (None, 0.0)
        sc = {}
        for role, c in self._cent.items():
            if c is None or self._seen[role] < self.min_learn_n:
                continue
            dl = (d_lag - c[0]) / 8.0
            di = (d_ild - c[1]) / 3.0
            d = float(np.hypot(dl, di))
            sc[role] = max(0.0, 1.0 - d)
        if not sc:
            return (None, 0.0)
        role = max(sc, key=sc.get)
        best = sc[role]
        other = min((v for k, v in sc.items() if k != role), default=0.0)
        if best < 0.45 or best - other < 0.15:
            return (None, 0.0)
        return role, round(min(0.30, 0.30 * best * min(1.0, peak / 6.0)), 3)

    # ------------------------------------------------------------------
    def witness(self, fresh_s: float = 2.5):
        ""
        if time.monotonic() - self._judge_t > fresh_s:
            return (None, 0.0)
        return self._verdict

    def forget_role(self, role: str | None) -> None:
        """Forget a rejected speaker's direction, preserving mic alignment."""
        for key in (("staff", "client") if role is None else (role,)):
            self._cent[key] = None
            self._seen[key] = 0
        self._verdict = (None, 0.0)
        self._last_dev = None

    def learn(self, role: str) -> None:
        ""
        if role not in ("staff", "client") or self._last_dev is None \
                or self._noise_n < 10:
            return
        d = self._last_dev
        c = self._cent[role]
        self._cent[role] = d if c is None else tuple(
            c[i] + self.learn_ema * (d[i] - c[i]) for i in (0, 1))
        self._seen[role] += 1
