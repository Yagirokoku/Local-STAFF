# -*- coding: utf-8 -*-
""
from __future__ import annotations

import numpy as np

from app.audio_core import core as _audio_rs

_SILENT_DB = -120.0
RE_EVERY = 8

def _db(x_rms: float) -> float:
    return 20.0 * np.log10(max(float(x_rms), 1e-6))

def seg_stats(pcm) -> dict:
    ""
    if isinstance(pcm, np.ndarray) and pcm.dtype == np.int16:
        x = pcm.astype(np.float32) / 32768.0
    else:
        x = np.ascontiguousarray(pcm, dtype=np.float32)
    if x.size == 0:
        return {"rms_db": _SILENT_DB, "peak": 0.0, "clip": 0.0}
    if _audio_rs is not None and x.ndim == 1:
        rms_db, peak, clip = _audio_rs.segment(x)
        return {"rms_db": rms_db, "peak": peak, "clip": clip}
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(x * x)))
    clip = float(np.mean(np.abs(x) >= 0.985))
    return {"rms_db": _db(rms), "peak": peak, "clip": clip}

def tilt_db(pcm, sr: int = 16000):
    ""
    try:
        if isinstance(pcm, np.ndarray) and pcm.dtype == np.int16:
            x = pcm.astype(np.float32) / 32768.0
        else:
            x = np.ascontiguousarray(pcm, dtype=np.float32)
        if x.ndim > 1:
            x = x.reshape(-1)
        if x.size < 2048:
            return None
        if float(np.sqrt(np.mean(x * x))) < 1e-4:
            return None
        n = 1024
        x = x[: x.size - x.size % n].reshape(-1, n)
        w = np.hanning(n).astype(np.float32)
        ps = (np.abs(np.fft.rfft(x * w, axis=1)) ** 2).mean(axis=0)
        fr = np.fft.rfftfreq(n, 1.0 / sr)
        lo = float(ps[(fr >= 100.0) & (fr < 300.0)].mean()) + 1e-12
        hi = float(ps[(fr >= 1000.0) & (fr <= 4000.0)].mean()) + 1e-12
        if hi < 2e-6:
            return None
        return float(10.0 * np.log10(lo / hi))
    except Exception:
        return None

def loud_verdict(db: float, thr: float, tilt, rescue_db):
    ""
    if db >= thr:
        return "ok"
    if rescue_db is not None and tilt is not None and tilt >= rescue_db:
        return "sus"
    return "drop"

class ChannelStats:
    ""

    def __init__(self, frame_s: float = 0.03, window_s: float = 120.0,
                 sr: int = 16000):
        self.sr = sr
        self.frame = max(1, int(frame_s * sr))
        self.maxlen = max(100, int(window_s / frame_s))
        self._dbq = _audio_rs.ChannelMeter(self.frame, self.maxlen) if _audio_rs else []
        self._clips: list[int] = []
        self.noise_db = _SILENT_DB
        self.speech_db = _SILENT_DB

        self._nhist: list[float] = []
        self._re_n = 0

        self._feed_n = 0
        self._re_at = 0
        self._hist_n = 0

    def feed(self, pcm) -> None:
        if isinstance(pcm, np.ndarray) and pcm.dtype == np.int16:
            x = pcm.astype(np.float32) / 32768.0
        else:
            x = np.ascontiguousarray(pcm, dtype=np.float32)
        if hasattr(self._dbq, "feed"):
            self._feed_n += self._dbq.feed(x.reshape(-1))
            if self._feed_n - self._re_at >= RE_EVERY:
                self._re_at = self._feed_n
                self._recompute()
            return
        before = len(self._dbq)
        for s in range(0, len(x) - self.frame + 1, self.frame):
            fr = x[s: s + self.frame]
            self._dbq.append(_db(float(np.sqrt(np.mean(fr * fr)))))
            self._clips.append(int(np.count_nonzero(np.abs(fr) >= 0.985) > 3))
        self._feed_n += len(self._dbq) - before
        if len(self._dbq) > self.maxlen:
            del self._dbq[: -self.maxlen]
            del self._clips[: -self.maxlen]
        if self._feed_n - self._re_at >= RE_EVERY:
            self._re_at = self._feed_n
            self._recompute()

    def _recompute(self) -> None:
        if len(self._dbq) < 40:
            return
        if hasattr(self._dbq, "levels"):
            self.noise_db, self.speech_db = self._dbq.levels()
        else:
            a = np.asarray(self._dbq, dtype=np.float32)
            self.noise_db = float(np.percentile(a, 20))
            speech = a[a > self.noise_db + 6.0]
            self.speech_db = float(np.median(speech)) if len(speech) else _SILENT_DB
        self._re_n += 1

        if self._feed_n - self._hist_n >= 100:
            self._hist_n = self._feed_n
            self._nhist.append(self.noise_db)
            if len(self._nhist) > 200:
                del self._nhist[:-200]

    @property
    def noise_drift_db(self) -> float:
        ""
        if len(self._nhist) < 30:
            return 0.0
        a = np.asarray(self._nhist, dtype=np.float32)
        return float(np.percentile(a, 90) - np.percentile(a, 10))

    @property
    def snr_db(self) -> float:
        if self.speech_db <= _SILENT_DB or self.noise_db <= _SILENT_DB:
            return 0.0
        return max(0.0, self.speech_db - self.noise_db)

    @property
    def clip_ratio(self) -> float:
        if hasattr(self._dbq, "clip_ratio"):
            return self._dbq.clip_ratio()
        return (sum(self._clips) / len(self._clips)) if self._clips else 0.0

    def snapshot(self) -> dict:
        return {"noise_db": self.noise_db, "speech_db": self.speech_db,
                "snr_db": self.snr_db, "clip": self.clip_ratio}

    def propose_gain(self, target_db: float = -20.0) -> float:
        ""
        if self.speech_db <= _SILENT_DB:
            return 1.0
        return float(np.clip(10.0 ** ((target_db - self.speech_db) / 20.0),
                             0.5, 6.0))
