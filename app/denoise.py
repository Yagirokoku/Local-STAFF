# -*- coding: utf-8 -*-
""
from __future__ import annotations

import numpy as np

from app.audio_core import core as _audio_rs
from collections import deque

class SpectralGate:
    ""

    def __init__(self, sr: int = 16000, strength: float = 0.7,
                 nfft: int = 512, floor_db: float = -24.0,
                 ring_s: float = 16.0):
        self.sr = int(sr)
        self.nfft = int(nfft)
        self.hop = self.nfft // 2
        self.over = max(0.1, float(strength))
        self.floor = 10.0 ** (float(floor_db) / 20.0)
        self._ana = np.hanning(self.nfft).astype(np.float32)
        self._ring: deque = deque(maxlen=max(40, int(ring_s * self.sr / self.hop)))
        if (_audio_rs is not None and self.nfft % 2 == 0 and self.nfft <= 16384
                and 0.0 <= self.floor <= 1.0):
            self._ring = _audio_rs.Gate(self._ana.tolist(), self._ring.maxlen, self.over, self.floor)
        self._noise: np.ndarray | None = None
        self._since = 0
        self._pend = np.zeros(0, dtype=np.float32)
        self._prev = np.zeros(self.hop, dtype=np.float32)
        self._acc = np.zeros(self.nfft, dtype=np.float32)

    def _refresh(self) -> None:
        if len(self._ring) >= 40:
            self._noise = np.median(np.stack(self._ring), axis=0)
        self._since = 0

    def process(self, x) -> np.ndarray:
        ""
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if hasattr(self._ring, "process"):
            return self._ring.process(x)
        self._pend = np.concatenate([self._pend, x])
        out: list[np.ndarray] = []
        while self._pend.size >= self.hop:
            b = self._pend[:self.hop]
            self._pend = self._pend[self.hop:]
            frame = np.concatenate([self._prev, b])
            self._prev = b
            X = np.fft.rfft(frame * self._ana)
            ps = (X.real * X.real + X.imag * X.imag).astype(np.float32)
            self._ring.append(ps)
            self._since += 1
            if self._noise is None or self._since >= 128:
                self._refresh()
            if self._noise is None:
                g = 1.0
            else:
                g = np.clip(1.0 - self.over * self._noise / (ps + 1e-12),
                            self.floor, 1.0)
            y = (np.fft.irfft(X * g, n=self.nfft) * self._ana).astype(np.float32)
            self._acc += y
            out.append(self._acc[:self.hop].copy())
            self._acc[:self.hop] = self._acc[self.hop:]
            self._acc[self.hop:] = 0.0
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        self._ring.clear()
        self._noise = None
        self._pend = np.zeros(0, dtype=np.float32)
        self._prev = np.zeros(self.hop, dtype=np.float32)
        self._acc = np.zeros(self.nfft, dtype=np.float32)
