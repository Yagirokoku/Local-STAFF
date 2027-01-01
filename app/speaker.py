# -*- coding: utf-8 -*-
""
from __future__ import annotations

import os
import numpy as np
import onnxruntime as ort

SR = 16000
WIN = 160000
FL = 400
FS_ = 160
NFFT = 512
_NMEL = None
_NWIN = None

def _nemo_mel_bank() -> np.ndarray:
    ""
    global _NMEL
    if _NMEL is not None:
        return _NMEL
    f_sp, mlh = 200.0 / 3.0, 1000.0
    ls = np.log(6.4) / 27.0

    def h2m(f):
        f = np.asarray(f, dtype=np.float64)
        m = f >= mlh
        return np.where(m, mlh / f_sp + np.log(np.where(m, f, 1.0) / mlh) / ls,
                        f / f_sp)

    def m2hz(v):
        v = np.asarray(v, dtype=np.float64)
        m = v >= mlh / f_sp
        return np.where(m, mlh * np.exp(ls * (np.where(m, v, 0.0) - mlh / f_sp)),
                        f_sp * v)

    mel_f = m2hz(np.linspace(h2m(0.0), h2m(SR / 2.0), 82))
    fftf = np.linspace(0.0, SR / 2.0, NFFT // 2 + 1)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftf)
    w = np.maximum(0.0, np.minimum(-ramps[:80] / fdiff[:80, None],
                                   ramps[2:82] / fdiff[1:81, None]))
    enorm = 2.0 / (mel_f[2:82] - mel_f[:80])
    _NMEL = (w * enorm[:, None]).astype(np.float32)
    return _NMEL

def _nemo_mel(x: np.ndarray) -> np.ndarray:
    ""
    global _NWIN
    if _NWIN is None:
        _NWIN = np.pad(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(FL) / (FL - 1)),
                       ((NFFT - FL) // 2, NFFT - FL - (NFFT - FL) // 2)).astype(np.float32)
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    nf = len(x) // FS_
    if nf < 1:
        return np.zeros((0, 80), np.float32)
    y = np.empty(len(x), np.float32)
    y[0] = x[0]
    y[1:] = x[1:] - 0.97 * x[:-1]
    p = np.concatenate([np.zeros(NFFT // 2, np.float32), y,
                        np.zeros(NFFT, np.float32)])
    fr = p[np.arange(NFFT) + FS_ * np.arange(nf + 1)[:, None]] * _NWIN
    sp = np.fft.rfft(fr, n=NFFT)
    pw = sp.real ** 2 + sp.imag ** 2
    lg = np.log(pw[:nf].astype(np.float32) @ _nemo_mel_bank().T + 2.0 ** -24)
    mu = lg.mean(axis=0)
    sd = np.sqrt(((lg - mu) ** 2).sum(axis=0) / max(nf - 1, 1)) + 1e-5
    return ((lg - mu) / sd).astype(np.float32)

class SpeakerEngine:
    def __init__(self, path, prefer_gpu: bool = False, frontend: str = "nemo"):
        from . import gpu

        providers = gpu.onnx_providers(prefer_gpu) or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1

        try:
            _vp_thr = int(os.environ.get("LOCALSTAFF_VP_THREADS") or 4)
        except ValueError:
            _vp_thr = 4
        opts.intra_op_num_threads = max(1, min(8, _vp_thr))
        self.sess = ort.InferenceSession(str(path), sess_options=opts,
                                         providers=providers)

        self.providers = list(self.sess.get_providers())
        self.why = ""
        self.device = "cpu" if self.providers[0] == "CPUExecutionProvider" else "gpu"

        self.frontend = str(frontend or "nemo").strip().lower() or "nemo"
        ins = self.sess.get_inputs()
        self.in_name = ins[0].name
        self.len_name = ins[1].name if len(ins) >= 2 else ""
        self.honest = True
        if self.device == "gpu" and not self._gpu_honest(str(path), opts):

            self.sess = ort.InferenceSession(str(path), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
            self.providers = list(self.sess.get_providers())
            self.device = "cpu"
            self.honest = False

            self.why = "подпись с карты не совпала с процессорной"

    def _feed(self, seg: np.ndarray, names=None) -> dict:
        ""
        m = _nemo_mel(seg)
        if len(m) < 24:
            return None
        n0, n1 = names or (self.in_name, self.len_name)
        return {n0: np.ascontiguousarray(m.T[None]),
                n1: np.array([len(m)], np.int64)}

    def _gpu_honest(self, path: str, opts) -> bool:
        ""
        try:
            rng = np.random.default_rng(7)
            x = (rng.standard_normal(SR * 2).astype(np.float32) * 0.05)
            feed = self._feed(x)
            if feed is None:
                return False
            e_gpu = self.sess.run(None, feed)[0][0]
            cpu = ort.InferenceSession(path, sess_options=opts,
                                       providers=["CPUExecutionProvider"])
            e_cpu = cpu.run(None, self._feed(x, tuple(i.name for i in cpu.get_inputs())))[0][0]
            a = float(np.linalg.norm(e_gpu))
            b = float(np.linalg.norm(e_cpu))
            if a < 1e-9 or b < 1e-9:
                return False
            return bool(float(e_gpu @ e_cpu) / (a * b) >= 0.98)
        except Exception:
            return False

    def embed(self, x: np.ndarray) -> np.ndarray:
        ""
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        acc = None
        n = 0
        i = 0
        while True:
            seg = x[i:i + WIN]
            if len(seg) == 0:
                break
            feed = self._feed(seg)
            e = self.sess.run(None, feed)[0][0] if feed is not None else None
            if e is not None:
                nrm = float(np.linalg.norm(e))
                if nrm > 1e-9:
                    acc = e / nrm if acc is None else acc + e / nrm
                    n += 1
            if len(seg) < WIN:
                break
            i += WIN
        if acc is None or n == 0:
            raise RuntimeError("empty audio")
        m = acc / n
        return m / float(np.linalg.norm(m))
