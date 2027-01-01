# -*- coding: utf-8 -*-
""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger("localstaff.diar")

LOG_ZERO_GUARD = 2.0 ** -24
_HIDDEN = 512

_VARIANTS = ("model_q4.onnx",)

def _slaney_mel(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    ""
    def hz2mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        lin = hz / (200.0 / 3.0)
        logm = 15.0 + np.log(np.maximum(hz, 1e-9) / 1000.0) / (math.log(6.4) / 27.0)
        return np.where(hz < 1000.0, lin, logm)

    def mel2hz(mel):
        mel = np.asarray(mel, dtype=np.float64)
        logf = 1000.0 * np.exp((mel - 15.0) * (math.log(6.4) / 27.0))
        return np.where(mel < 15.0, mel * (200.0 / 3.0), logf)

    mel_f = mel2hz(np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    filters = np.zeros((n_mels, len(bins)), dtype=np.float64)
    for i in range(n_mels):
        f_lo, f_mid, f_hi = mel_f[i], mel_f[i + 1], mel_f[i + 2]
        norm = 2.0 / (f_hi - f_lo)
        up = np.clip((bins - f_lo) / (f_mid - f_lo), 0.0, 1.0)
        dn = np.clip((f_hi - bins) / (f_hi - f_mid), 0.0, 1.0)
        filters[i] = np.minimum(up, dn) * norm
    return filters.astype(np.float32)

class _FeatureExtractor:
    ""

    def __init__(self):
        self.sr, self.hop, self.n_fft, self.win = 16000, 160, 512, 400
        self.pre = 0.97
        self.mel = _slaney_mel(self.sr, self.n_fft, 128)
        w = np.hanning(self.win).astype(np.float32)
        pad = (self.n_fft - self.win) // 2
        self.window = np.pad(w, (pad, self.n_fft - self.win - pad))

    def num_frames(self, n: int, center: bool) -> int:
        if center:
            return (n + 2 * (self.n_fft // 2) - self.n_fft) // self.hop
        return (n - self.n_fft) // self.hop + 1

    def __call__(self, wave: np.ndarray, center: bool) -> np.ndarray:
        x = np.asarray(wave, dtype=np.float32)
        emph = x.copy()
        emph[1:] = x[1:] - self.pre * x[:-1]
        padded = np.pad(emph, self.n_fft // 2) if center else emph
        n = self.num_frames(len(x), center)
        if n <= 0:
            return np.zeros((0, 128), dtype=np.float32)
        fr = np.lib.stride_tricks.sliding_window_view(
            padded, self.n_fft)[:: self.hop][: n]
        spec = np.fft.rfft(fr * self.window, n=self.n_fft, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        return np.log(power @ self.mel.T + LOG_ZERO_GUARD).astype(np.float32)

class _SpeakerCache:
    ""

    def __init__(self, sc: dict, hidden: int = _HIDDEN):
        self.fifo_len = sc["fifo_length"]
        self.period = sc["speaker_cache_update_period"]
        self.cache_len = sc["speaker_cache_length"]
        self.n_sil = sc["speaker_cache_silence_frames_per_speaker"]
        self.thr = sc["prediction_score_threshold"]
        self.late_boost = sc["latest_frames_score_boost"]
        self.n_spk = sc["num_speakers"]
        self.sub = sc["subsampling_factor"]
        budget = self.cache_len // self.n_spk - self.n_sil
        self.min_pos = math.floor(budget * sc["min_positive_scores_rate"])
        self.n_strong = math.floor(budget * sc["strong_boost_rate"])
        self.n_weak = math.floor(budget * sc["weak_boost_rate"])
        self.embeds = np.zeros((self.cache_len, hidden), dtype=np.float32)
        self.probs = np.zeros((self.cache_len, self.n_spk), dtype=np.float32)
        self.fifo = np.zeros((self.fifo_len, hidden), dtype=np.float32)
        self.n_cache = 0
        self.n_fifo = 0
        self.compressed = False

    def get_embeds(self) -> np.ndarray:
        return np.concatenate([self.embeds[: self.n_cache],
                               self.fifo[: self.n_fifo]], axis=0)

    def _pool_probs(self, logits: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
        return p.reshape(-1, self.sub, p.shape[-1]).mean(axis=1).astype(np.float32)

    def _num_popped(self, n_fifo: int) -> int:
        if n_fifo <= self.fifo_len:
            return 0
        return min(max(self.period, n_fifo - self.fifo_len), n_fifo)

    def update(self, step_embeds, step_logits, silence_embeds, n_chunk):
        nc, nf = self.n_cache, self.n_fifo
        probs = self._pool_probs(step_logits)
        chunk = step_embeds[nc + nf: nc + nf + n_chunk]
        fifo = np.concatenate([self.fifo[:nf], chunk], axis=0)
        popped = self._num_popped(len(fifo))
        if popped:
            fifo_probs = probs[nc: nc + len(fifo)]
            stored = self.probs[:nc] if self.compressed else probs[:nc]
            cache_e = np.concatenate([self.embeds[:nc], fifo[:popped]], axis=0)
            cache_p = np.concatenate([stored, fifo_probs[:popped]], axis=0)
            fifo = fifo[popped:]
            if len(cache_e) > self.cache_len:
                cache_e, cache_p = self._compress(cache_e, cache_p, silence_embeds)
                self.compressed = True
            self.n_cache = len(cache_e)
            self.embeds[: self.n_cache] = cache_e
            self.probs[: self.n_cache] = cache_p
        self.n_fifo = len(fifo)
        self.fifo[: self.n_fifo] = fifo

    def _frame_scores(self, probs: np.ndarray) -> np.ndarray:
        lp = np.log(np.maximum(probs, self.thr))
        lc = np.log(np.maximum(1.0 - probs, self.thr))
        scores = lp - lc + lc.sum(axis=-1, keepdims=True) - math.log(0.5)
        speech = probs > 0.5
        scores = np.where(speech, scores, -np.inf)
        pos = scores > 0
        enough = pos.sum(axis=0, keepdims=True) >= self.min_pos
        return np.where(~pos & speech & enough, -np.inf, scores)

    @staticmethod
    def _boost(scores: np.ndarray, k: int, boost: float) -> np.ndarray:
        if k <= 0:
            return scores
        out = scores.copy()
        top = np.argpartition(-scores, k - 1, axis=0)[:k]
        np.put_along_axis(out, top,
                          np.take_along_axis(scores, top, axis=0) + boost, axis=0)
        return out

    def _compress(self, embeds, probs, silence_embeds):
        n_fr, n_spk = probs.shape
        sc = self._frame_scores(probs)
        sc[self.cache_len:] += self.late_boost
        sc = self._boost(sc, self.n_strong, -2.0 * math.log(0.5))
        sc = self._boost(sc, self.n_weak, -math.log(0.5))

        n_pad = self.n_sil * self.n_spk
        sc = np.concatenate([sc, np.full((n_pad, n_spk), np.inf)], axis=0)
        embeds = np.concatenate(
            [embeds, np.tile(silence_embeds.reshape(1, -1), (n_pad, 1))],
            axis=0)
        probs = np.concatenate(
            [probs, np.zeros((n_pad, n_spk), dtype=np.float32)], axis=0)

        n_scored = n_fr + n_pad
        sentinel = n_scored * n_spk
        flat = sc.T.reshape(-1)
        top = np.argpartition(-flat, self.cache_len - 1)[: self.cache_len]
        top = np.where(flat[top] == -np.inf, sentinel, top)
        top = np.sort(top)
        idx = np.where(top == sentinel, n_fr, np.minimum(top % n_scored, n_fr))
        return embeds[idx], probs[idx]

class DiarEngine:
    ""

    def __init__(self, model_dir: Path | None = None, threads: int | None = None,
                 streaming_mode: str = "low_latency", log_fn=None,
                 prefer_gpu: bool = False, *, keep_history: bool = True):
        self.keep_history = keep_history
        self.log = log_fn or (lambda m: None)
        self.model_dir = Path(model_dir)
        self.available = False
        self.compute_type = ""
        self.device = "cpu"
        self.honest = True
        self.rtf = float("nan")
        self.frame_s = 0.01
        self.num_speakers = 8
        self.streaming_mode = streaming_mode

        onnx_path = None
        for v in _VARIANTS:
            p = self.model_dir / v
            if p.exists():
                onnx_path = p
                break
        if onnx_path is None:
            self.log("diar: модель не установлена — движок выключен")
            return
        try:

            from . import gpu
            gpu.ort_gpu_setup()
            import onnxruntime as ort
            cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            proc = json.loads((self.model_dir / "processor_config.json").read_text(encoding="utf-8"))
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if threads:
                so.intra_op_num_threads = int(threads)

            try:
                so.add_session_config_entry("enable_memory_arena_shrinkage",
                                            "15000:100")
            except Exception:
                pass

            prov = gpu.onnx_providers(prefer_gpu)

            sess_prov = prov or ["CPUExecutionProvider"]
            if sess_prov and sess_prov[0] == "CUDAExecutionProvider":
                sess_prov = [("CUDAExecutionProvider",
                              {"arena_extend_strategy": "kSameAsRequested"})] + list(sess_prov[1:])
            self._sess = ort.InferenceSession(str(onnx_path), sess_options=so,
                                              providers=sess_prov)
            self.sub = cfg["head_config"]["subsampling_factor"]
            self.chunk, self.rc = proc["streaming_modes"][streaming_mode]
            self._modes = dict(proc["streaming_modes"])
            self._sc_cfg = cfg["streaming_config"]
            self.num_speakers = self._sc_cfg["num_speakers"]
            self._feat = _FeatureExtractor()
            self.compute_type = onnx_path.stem.replace("model_", "") or "fp32"
            if prov and prov[0] != "CPUExecutionProvider":

                got = self._sess.get_providers()
                self.device = ("gpu" if got and
                               got[0] != "CPUExecutionProvider" else "cpu")
                if self.device == "cpu":
                    self.log("diar: карта не приняла граф — onnxruntime"
                             " вернулся на процессор, считаем на ядрах")
                elif not self._gpu_honest(str(onnx_path), so):
                    self._sess = ort.InferenceSession(
                        str(onnx_path), sess_options=so,
                        providers=["CPUExecutionProvider"])
                    self.device = "cpu"
                    self.honest = False
                    self.log("diar: карта выдала другие вероятности, чем "
                             "процессор — остаёмся на процессоре")
            self.available = True
            self.log(f"diar: {onnx_path.name} загружен "
                     f"(режим {streaming_mode}, шаг {self.chunk * 0.08:.2f}с, "
                     f"{'видеокарта' if self.device == 'gpu' else 'процессор'})")
        except Exception as e:
            self.log(f"diar: загрузка не удалась ({e}) — движок выключен")
            self.available = False
        self.reset()

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _gpu_honest(self, path: str, so) -> bool:
        ""
        try:
            import onnxruntime as ort
            rng = np.random.default_rng(5)
            x = (rng.standard_normal(self._feat.sr * 2).astype(np.float32)
                 * 0.05)
            mel = self._feat(x, center=True)[: self.chunk * self.sub]
            if len(mel) < self.sub:
                return False
            n_enc = math.ceil(len(mel) / self.sub)
            cpu = None
            for rows in (0, 16):
                feed = {"input_features": mel[None].astype(np.float32),
                        "cached_embeds": np.zeros((1, rows, _HIDDEN),
                                                  np.float32),
                        "attention_mask": np.ones((1, n_enc + rows),
                                                  np.int64)}
                try:
                    a = np.asarray(self._sess.run(["logits"], feed)[0])
                    if cpu is None:
                        cpu = ort.InferenceSession(
                            path, sess_options=so,
                            providers=["CPUExecutionProvider"])
                    b = np.asarray(cpu.run(["logits"], feed)[0])
                except Exception:
                    continue
                av, bv = a.reshape(-1), b.reshape(-1)
                if av.size != bv.size or av.size == 0:
                    continue
                na = float(np.linalg.norm(av))
                nb = float(np.linalg.norm(bv))
                if na < 1e-9 or nb < 1e-9:
                    continue
                cos = float(av @ bv) / (na * nb)
                cpu = None
                return bool(cos >= 0.98)
            cpu = None
            return False
        except Exception as e:
            self.log(f"diar: проверку карты не удалось сделать ({e}) — "
                     "процессор")
            return False

    def close(self) -> None:
        ""
        self.available = False
        sess, self._sess = getattr(self, "_sess", None), None
        del sess
        self._cache = None

    def reset(self):
        self._cache = _SpeakerCache(self._sc_cfg) if self.available else None
        self._buf = np.zeros(0, dtype=np.float32)
        self._abs0 = 0
        self._fed = 0
        self._mel_idx = 0
        self._started = False
        self._silence = np.zeros(_HIDDEN, dtype=np.float32)
        self._probs: list[np.ndarray] = []
        self.n_frames = 0

    def set_mode(self, mode: str) -> bool:
        ""
        if not self.available or mode == self.streaming_mode:
            return False
        pair = self._modes.get(mode)
        if not pair:
            return False
        self.chunk, self.rc = pair
        self.streaming_mode = mode
        self.reset()
        self.log(f"diar: режим {mode}, шаг {self.chunk * 0.08:.2f}с, "
                 f"загляд {self.rc * 0.08:.2f}с")
        return True

    def row_offset(self, rewind_samples: int = 0) -> int:
        """First 10 ms row at/after an input boundary, relative to emitted rows.

        Negative offsets are intentional for a split whose tail was already fed.
        Model lookahead and a partially filled chunk both count as pending.
        """
        hop = self._feat.hop
        start = max(0, self._fed - max(0, int(rewind_samples)))
        return (start + hop - 1) // hop - self.n_frames

    def feed(self, pcm) -> np.ndarray:
        ""
        if not self.available:
            return np.zeros((0, self.num_speakers), dtype=np.float32)
        if isinstance(pcm, np.ndarray) and pcm.dtype == np.int16:
            x = pcm.astype(np.float32) / 32768.0
        else:
            x = np.ascontiguousarray(pcm, dtype=np.float32)
        self._buf = np.concatenate([self._buf, x])
        self._fed += len(x)
        new = []
        first_len = ((self.chunk + self.rc) * self.sub - 1) * self._feat.hop \
            + self._feat.win // 2
        step_len = (self.chunk + self.rc) * self.sub * self._feat.hop + self._feat.win
        while True:
            if not self._started:
                if self._fed < first_len:
                    break
                mel = self._feat(self._buf[:first_len], center=True)
                new.append(self._step(mel, self.rc))
                self._started = True
                self._mel_idx = self.chunk * self.sub
            else:
                start = self._mel_idx * self._feat.hop - self._feat.n_fft // 2
                end = start + step_len
                if self._fed < end:
                    break
                s = start - self._abs0
                mel = self._feat(self._buf[s:end - self._abs0], center=False)
                new.append(self._step(mel, self.rc))
                self._mel_idx += self.chunk * self.sub

                next_start = self._mel_idx * self._feat.hop - self._feat.n_fft // 2
                keep = max(0, next_start - self._abs0)
                if keep:
                    self._buf = self._buf[keep:]
                    self._abs0 += keep
        if new:
            return self._emit(np.concatenate(new, axis=0))
        return np.zeros((0, self.num_speakers), dtype=np.float32)

    def flush(self) -> np.ndarray:
        ""
        if not self.available or not self._started:
            return np.zeros((0, self.num_speakers), dtype=np.float32)
        start = self._mel_idx * self._feat.hop - self._feat.n_fft // 2
        tail = self._buf[start - self._abs0:]
        if self._feat.num_frames(len(tail), center=False) <= 0:
            return np.zeros((0, self.num_speakers), dtype=np.float32)
        mel = self._feat(tail, center=False)
        return self._emit(self._step(mel, 0))

    def _emit(self, out):
        # Live channels already own a bounded row buffer. Offline callers
        # can still request the full probability matrix via probs().
        if self.keep_history:
            self._probs.append(out)
        self.n_frames += len(out)
        return out

    def probs(self) -> np.ndarray:
        ""
        if not self._probs:
            return np.zeros((0, self.num_speakers), dtype=np.float32)
        if len(self._probs) == 1:
            return self._probs[0]
        return np.concatenate(self._probs, axis=0)

    # ------------------------------------------------------------------
    def _step(self, mel: np.ndarray, lookahead: int) -> np.ndarray:
        cached = self._cache.get_embeds()
        n_enc = math.ceil(len(mel) / self.sub)
        mask = np.ones((1, len(cached) + n_enc), dtype=np.int64)
        logits, chunk_embeds, silence = self._sess.run(
            ["logits", "chunk_embeds", "silence_embeds"],
            {"input_features": mel[None].astype(np.float32),
             "cached_embeds": cached[None].astype(np.float32),
             "attention_mask": mask})
        self._silence = silence
        step_embeds = np.concatenate([cached, chunk_embeds[0]], axis=0)
        n_chunk = n_enc - lookahead
        n_scored = (len(cached) + n_enc) * self.sub
        self._cache.update(step_embeds, logits[0][:n_scored], silence, n_chunk)
        a = len(cached) * self.sub
        b = a + n_chunk * self.sub
        raw = logits[0][a:b][: len(mel)]
        return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)

def selftest(model_dir: Path) -> int:
    ""
    import time
    import wave
    eng = DiarEngine(model_dir=model_dir)
    if not eng.available:
        print(" модель не найдена — нечего проверять")
        return 1
    wav = model_dir.parent / "speaker" / "ex_spk1a.wav"
    if wav.exists():
        with wave.open(str(wav), "rb") as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        t0 = time.perf_counter()
        eng.feed(np.concatenate([np.zeros(16000, np.int16), data]))
        eng.flush()
        dt = time.perf_counter() - t0
        dur = (1.0 + len(data) / 16000.0)
        eng.rtf = dt / dur
        print(f" RTF={eng.rtf:.2f} (аудио {dur:.1f}с обработано за {dt:.1f}с)")
        p = eng.probs()
        print(f" кадров: {len(p)}, каналы активны: "
              f"{[round(float(p[:, k].max()), 2) for k in range(8)]}")
        print(f" движок: {eng.compute_type}, режим {eng.streaming_mode}")
    return 0
