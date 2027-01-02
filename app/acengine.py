# -*- coding: utf-8 -*-
""
from __future__ import annotations

import bisect
import contextlib
import math
import threading
import time
from collections import deque, namedtuple

import numpy as np

from app.audio_core import core as _audio_rs

SR = 16000
FRAME = 512
SIDES = ("a", "b")
ClockVoiceEvidence = namedtuple("ClockVoiceEvidence", "near delta generation inputs near_db")

KEY, TMID, D, MEDA, MEDB, FRA, FRB, VOA, VOB, NSA, NSB, CLIPA, CLIPB, \
    FLA, FLB, LATE, DONE, RSN, ONA, ONB, OFFA, OFFB, GAPA, GAPB, LOSSA, \
    LOSSB, ACTA, ACTB, QUIA, QUIB, LEVA, LEVB = range(32)

PairWindow = namedtuple(
    "PairWindow",
    "key t_mid d rel med_a med_b n_a n_b clip_a clip_b reason")

BANDS = ((0.0, 300.0), (300.0, 1200.0), (1200.0, 3000.0), (3000.0, 8000.0))

CLASSES = ("clock_drift", "constant_offset", "piecewise_drift",
           "discontinuity", "insufficient_data")

PROFILES = ("dual_omni", "dual_cardioid")

SideWin = namedtuple("SideWin", "t_mid med floor voiced clip act quiet "
                                "gap loss loud")

_DEF = {
    "pair_win_s": 0.5,
    "pair_keep": 24,
    "pair_min_fr": 6,
    "pair_min_win": 3,
    "pair_dir_db": 1.5,
    "pair_rel_db": 2.0,
    "pair_stab": 0.7,
    "pair_clip_db": -1.0,
    "pair_ref_max": 6,
    "pair_fresh_s": 10.0,
    "pair_gap_s": 0.5,
    "pair_snr_db": 6.0,
    "pair_align_ms": 120.0,
    "pair_align_min_peak": 2.0,
    "pair_drift_ppm": 1000.0,
    "pair_align_tol_ms": 2.0,
    "pair_master": "a",

    "pair_ring_s": 5.0,
    "pair_wait_s": 0.5,
    "pair_gap_tol": 2.0,

    "pair_noise_ema": 0.05,
    "pair_noise_win_s": 8.0,
    "pair_noise_bias": 1.0,
    "pair_feat_max": 1,
    "pair_band_lo": 120.0,
    "pair_band_hi": 3600.0,
    "pair_lag_ms": 10.0,
    "pair_corr_min": 0.5,
    "pair_align_n": 3,
    "pair_align_tol": 12.0,
    "pair_phat_eps": 1e-3,
    "pair_peak_ratio": 2.0,
                                   # pair_align_min_peak
    "pair_pol_ratio": 1.2,
    "pair_ppm_step": 1.0,
    "pair_drift_min_s": 10.0,
    "pair_ppm_ring": 60,
    "pair_ppm_mad": 3.0,
    "pair_ppm_min": 4,
    "pair_ppm_max": 8,
    "pair_chain_n": 3,
    "pair_sep_ms": 3.0,
    "pair_prom_ms": 2.0,
    "pair_ppm_gate": 0.45,
    "pair_ppm_win": 1.0,
    "pair_ppm_overlap": 0.5,
    "pair_disc_samples": 100.0,
    "pair_slope_ppm": 4.0,
    "pair_ppm_lo": 2.0,
    "pair_fmax": 4000.0,
    "pair_spans": 64,

    "pair_profile": "dual_omni",
    "pair_vad_on_fr": 3,
    "pair_vad_off_fr": 8,
    "pair_stale_s": 1.0,
    "pair_gap_recent_s": 2.0,
    "pair_cardi_act_db": 6.0,
    "pair_cardi_quiet_db": 3.0,
    "pair_cardi_min_fr": 3,
    "pair_cardi_win": 2,
    "pair_q_min_fr": 3,
    "pair_iso_good_db": 12.0,
    "pair_iso_poor_db": 3.0,
    "pair_iso_ema": 0.15,
    "pair_iso_corr": 0.60,
    "pair_iso_corr_lo": 0.35,
    "pair_iso_spec": 0.75,
    "pair_iso_spec_lo": 0.55,
    "pair_iso_edge_ms": 120.0,
    "pair_iso_votes": 2,
    "pair_iso_voice_db": 6.0,
    "pair_pen_min": 0.50,
    "pair_pen_cap": 0.90,
    "pair_calib_fr": 8,
    "pair_calib_ema": 0.10,
    "pair_calib_n": 12,
    "pair_teach_flip": 1,

    "pair_iso_blend_hi": 0.6,

    "pair_pen_min_snr_db": 3.0,

    "pair_pen_step": 0.18,
    "pair_pen_damp": 0.6,
    "pair_pen_base": 0.45,
    "pair_pen_gain": 0.5,
    "pair_solo_base": 0.45,
    "pair_solo_step": 0.20,
    "pair_solo_marg_db": 24.0,
    "pair_blend_base": 0.6,
    "pair_blend_gain": 0.4,
    "pair_conf_cap": 0.75,
    "pair_calib_spread_ema": 0.2,
    "pair_calib_rel_db": 12.0,
    "pair_feat_cache": 64,
    "pair_cost_ema": 0.2,
}

def _middle(values):
    """Median of a non-empty list of finite physical measurements."""
    return _audio_rs.median(values) if _audio_rs else float(np.median(values))

def _peak_db(x) -> float:
    ""
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return 20.0 * math.log10(p) if p > 0.0 else -180.0

def _rms_db(x) -> float:
    ""
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return float(20.0 * np.log10(r + 1e-9))

def pa_time_ns(time_info):
    ""
    try:
        first = float(time_info.inputBufferAdcTime)
        current = float(getattr(time_info, "currentTime", first))
        if math.isfinite(first) and first > 0 and 0 <= current - first < 2:
            return round(first * 1e9)
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    for name in ("systemTime", "system_time", "hostTime", "host_time"):
        v = getattr(time_info, name, None)
        if v is None:
            continue
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv > 0:
            return iv
    return None

def _as_f32(block):
    ""
    if isinstance(block, (bytes, bytearray, memoryview)):
        try:
            a = np.frombuffer(bytes(block), dtype="<i2")
        except ValueError:
            return None
        return a.astype(np.float32) / 32768.0
    try:
        a = np.asarray(block)
    except (TypeError, ValueError):
        return None
    if a.dtype == np.int16:
        return np.array(a, dtype=np.float32).reshape(-1) / 32768.0
    if a.dtype.kind == "f":
        return np.array(a, dtype=np.float32).reshape(-1)
    return None

def _plain(obj):
    ""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*[_plain(v) for v in obj])
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_plain(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (set, frozenset)):
        return sorted(_plain(v) for v in obj)
    return str(obj)

def _seg_at(segs: list, t_local: float) -> tuple[float, float]:
    ""
    if not segs:
        return 1.0, 0.0
    k = bisect.bisect_right([s[0] for s in segs], float(t_local))
    s = segs[max(0, k - 1)]
    return float(s[1]), float(s[2])

def _seg_to_local(segs: list, t_global: float) -> float:
    ""
    if not segs:
        return float(t_global)
    for (u0, a, b) in reversed(segs):
        if a * u0 + b <= float(t_global):
            return (float(t_global) - b) / a
    (u0, a, b) = segs[0]
    return (float(t_global) - b) / a

class TimeMap:
    ""

    def __init__(self, sr: float = SR, identity: bool = False):
        self.sr = float(sr)
        self.identity = bool(identity)
        self.seg: list[tuple[float, float, float]] = []

    def set(self, t_local: float, a: float, b: float) -> None:
        ""
        s = (float(t_local), float(a), float(b))
        while self.seg and self.seg[-1][0] >= s[0]:
            self.seg.pop()
        self.seg.append(s)
        if len(self.seg) > 32:
            self.seg = self.seg[-32:]

    def snapshot(self) -> list:
        ""
        return list(self.seg)

    def at(self, t_local: float) -> tuple[float, float]:
        ""
        if self.identity or not self.seg:
            return 1.0, 0.0
        k = bisect.bisect_right([s[0] for s in self.seg], float(t_local))
        s = self.seg[max(0, k - 1)]
        return s[1], s[2]

    def to_global(self, t_local: float, n: int = 0):
        ""
        a, b = self.at(t_local)
        g0 = a * float(t_local) + b
        return g0, g0 + a * n / self.sr

    def to_local(self, t_global: float) -> float:
        ""
        if self.identity or not self.seg:
            return float(t_global)
        for (u0, a, b) in reversed(self.seg):
            if a * u0 + b <= float(t_global):
                return (float(t_global) - b) / a
        (u0, a, b) = self.seg[0]
        return (float(t_global) - b) / a

class PairEngine:
    ""

    def __init__(self, cfg: dict | None = None, sr: int = SR,
                 frame: int = FRAME, *, history_s: float = 0.):
        ""
        c = dict(_DEF)
        for k, v in (cfg or {}).items():
            if k in c and v is not None:
                c[k] = v
        self.cfg = c

        def num(k: str, lo: float, hi: float) -> float:
            ""
            try:
                f = float(c[k])
            except (TypeError, ValueError):
                f = float(_DEF[k])
            if not math.isfinite(f):
                f = float(_DEF[k])
            return min(hi, max(lo, f))

        self.sr = max(1000.0, float(sr))
        self.frame = max(8, int(frame))
        self.win_s = num("pair_win_s", 0.05, 10.0)
        self.keep = int(num("pair_keep", 2, 4096))
        # Closed windows contain scalar measurements, never microphone PCM.
        # A slow decoder may need a decision for the start of a long turn.
        if history_s > 0:
            self.keep = max(self.keep, min(4096, math.ceil(history_s / self.win_s)))
        self.min_fr = int(num("pair_min_fr", 1, 1000))
        self.min_win = int(num("pair_min_win", 1, 1000))
        self.dir_db = num("pair_dir_db", 0.01, 60.0)
        self.rel_db = num("pair_rel_db", 0.01, 96.0)
        self.stab = num("pair_stab", 0.05, 1.0)
        self.clip_db = num("pair_clip_db", -96.0, 0.0)
        self.ref_max = int(num("pair_ref_max", 1, 64))
        self.fresh_s = num("pair_fresh_s", 0.5, 3600.0)
        self.gap_s = num("pair_gap_s", 0.05, 60.0)
        self.snr_db = num("pair_snr_db", 0.5, 60.0)
        self.align_ms = num("pair_align_ms", 1.0, 500.0)
        self.peak_ratio = num("pair_align_min_peak", 1.05, 100.0)
        self.drift_lim = num("pair_drift_ppm", 1.0, 5000.0)
        self.align_tol_ms = num("pair_align_tol_ms", 0.05, 100.0)
        self.master = (c["pair_master"] if c["pair_master"] in SIDES
                       else "a")
        self.wait_s = num("pair_wait_s", 0.0, 10.0)
        self.gap_tol = num("pair_gap_tol", 1.5, 100.0)
        self.noise_ema = num("pair_noise_ema", 1e-3, 0.5)

        self.noise_win = num("pair_noise_win_s", 1.0, 120.0)
        self.noise_n = max(8, int(self.noise_win * self.sr / self.frame))
        self.noise_bias = num("pair_noise_bias", 0.0, 12.0)
        self.silence_db = -100.0
        self.feat_max = int(num("pair_feat_max", 0, 64))
        self.band_lo = num("pair_band_lo", 20.0, 20000.0)
        self.band_hi = num("pair_band_hi", 20.0, 20000.0)
        if self.band_hi <= self.band_lo:
            self.band_lo = float(_DEF["pair_band_lo"])
            self.band_hi = float(_DEF["pair_band_hi"])
        self.lag_ms = num("pair_lag_ms", 0.1, 100.0)
        self.corr_min = num("pair_corr_min", 0.0, 1.0)
        self.align_n = int(num("pair_align_n", 2, 64))
        self.align_tol = num("pair_align_tol", 0.5, 1000.0)
        self.phat_eps = num("pair_phat_eps", 1e-6, 1.0)
        self.pol_ratio = num("pair_pol_ratio", 1.0, 100.0)
        self.ppm_step = num("pair_ppm_step", 0.2, 60.0)
        self.drift_min_s = num("pair_drift_min_s", 1.0, 600.0)
        self.ppm_ring = int(num("pair_ppm_ring", 8, 4096))
        self.ppm_mad = num("pair_ppm_mad", 0.5, 100.0)
        self.ppm_min = int(num("pair_ppm_min", 2, 256))
        self.ppm_max = int(num("pair_ppm_max", self.ppm_min, 256))
        self.chain_n = int(num("pair_chain_n", 1, self.ppm_max))
        self.sep_samp = max(4, int(round(num("pair_sep_ms", 0.5, 50.0)
                                         / 1000.0 * self.sr)))
        self.prom_samp = max(2, int(round(num("pair_prom_ms", 0.5, 50.0)
                                          / 1000.0 * self.sr)))
        self.ppm_gate = num("pair_ppm_gate", 0.0, 1.0)
        self.ppm_overlap = num("pair_ppm_overlap", 0.1, 0.9)
        self.disc_samp = num("pair_disc_samples", 1.0, 100000.0)
        self.slope_ppm = num("pair_slope_ppm", 0.1, 1000.0)
        self.ppm_lo = num("pair_ppm_lo", 0.0, 1000.0)
        self.fmax = num("pair_fmax", 50.0, 20000.0)
        self.spans_n = int(num("pair_spans", 4, 4096))
        self.align_s = self.align_ms / 1000.0
        self.lag_samp = int(self.lag_ms / 1000.0 * self.sr)
        self.align_samp = int(self.align_s * self.sr)

        self.est_win0 = min(2.0, max(self.win_s,
                                     num("pair_ppm_win", 0.5, 2.0)))

        self.est_min = max(self.win_s, 2.0 * self.align_s
                           + 4.0 * self.frame / self.sr)
        self.est_win0 = min(2.0, max(self.est_win0, self.est_min))
        self.est_win = self.est_win0
        self.ring_n = int(max(num("pair_ring_s", 1.0, 60.0),
                              self.est_win0 + 2.0 * self.align_s + 0.30)
                          * self.sr / self.frame) + 2

        self.vad_on_fr = int(num("pair_vad_on_fr", 1, 64))
        self.vad_off_fr = int(num("pair_vad_off_fr", 1, 512))
        self.stale_s = num("pair_stale_s", 0.05, 60.0)
        self.gap_recent_s = num("pair_gap_recent_s", 0.1, 60.0)
        self.act_db = num("pair_cardi_act_db", 0.5, 60.0)
        self.quiet_db = num("pair_cardi_quiet_db", 0.5, 60.0)
        self.cardi_fr = int(num("pair_cardi_min_fr", 1, 1000))
        self.cardi_win = int(num("pair_cardi_win", 1, 64))
        self.q_min_fr = int(num("pair_q_min_fr", 1, 1000))
        self.iso_good_db = num("pair_iso_good_db", 1.0, 96.0)
        self.iso_poor_db = num("pair_iso_poor_db", 0.5, 96.0)
        if self.iso_poor_db >= self.iso_good_db:
            self.iso_poor_db = float(_DEF["pair_iso_poor_db"])
            self.iso_good_db = float(_DEF["pair_iso_good_db"])
        self.iso_ema = num("pair_iso_ema", 0.01, 1.0)
        self.iso_corr = num("pair_iso_corr", 0.05, 1.0)
        self.iso_corr_lo = num("pair_iso_corr_lo", 0.0, 1.0)
        self.iso_spec = num("pair_iso_spec", 0.05, 1.0)
        self.iso_spec_lo = num("pair_iso_spec_lo", 0.0, 1.0)
        self.iso_edge_ms = num("pair_iso_edge_ms", 1.0, 2000.0)
        self.iso_votes = int(num("pair_iso_votes", 2, 4))
        self.iso_voice_db = num("pair_iso_voice_db", 0.5, 60.0)
        self.pen_min = num("pair_pen_min", 0.05, 1.0)
        self.pen_cap = num("pair_pen_cap", 0.1, 1.0)
        self.calib_fr = int(num("pair_calib_fr", 4, 4096))
        self.calib_ema = num("pair_calib_ema", 0.005, 1.0)
        self.calib_n = int(num("pair_calib_n", 1, 1024))
        self.teach_flip = int(num("pair_teach_flip", 1, 16))
        self.iso_blend_hi = num("pair_iso_blend_hi", 0.0, 1.0)
        self.pen_min_snr_db = num("pair_pen_min_snr_db", 0.0, 60.0)
        self.pen_step = num("pair_pen_step", 0.01, 1.0)
        self.pen_damp = num("pair_pen_damp", 0.05, 1.0)
        self.pen_base = num("pair_pen_base", 0.0, 1.0)
        self.pen_gain = num("pair_pen_gain", 0.0, 4.0)
        self.solo_base = num("pair_solo_base", 0.0, 1.0)
        self.solo_step = num("pair_solo_step", 0.0, 1.0)
        self.solo_marg_db = num("pair_solo_marg_db", 1.0, 96.0)
        self.blend_base = num("pair_blend_base", 0.0, 1.0)
        self.blend_gain = num("pair_blend_gain", 0.0, 1.0)
        self.conf_cap = num("pair_conf_cap", 0.05, 1.0)
        self.spread_ema = num("pair_calib_spread_ema", 0.01, 1.0)

        self.calib_rel_db = num("pair_calib_rel_db", 1.0, 96.0)
        self.feat_cache = int(num("pair_feat_cache", 4, 4096))
        self.cost_ema = num("pair_cost_ema", 0.01, 1.0)
        self.profile = (str(c["pair_profile"]).strip().lower()
                        if str(c["pair_profile"]).strip().lower() in PROFILES
                        else "dual_omni")
        self._cal = self._new_cal()
        self._iso = {"blend": 0.5, "n": 0, "gain_min": None,
                     "code": "warmup"}
        self._cost = {}
        self._cost_reset()

        self._lock = threading.RLock()
        self._side = {s: self._new_side(s) for s in SIDES}
        self._open: dict[int, dict] = {}
        self._w = deque(maxlen=self.keep)
        self._refs = deque(maxlen=self.ref_max)
        self._off: dict[str, float] = {}
        self._role_side: dict[str, str] = {}
        self._feat: dict[int, dict | None] = {}
        self._shifts = deque(maxlen=self.ppm_ring)
        self._skew = 0.0
        self._spread_ms = 0.0
        self._ppm_ac = None
        self.calibrated = False
        self._late = 0
        self._closed = 0
        self._chain_t = None
        self._add_err = 0
        self._cdbs: deque = deque(maxlen=4)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _new_side(self, side: str) -> dict:
        ""
        return {
            "ring": (_audio_rs.PcmRing(self.ring_n) if _audio_rs else deque(maxlen=self.ring_n)),  # (t_mono, u_local, pcm)
            "seq": 0,
            "s_idx": 0,
            "sr_meas": None,
            "last_t": None,
            "last_n": 0,
            "last_u": None,
            "gaps": 0,
            "gap_streak": 0,
            "gap_streak_s": 0.0,
            "loss": False,
            "gap_live": False,
            "rec_t": None,
            "dup": 0,
            "last_seq": None,
            "bad_form": 0,
            "empty": 0,
            "non_finite": 0,
            "restart": 0,
            "floor": None,
            "lv": (_audio_rs.Levels(self.noise_n) if _audio_rs else deque(maxlen=self.noise_n)),
            "floor_min": None,
            "clip_run": 0,
            "voiced": 0,
            "buf": np.zeros(0, dtype=np.float32),
            "spans": deque(maxlen=self.spans_n),
            "map": TimeMap(self.sr, identity=(side == self.master)),
            "clk_act": 0.0,
            "clk_seg": None,
            "clk_end": None,
            "clean_act": None,
            "ppm_est": deque(maxlen=self.ppm_ring),
            "ppm": None,
            "disp": None,
            "cls": "insufficient_data",
            "est_u": None,
            "est_act": 0.0,
            "est_n": 0,
            "hw_ok": False,
            "hw_bad": 0,
            "hw_n": 0,
            "hw_off": None,
            "hw_step": 0.0,
            "disc_t": None,

            "sp_state": False,
            "sp_run": 0,
            "sp_off": 0,
            "sp_t": None,
            "sp_on_t": None,
            "sp_end_t": None,
            "lv_last": None,
            "pk_last": None,
            "fr_last": None,
            "gap_last": None,
            "fring": deque(maxlen=self.keep),
        }

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def add(self, side: str, t_mono: float, block, t_hw=None,
            seq=None) -> bool:
        """Submit a PCM block on the caller's clock."""
        return self._ingest(side, t_mono, block, t_hw, seq)

    def add_live(self, side, t_mono, block, t_hw=None, *, discontinuity=False):
        return self._ingest(side, t_mono, block, t_hw, None, discontinuity, True)

    def _ingest(self, side, t_mono, block, t_hw, seq, discontinuity=False, live=False):
        ""
        t0 = time.perf_counter()
        st = self._side.get(side)
        if st is None:
            return False
        try:
            arr = _as_f32(block)
            if arr is None:
                st["bad_form"] += 1
                return False
            n = int(arr.size)
            if n <= 0:
                st["empty"] += 1
                return False
            if not (_audio_rs.valid(arr) if _audio_rs else bool(np.all(np.isfinite(arr)))):
                st["non_finite"] += 1
                return False
            t = float(t_mono)
            if not math.isfinite(t):
                st["bad_form"] += 1
                return False
            hw = t_hw if isinstance(t_hw, (int, float)) else pa_time_ns(t_hw)
            with self._lock:
                return self._add_locked(st, side, t, arr, n, hw, seq, discontinuity, live)
        except Exception:
            self._add_err += 1
            return False
        finally:
            self._cost_add("add", time.perf_counter() - t0)

    def _add_locked(self, st: dict, side: str, t: float, arr, n: int,
                    hw, seq=None, discontinuity=False, live=False) -> bool:
        ""
        si = 0 if side == "a" else 1
        if discontinuity:
            st["hw_off"] = None
            st["hw_bad"] = st["hw_n"] = 0
            st["hw_ok"] = False
            self._cal = self._new_cal()
        u = t - n / self.sr if discontinuity else self._local_u(st, t, n, hw)
        last = st["last_t"]
        if last is None:
            st["clk_seg"] = u
            st["clk_end"] = u + n / self.sr
        elif discontinuity or t < last - 1e-9:

            self._restart(st, side, si, t, u, n)
        else:
            if seq is not None and st["last_seq"] is not None \
                    and int(seq) == st["last_seq"] \
                    and abs(t - last) < 1e-9:
                st["dup"] += 1
                return False
            dt = t - last
            exp = st["last_n"] / self.sr
            if dt > exp * self.gap_tol:
                self._gap(st, side, si, t, u, n, dt - exp)
            else:

                st["gap_live"] = False
                if st["rec_t"] is not None and \
                        t - st["rec_t"] >= self.gap_s:
                    st["loss"] = False
            if dt > 1e-9:
                r = st["last_n"] / dt
                st["sr_meas"] = (r if st["sr_meas"] is None
                                 else st["sr_meas"]
                                 + 0.05 * (r - st["sr_meas"]))
        if seq is not None:
            st["last_seq"] = int(seq)
        self._bump("blocks")
        st["ring"].append((t, u, arr))
        st["s_idx"] += n
        st["seq"] += 1
        st["last_t"] = t
        st["last_n"] = n
        st["last_u"] = u
        st["clk_end"] = u + n / self.sr
        self._span_add(st, t, u, n)
        # Keep local PCM spans for drift measurement. Align level windows
        # and BOTH ASR queues to the same clock, slewing on recalibration.
        end = t
        if live:
            target = st["map"].to_global(t, 0)[0] - t if self.calibrated else 0.
            prev = st.get("correction", 0.)
            step = min(.002, .1 * n / self.sr)
            correction = 0. if discontinuity else prev + max(-step, min(step, target - prev))
            st["correction"] = correction
            st["settling"] = abs(correction - target) > .004
            end += correction
            st["aligned_end"] = end
        self._frames(st, si, end, arr, n)
        self._clock_step(st, side, u, n)
        return True

    def aligned_end(self, side, default):
        with self._lock:
            return self._side[side].get("aligned_end", default)

    def _local_u(self, st: dict, t: float, n: int, hw) -> float:
        ""
        exp = n / self.sr
        if hw is None:
            return t - exp
        st["hw_n"] += 1
        if st["hw_off"] is None:
            st["hw_off"] = (t - exp) - hw * 1e-9
            st["hw_ok"] = True
            st["hw_step"] = exp
        u = hw * 1e-9 + st["hw_off"]
        if st["last_u"] is not None:
            d = u - st["last_u"]
            if d < -1e-6 or d > 2.0 * exp:
                st["hw_bad"] += 1
                st["hw_ok"] = st["hw_bad"] * 5 <= st["hw_n"]
                return t - exp
            st["hw_step"] += 0.05 * (d - st["hw_step"])
            if abs(st["hw_step"] - exp) > 0.2 * exp:
                st["hw_bad"] += 1
                st["hw_ok"] = st["hw_bad"] * 5 <= st["hw_n"]
                return t - exp
        if st["hw_bad"] * 5 > st["hw_n"]:
            st["hw_ok"] = False
            return t - exp
        return u

    def _restart(self, st: dict, side: str, si: int, t: float, u: float,
                 n: int) -> None:
        ""
        st["restart"] += 1
        st["gaps"] += 1
        st["gap_streak"] += 1
        st["gap_live"] = True
        st["gap_last"] = t
        st["rec_t"] = t
        st["ring"].clear()
        st["buf"] = np.zeros(0, dtype=np.float32)
        st["spans"].clear()
        st["clk_act"] = 0.0
        st["clk_seg"] = u
        st["clk_end"] = u + n / self.sr
        st["est_u"] = None
        st["est_act"] = 0.0
        st["est_n"] = 0
        st["ppm_est"].clear()
        st["ppm"] = None
        st["disp"] = None
        st["cls"] = "discontinuity"
        st["clean_act"] = None
        st["disc_t"] = t
        st["floor"] = None
        st["lv"].clear()
        st["floor_min"] = None
        self._reset_calib(side, u)
        rec = self._rec(int((t - n / self.sr) // self.win_s))
        rec["gap"][si] = True

    def _reset_calib(self, side: str, u: float) -> None:
        ""
        self.calibrated = False
        self._skew = 0.0
        self._spread_ms = 0.0
        self._ppm_ac = None
        self.est_win = self.est_win0
        self._shifts.clear()
        self._resync_map(self._other(), u)

    def _span_add(self, st: dict, t: float, u: float, n: int) -> None:
        ""
        g0, g1 = t - n / self.sr, t
        u0, u1 = u, u + n / self.sr
        sp = st["spans"]
        tol = 0.5 * n / self.sr
        if sp and g0 <= sp[-1][1] + tol:

            if g1 > sp[-1][1]:
                sp[-1][1] = g1
            if u1 > sp[-1][3]:
                sp[-1][3] = u1
        else:
            sp.append([g0, g1, u0, u1])

    def _gap(self, st: dict, side: str, si: int, t: float, u: float,
             n: int, miss: float) -> None:
        ""
        st["gaps"] += 1
        if not st["gap_live"]:
            st["gap_streak"] = 0
            st["gap_streak_s"] = 0.0
        st["gap_live"] = True
        st["gap_last"] = t
        st["clean_act"] = None
        st["rec_t"] = t
        st["gap_streak"] += 1
        st["gap_streak_s"] += max(0.0, miss)
        if st["clk_seg"] is not None and st["clk_end"] is not None:
            st["clk_act"] += max(0.0, st["clk_end"] - st["clk_seg"])
        st["clk_seg"] = u
        big = st["gap_streak_s"] >= self.gap_s
        if big:
            st["loss"] = True
            st["disc_t"] = t
            st["cls"] = "discontinuity"
            st["ppm_est"].clear()
            st["ppm"] = None
            st["disp"] = None
            self._reset_calib(side, u)
        rec = self._rec(int((t - n / self.sr) // self.win_s))
        rec["gap"][si] = True
        rec["loss"][si] = bool(st["loss"])

    def _resync_map(self, side: str, u: float) -> None:
        ""
        mp = self._side[side]["map"]
        if mp.identity:
            return
        mp.set(u, 1.0, 0.0)

    def _rec(self, key: int) -> dict:
        ""
        rec = self._open.get(key)
        if rec is None:
            rec = self._open[key] = {
                "fr": [0, 0], "db": [[], []], "clip": [0, 0], "ns": [0, 0],
                "fl": [0.0, 0.0], "fln": [0, 0], "gap": [False, False],
                "loss": [False, False], "late": [False, False],
                "on": [None, None], "off": [None, None],
                "al": [0.0, 0.0], "aln": [0, 0]}
        return rec

    def _frames(self, st: dict, si: int, t: float, arr, n: int) -> None:
        ""
        buf = st["buf"]
        head = int(buf.size)
        buf = np.concatenate([buf, arr]) if buf.size else arr
        nfull = int(buf.size // self.frame)
        base = t - buf.size / self.sr
        last_key = self._w[-1][KEY] if self._w else None
        fr = self.frame
        for j in range(nfull):
            f0 = j * fr
            seg = buf[f0:f0 + fr]
            lv = st["lv"]
            native = not isinstance(lv, deque)
            if native:
                db, pk, floor, voiced = lv.analyze(
                    seg, self.silence_db, self.noise_bias, self.noise_ema, self.snr_db, st["floor"])
                st["floor"] = floor
            else:
                db = _rms_db(seg)
                pk = _peak_db(seg)
            fs = base + f0 / self.sr
            key = int(fs // self.win_s)
            known = key in self._open
            rec = self._rec(key)
            if not known and last_key is not None and key <= last_key:
                self._late += 1
                rec["late"][si] = True
            rec["fr"][si] += 1
            rec["ns"][si] += fr - (head if j == 0 and head < fr else 0)
            if pk >= self.clip_db:
                st["clip_run"] += 1
                if st["clip_run"] >= 2:
                    rec["clip"][si] += 1
            else:
                st["clip_run"] = 0
            f = st["floor"]
            if db >= self.silence_db:

                rec["al"][si] += db
                rec["aln"][si] += 1

                if not native:
                    lv.append(db)
                if st["floor_min"] is None or db < st["floor_min"]:
                    st["floor_min"] = db
                if len(lv) >= 8:
                    if not native:
                        a = np.fromiter(lv, dtype=np.float64)
                        k = max(1, a.size // 10)
                        nf = float(np.partition(a, k)[:k].mean()) \
                            + self.noise_bias
                        st["floor"] = nf if f is None else \
                            f + self.noise_ema * (nf - f)
                    rec["fl"][si] += st["floor"]
                    rec["fln"][si] += 1
            fe = fs + self.frame / self.sr
            st["lv_last"] = db
            st["pk_last"] = pk
            st["fr_last"] = fe
            if not native:
                voiced = st["floor"] is not None and db > st["floor"] + self.snr_db
            if voiced:
                rec["db"][si].append(db)
                st["voiced"] += 1

                st["sp_run"] += 1
                st["sp_off"] = 0
                st["sp_t"] = fs
                if rec["on"][si] is None:
                    rec["on"][si] = fs
                rec["off"][si] = fe
                if st["sp_run"] >= self.vad_on_fr:
                    if not st["sp_state"]:
                        st["sp_on_t"] = fs
                    st["sp_state"] = True
            else:
                st["sp_run"] = 0
                st["sp_off"] += 1
                if st["sp_state"] and st["sp_off"] >= self.vad_off_fr:
                    st["sp_state"] = False
                    st["sp_end_t"] = st["sp_t"]
        st["buf"] = buf[nfull * fr:]

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _clk_act(self, st: dict, u: float) -> float:
        ""
        seg = st["clk_seg"]
        if seg is None:
            return float(st["clk_act"])
        end = st["clk_end"] if st["clk_end"] is not None else u
        return float(st["clk_act"]) + max(0.0, end - seg)

    def _set_cls(self, st: dict, cls: str) -> None:
        ""
        if cls in CLASSES:
            st["cls"] = cls

    def _cure(self, st: dict, act: float, cls: str) -> None:
        ""
        if st["cls"] in ("discontinuity", "piecewise_drift"):
            if st["gap_live"]:
                st["clean_act"] = None
            elif st["clean_act"] is None:
                st["clean_act"] = act
            elif act - st["clean_act"] >= self.drift_min_s:
                self._set_cls(st, cls)
                st["clean_act"] = None
            return
        self._set_cls(st, cls)

    def _clock_step(self, st: dict, side: str, u: float, n: int) -> None:
        ""
        act = self._clk_act(st, u)
        if st["est_u"] is None:
            st["est_u"] = u
            st["est_act"] = act
            st["est_n"] = st["s_idx"]
            return
        el = act - st["est_act"]
        if el < 0.0:

            st["est_act"] = act
            st["est_n"] = st["s_idx"]
            return
        if el < self.ppm_step:
            return
        ns = st["s_idx"] - st["est_n"]
        if ns >= self.frame and el <= 2.0 * self.ppm_step:
            st["ppm_est"].append((ns / (el * self.sr) - 1.0) * 1e6)
        st["est_u"] = u
        st["est_act"] = act
        st["est_n"] = st["s_idx"]
        prev = st["ppm"]
        if act < self.drift_min_s:

            st["ppm"] = None
            st["disp"] = None
            self._cure(st, act, "insufficient_data")
            return
        ppm, disp, cls = self._robust_ppm(st)
        if disp is not None and disp > 50.0:

            st["ppm"] = None
            st["disp"] = disp
        else:
            st["ppm"] = ppm
            st["disp"] = disp
        self._cure(st, act, cls)
        if ppm is not None and prev is not None \
                and abs(ppm - prev) >= self.slope_ppm:
            self._set_cls(st, "piecewise_drift")
            self._resync_map(side, u)

    def _robust_ppm(self, st: dict):
        ""
        xs = list(st["ppm_est"])
        if len(xs) < 3:
            return None, None, "insufficient_data"
        if _audio_rs is not None:
            ppm, mad = _audio_rs.drift(xs, self.ppm_mad)
        else:
            m = float(np.median(xs))
            mad = float(np.median(np.abs(np.asarray(xs) - m)))
            keep = [x for x in xs if abs(x - m)
                    <= self.ppm_mad * (1.4826 * mad + 1e-9)]
            ppm = float(np.median(keep)) if keep else m
        disp = mad
        cls = "clock_drift" if abs(ppm) >= self.ppm_lo else "constant_offset"
        return ppm, disp, cls

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def map_local_to_global(self, side: str, t: float, n: int = 0):
        ""
        st = self._side.get(side)
        if st is None:
            return (float(t), float(t) + n / self.sr)
        return st["map"].to_global(t, n)

    def map_global_to_local(self, side: str, t: float) -> float:
        ""
        st = self._side.get(side)
        if st is None:
            return float(t)
        return st["map"].to_local(t)

    def _other(self) -> str:
        ""
        return "b" if self.master == "a" else "a"

    def _gtimes(self, side: str, ta: float, tb: float, mapped: bool = True):
        ""
        st = self._side[side]
        if hasattr(st["ring"], "window"):
            with self._lock:
                segs = st["map"].snapshot() if mapped and side != self.master else []
                window = st["ring"].window(ta, tb, self.sr, segs)
            return window.arrays()
        with self._lock:
            blocks = list(st["ring"])
            segs = st["map"].snapshot()
        res = side != self.master and mapped
        if res:
            la, lb = _seg_to_local(segs, ta), _seg_to_local(segs, tb)
        else:
            la, lb = ta, tb
        xs, ts = [], []
        prev_t = None
        for (_t, u, blk) in blocks:
            n = blk.size
            s0 = u
            if s0 >= lb or s0 + n / self.sr <= la:
                continue
            a, b = _seg_at(segs, s0) if res else (1.0, 0.0)
            tt = a * (s0 + np.arange(n, dtype=np.float64) / self.sr) + b
            if prev_t is not None and float(tt[0]) <= prev_t:
                continue
            prev_t = float(tt[-1])
            xs.append(blk)
            ts.append(tt)
        if not xs:
            return None, None
        return (np.concatenate(xs).astype(np.float64),
                np.concatenate(ts))

    def _covered(self, side: str, ta: float, tb: float) -> bool:
        ""
        with self._lock:
            sp = list(self._side[side]["spans"])
        for (g0, g1, _u0, _u1) in sp:
            if g0 <= ta + 1e-9 and g1 >= tb - 1e-9:
                return True
        return False

    def _pair_at(self, t0: float, L: float, mapped: bool = True):
        ""
        t1 = t0 + L
        xa, ta = self._gtimes(self.master, t0, t1)
        if xa is None:
            return None
        keep = (ta >= t0) & (ta <= t1)
        xa, ta = xa[keep], ta[keep]
        if xa.size < 4 * self.frame:
            return None
        oth = self._other()
        if not self._covered(oth, t0, t1):
            return None
        pad = 0.002
        xb, tb = self._gtimes(oth, t0 - pad, t1 + pad, mapped=mapped)
        if xb is None:
            return None
        eps = 0.25 * self.frame / self.sr
        if tb[0] > ta[0] + eps or tb[-1] < ta[-1] - eps:
            return None
        if _audio_rs is not None:
            return xa, _audio_rs.interpolate(ta, tb, xb)
        return xa, np.interp(ta, tb, xb)

    def _pair(self, key: int):
        ""
        return self._pair_at(key * self.win_s, self.win_s)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def close_windows(self, t_now: float) -> int:
        ""
        t0 = time.perf_counter()
        t = float(t_now)
        with self._lock:
            keys = []
            for k, rec in self._open.items():
                margin = self.wait_s * (2.0 if any(rec["late"]) else 1.0)
                if (k + 1) * self.win_s + margin <= t:
                    keys.append(k)
            recs = [(k, self._open.pop(k)) for k in keys]
            lim = int(t // self.win_s) - self.keep
            for k in list(self._open):
                if k < lim:
                    del self._open[k]

        with self._lock:
            jobs = []
            for k, rec in recs:
                prev = None
                for i in range(len(self._w) - 1, -1, -1):
                    if self._w[i][KEY] == k:
                        prev = self._w[i]
                        del self._w[i]
                        self._closed -= 1
                        break
                cdb = None
                for j in range(len(self._cdbs)):
                    if self._cdbs[j][0] == k:
                        cdb = self._cdbs[j]
                        del self._cdbs[j]
                        break
                jobs.append((k, rec, prev, cdb))
        built = [self._close_calc(k, rec, prev, cdb)
                 for (k, rec, prev, cdb) in jobs]
        done = 0
        with self._lock:
            for (rec3, wins, cdb) in built:
                self._w.append(rec3)
                for i, s in enumerate(SIDES):
                    self._side[s]["fring"].append(wins[i])
                if cdb is not None:
                    self._cdbs.append(cdb)
                done += 1
            self._closed += done
        for (rec3, wins, cdb) in built:
            self._cal_tick(rec3)
        self._bump("windows", done)
        self._chain_tick(t)
        self._cost_add("close", time.perf_counter() - t0)
        return done

    def _close_calc(self, key: int, rec: dict, prev, cdb) -> tuple:
        ""
        dbs = [list(rec["db"][0]), list(rec["db"][1])]
        fr = list(rec["fr"])
        clip = list(rec["clip"])
        ns = list(rec["ns"])
        sh = [float(rec["fl"][0]), float(rec["fl"][1])]
        fln = list(rec["fln"])
        gap = list(rec["gap"])
        loss = list(rec["loss"])
        late = any(rec["late"])
        on = [rec["on"][0], rec["on"][1]]
        off = [rec["off"][0], rec["off"][1]]
        al = [float(rec["al"][0]), float(rec["al"][1])]
        aln = list(rec["aln"])

        if prev is not None:
            late = True
            fr = [fr[0] + prev[FRA], fr[1] + prev[FRB]]
            clip = [clip[0] + prev[CLIPA], clip[1] + prev[CLIPB]]
            ns = [ns[0] + prev[NSA], ns[1] + prev[NSB]]
            sh = [sh[0] + (prev[FLA] * prev[FRA] if prev[FLA] is not None
                           else 0.0),
                  sh[1] + (prev[FLB] * prev[FRB] if prev[FLB] is not None
                           else 0.0)]
            fln = [fln[0] + prev[FRA], fln[1] + prev[FRB]]
            al = [al[i2] + (prev[LEVA + i2] * prev[FRA + i2]
                            if prev[LEVA + i2] is not None else 0.0)
                  for i2 in (0, 1)]
            aln = [aln[i2] + prev[FRA + i2] for i2 in (0, 1)]
            for i2 in (0, 1):
                po = prev[ONA + i2]
                pf = prev[OFFA + i2]
                if po is not None:
                    on[i2] = po if on[i2] is None else min(on[i2], po)
                if pf is not None:
                    off[i2] = pf if off[i2] is None else max(off[i2], pf)
        if cdb is not None:
            (_k0, d0, d1, g0, g1, l0, l1) = cdb
            dbs = [dbs[0] + list(d0), dbs[1] + list(d1)]
            gap = [gap[0] or g0, gap[1] or g1]
            loss = [loss[0] or l0, loss[1] or l1]
        med = []
        for si in (0, 1):
            med.append(_middle(dbs[si]) if len(dbs[si])
                       >= self.min_fr else None)
        d = (med[0] - med[1]) if med[0] is not None and med[1] is not None \
            else None
        vo = [len(x) for x in dbs]
        msh = [(sh[i] / fln[i] if fln[i] else None) for i in (0, 1)]
        rec2 = {"fr": fr, "db": dbs, "clip": clip, "gap": gap, "loss": loss}
        reason, done = self._reason(rec2, fr, vo)

        lev_all = [((al[i] / aln[i]) if aln[i] else None) for i in (0, 1)]
        act = []
        qui = []
        for i in (0, 1):
            act.append(bool(vo[i] >= self.cardi_fr and med[i] is not None
                            and msh[i] is not None
                            and med[i] - msh[i] >= self.act_db))
            qui.append(bool(fr[i] > 0 and lev_all[i] is not None
                            and med[1 - i] is not None
                            and lev_all[i] + self.quiet_db <= med[1 - i]
                            and not gap[i] and not loss[i]))

        own = [bool(med[i] is not None and lev_all[1 - i] is not None
                    and med[i] >= lev_all[1 - i] + self.quiet_db)
               for i in (0, 1)]
        on = [on[i] if own[i] else None for i in (0, 1)]
        off = [off[i] if own[i] else None for i in (0, 1)]
        rec3 = (key, (key + 0.5) * self.win_s, d, med[0], med[1],
                fr[0], fr[1], vo[0], vo[1], ns[0], ns[1],
                clip[0], clip[1], msh[0], msh[1],
                1 if late else 0, done, reason,
                on[0], on[1], off[0], off[1], gap[0], gap[1],
                loss[0], loss[1], act[0], act[1], qui[0], qui[1],
                lev_all[0], lev_all[1])
        wins = [SideWin(rec3[TMID], med[i], msh[i], vo[i], clip[i],
                        act[i], qui[i], gap[i], loss[i], lev_all[i])
                for i in (0, 1)]

        return (rec3, wins, (key, dbs[0], dbs[1], gap[0], gap[1],
                             loss[0], loss[1]))

    def _reason(self, rec: dict, fr: list, vo: list) -> tuple[str, bool]:
        ""
        for i, s in enumerate(SIDES):
            if fr[i] == 0:
                return f"no-data:{s}", False
        for i, s in enumerate(SIDES):
            if rec["loss"][i]:
                return f"loss:{s}", False
        for i, s in enumerate(SIDES):
            if vo[i] == 0:
                return f"silent:{s}", False
        for i, s in enumerate(SIDES):
            if vo[i] < self.min_fr:
                return f"unmeasured:{s}", False
        for i, s in enumerate(SIDES):
            if rec["clip"][i]:
                return f"clip:{s}", False
        for i, s in enumerate(SIDES):
            if rec["gap"][i]:
                return f"gap:{s}", False
        return "ok", True

    def pair_windows(self):
        ""
        base = self._ref_d()
        out = []
        for w in self._w:
            if w[DONE] and w[D] is not None:
                out.append(PairWindow(
                    key=w[KEY], t_mid=w[TMID], d=w[D],
                    rel=(float(w[D]) - base) if base is not None else None,
                    med_a=w[MEDA], med_b=w[MEDB], n_a=w[VOA], n_b=w[VOB],
                    clip_a=w[CLIPA], clip_b=w[CLIPB], reason=w[RSN]))
        return out

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _gcc_peak(self, x, y, wide: bool = False) -> dict:
        ""
        out = {"lag": None, "conf": 0.0, "ok": False, "polarity": 1,
               "peak": 0.0, "ratio": 0.0, "height": 0.0}
        self._bump("gcc")
        self._bump("fft", 3)
        win = int(min(x.size, y.size))
        ml = self.align_samp if wide else self.lag_samp
        ml = max(1, min(ml, win // 2))
        if win < 2 * ml + 4 * self.frame:
            return out
        nfft = 1 << (win + 2 * ml).bit_length()
        if (_audio_rs is not None and win <= 524288
                and x.dtype == y.dtype == np.float64 and x.ndim == y.ndim == 1
                and x.flags.c_contiguous and y.flags.c_contiguous):
            sep = max(4, min(self.sep_samp, ml))
            lag, pol, peak, ratio, height, prom, edge = _audio_rs.gcc(
                x, y, ml, sep, max(2, self.prom_samp), self.sr, self.phat_eps,
                self.band_lo, self.band_hi, self.pol_ratio)
            out["polarity"] = pol
        else:
            w = np.hanning(win)
            fx = np.fft.rfft((x[:win] - x[:win].mean()) * w, nfft)
            fy = np.fft.rfft((y[:win] - y[:win].mean()) * w, nfft)
            G = np.conj(fx) * fy
            mag = np.abs(G)
            eps = self.phat_eps * float(mag.max()) + 1e-12
            f = np.fft.rfftfreq(nfft, 1.0 / self.sr)
            band = (f >= self.band_lo) & (f <= self.band_hi)
            cc = np.fft.irfft(np.where(band, G / (mag + eps), 0.0), nfft)
            surf = np.concatenate([cc[-ml:], cc[:ml + 1]])
            best = float(surf.max())
            worst = float(-surf.min())
            polarity = -1 if worst > self.pol_ratio * best else 1
            if polarity < 0:
                surf = -surf
            out["polarity"] = polarity
            kn = int(np.argmax(surf))
            edge = bool(kn == 0 or kn == surf.size - 1)
            lag = float(kn - ml)
            if 0 < kn < surf.size - 1:
                den = surf[kn - 1] - 2.0 * surf[kn] + surf[kn + 1]
                dlt = 0.5 * (surf[kn - 1] - surf[kn + 1]) / (den + 1e-12)
                lag += float(np.clip(dlt, -0.5, 0.5))
            peak = float(surf[kn])

            sep = max(4, min(self.sep_samp, ml))
            rest = np.abs(surf).copy()
            rest[max(0, kn - sep):kn + sep + 1] = 0.0
            second = float(rest.max())

            z = max(2, self.prom_samp)
            core = max(1, int(0.0005 * self.sr))
            lo = max(0, kn - z)
            hi = min(surf.size, kn + z + 1)
            near = np.abs(surf[lo:hi]).copy()
            c0 = kn - lo
            near[max(0, c0 - core):c0 + core + 1] = 0.0
            nm = float(near.max()) if near.size else 0.0
            prom = max(0.0, min(1.0, 1.0 - nm / (peak + 1e-12)))
            rms = float(np.sqrt(np.mean(cc * cc))) + 1e-12
            height = peak / (rms * math.sqrt(nfft))
            ratio = peak / second if second > 1e-12 else 99.0
        nf = math.sqrt(2.0 * math.log(nfft)) / math.sqrt(nfft)
        h = min(1.0, height / (2.0 * nf))
        rat = min(1.0, max(0.0, (ratio - 1.0) / (2.0 * self.peak_ratio
                                                 - 2.0 + 1e-9)))

        out.update({"lag": lag, "conf": round(0.3 * h + 0.5 * rat
                                              + 0.2 * prom, 4),
                    "ok": bool(height >= 2.0 * nf
                               and ratio >= self.peak_ratio
                               and not edge),
                    "peak": round(peak, 6), "ratio": round(ratio, 3),
                    "height": round(height, 4), "prom": round(prom, 3),
                    "edge": edge, "sep": sep})
        return out

    def _chain_tick(self, t_end: float) -> None:
        ""
        if self._chain_t is not None and \
                t_end - self._chain_t < self.ppm_step:
            return
        self._chain_t = t_end
        t0 = time.perf_counter()
        self._chain(t_end)
        self._cost_add("chain", time.perf_counter() - t0)

    def _phys_cap(self) -> float:
        ""
        ppm = abs(self._ppm_ac) if self._ppm_ac is not None else 0.0
        for s in SIDES:
            v = self._side[s]["ppm"]
            if v is not None:
                ppm = max(ppm, abs(v))
        lim = 1.0 / (max(ppm, 1.0) * 1e-6 * self.fmax)
        return max(self.est_min, lim)

    def _chain(self, t_end: float) -> None:
        ""
        L = min(self.est_win0, self._phys_cap())
        n = max(1, min(self.chain_n, self.ppm_max))
        for _ in (0, 1):
            pts = []
            for j in range(n):
                t1 = t_end - j * L * self.ppm_overlap
                t0 = t1 - L
                p = self._pair_at(t0, L, mapped=False)
                if p is None:

                    continue
                g = self._gcc_peak(p[0], p[1], wide=True)
                pt = ((t0 + t1) / 2.0, g["lag"], g["conf"], g["ok"],
                      g["polarity"], g["ratio"], L)
                pts.append(pt)
                with self._lock:
                    self._shifts.append(pt)
            gated = [p for p in pts if p[3] and p[2] >= self.ppm_gate]
            if len(gated) >= self.ppm_min:
                break
            L = max(self.est_min, L * 0.5)
        self.est_win = L
        self._calib()
        self._slope()

    def _gated(self, win_s: float | None = None) -> list:
        ""
        with self._lock:
            pts = list(self._shifts)
        out = [p for p in pts if p[3] and p[2] >= self.ppm_gate]
        # Each analysis batch scans backwards. Sort by capture time and
        # count a repeated observation of the same window only once.
        points = {(round(p[0]*self.sr),p[6]):p for p in out
                  if win_s is None or abs(p[6]-win_s) < 1e-9}
        return [points[k] for k in sorted(points)]

    def _best_L(self) -> float:
        ""
        g = self._gated()
        if not g:
            return self.est_win
        cnt: dict[float, int] = {}
        for p in g:
            cnt[p[6]] = cnt.get(p[6], 0) + 1
        best = self.est_win if self.est_win in cnt else g[-1][6]
        for L, c in cnt.items():
            if c > cnt.get(best, 0):
                best = L
        return best

    def _calib(self) -> None:
        ""
        g = self._gated(self._best_L())
        if len(g) < self.align_n:
            return
        tail = [p[1] for p in g[-self.align_n:]]
        spread = max(tail) - min(tail)
        if spread > self.align_tol:
            return
        d = _middle(tail) / self.sr
        self._skew = d
        self._spread_ms = spread / self.sr * 1000.0
        self.calibrated = True
        with self._lock:
            st = self._side[self._other()]
            mp = st["map"]
            if not mp.identity and st["last_u"] is not None:
                u = st["last_u"]
                a, _b = mp.at(u)

                mp.set(u, a, -d - (a - 1.0) * u)

    def _source_step(self, before, after) -> bool | None:
        """True for a source swap, None while waiting for the second side of the step."""
        if getattr(self, "profile", None) != "dual_cardioid":
            return False
        jump = after[1] - before[1]
        if abs(jump) > self.sr * .012 or not 0 < after[0] - before[0] <= 12.:
            return False
        mid = .5 * (before[0] + after[0])
        # Successive lag estimates overlap. Compare disjoint level samples,
        # otherwise both medians can describe the same person.
        radius = max(1.5, 2*self.win_s)
        lo, hi = min(before[0]-1., mid-radius), max(after[0]+1., mid+radius)
        with self._lock:
            if any(st["disc_t"] is not None and lo <= st["disc_t"] <= hi
                   for st in self._side.values()):
                return False
            ws = self._span(lo, hi)
        if any(w[GAPA] or w[GAPB] or w[LOSSA] or w[LOSSB] for w in ws):
            return False
        closed = max((w[TMID]+.5*self.win_s for w in ws), default=0.)
        if max(closed, self.last_window_t() or 0.) < mid+radius:
            # A missing stream must not stall the drift estimator indefinitely.
            if (self._chain_t or 0.) < mid+radius+2*self.ppm_step:
                return None
            return False
        left, right = [], []
        for w in ws:
            if (None in (w[LEVA], w[LEVB]) or w[CLIPA] or w[CLIPB]
                    or max(w[VOA], w[VOB]) < self.min_fr):
                continue
            (left if w[TMID] < mid else right).append(w[LEVA]-w[LEVB])
        if min(len(left),len(right)) < 2:
            return False
        step = float(np.median(right)-np.median(left))
        if self.master == "b":
            step = -step
        return abs(step) >= max(10., 2*self.dir_db) and step * jump > 0

    def _slope(self) -> None:
        ""
        L = self._best_L()
        g = self._gated(L)
        oth = self._other()
        doubt = None
        for i in range(1, len(g)):
            if abs(g[i][1] - g[i - 1][1]) < self.disc_samp:
                continue

            held = (i + 1 < len(g)
                    and abs(g[i + 1][1] - g[i][1]) < self.disc_samp)
            if not held:
                doubt = i
                break
            swap = self._source_step(g[i-1], g[i])
            if swap is None:
                return  # keep the observations and retry on the next clock tick
            if swap:
                # Keep continuous capture and discard only the obsolete
                # acoustic baseline. Never fit ppm across different sources.
                with self._lock:
                    fresh = [p for p in self._shifts if p[0] >= g[i][0]]
                    self._shifts.clear()
                    self._shifts.extend(fresh)
                return
            with self._lock:
                self._side[oth]["cls"] = "discontinuity"
                self._side[oth]["disc_t"] = g[i][0]
                self._side[oth]["clean_act"] = None
                self._reset_calib(oth, g[i][0])
            return
        if doubt is not None:
            with self._lock:
                st = self._side[oth]
                st["doubt_t"] = g[doubt][0]
                st["doubts"] = int(st.get("doubts") or 0) + 1
            g = g[:doubt] + g[doubt + 1:]
        if len(g) < self.ppm_min:
            return
        sl = []
        wt = []
        for i in range(len(g) - 1):
            for j in range(i + 1, len(g)):
                dt = g[j][0] - g[i][0]
                if dt < 0.25:
                    continue
                sl.append((g[j][1] - g[i][1]) / dt)
                wt.append(min(g[i][2], g[j][2]))
        if not sl:
            return

        ppm = -self._wmedian(sl, wt) / self.sr * 1e6
        half = len(sl) // 2
        if half >= 2:
            old = -self._wmedian(sl[:half], wt[:half]) / self.sr * 1e6
            new = -self._wmedian(sl[half:], wt[half:]) / self.sr * 1e6
            if abs(new - old) >= self.slope_ppm:
                with self._lock:
                    self._side[oth]["cls"] = "piecewise_drift"
                    self._side[oth]["clean_act"] = None
                    self._resync_map(oth, self.map_global_to_local(oth,
                                                                   g[-1][0]))
                    self._ppm_ac = new
                    self._apply_ppm()
                return
        self._ppm_ac = ppm
        with self._lock:
            self._apply_ppm()

    def _apply_ppm(self) -> None:
        ""
        st = self._side[self._other()]
        mp = st["map"]
        if mp.identity or st["last_u"] is None:
            return
        u = st["last_u"]
        a_old, b_old = mp.at(u)
        a_new = 1.0 + self._comp_ppm() / 1e6
        mp.set(u, a_new, a_old * u + b_old - a_new * u)

    def _wmedian(self, vals, wts) -> float:
        ""
        v = np.asarray(vals, dtype=np.float64)
        w = np.asarray(wts, dtype=np.float64)
        i = np.argsort(v)
        v, w = v[i], w[i]
        c = np.cumsum(w)
        k = int(np.searchsorted(c, 0.5 * c[-1] + 1e-12))
        return float(v[min(k, v.size - 1)])

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _ppm_rel(self) -> float:
        ""
        if self._ppm_ac is not None:
            return self._ppm_ac
        pm = self._side[self.master]["ppm"]
        po = self._side[self._other()]["ppm"]
        if pm is None and po is None:
            return 0.0
        return (po or 0.0) - (pm or 0.0)

    def _comp_ppm(self) -> float:
        ""
        lim = self.drift_lim
        return float(np.clip(-self._ppm_rel(), -lim, lim))

    def skew_ms(self) -> float:
        ""
        return float(self._skew) * 1000.0

    def drift_ppm(self) -> dict:
        ""
        pm = self._side[self.master]["ppm"]
        po = self._side[self._other()]["ppm"]
        meas = bool(self._ppm_ac is not None or pm is not None
                    or po is not None)
        rel = self._ppm_rel() if meas else None
        out = {s: (0.0 if s == self.master else rel) for s in SIDES}
        return _plain({"a": out["a"], "b": out["b"], "rel_ppm": rel,
                       "comp_ppm": self._comp_ppm() if meas else 0.0,
                       "measured": meas,
                       "cls": {s: self._side[s]["cls"] for s in SIDES},
                       "disp": {s: self._side[s]["disp"] for s in SIDES},
                       "clock_ok": self._clock_ok(),
                       "acoustic": self._ppm_ac})

    def resample_state(self) -> dict:
        ""
        pm = self._side[self.master]["ppm"]
        po = self._side[self._other()]["ppm"]
        meas = bool(self._ppm_ac is not None or pm is not None
                    or po is not None)
        if not meas:
            return _plain({"residual_ms": None, "ok": False,
                           "ppm_rel": None, "comp_ppm": 0.0,
                           "win_s": self.win_s,
                           "limit_ms": self.align_tol_ms,
                           "spread_ms": round(self._spread_ms, 4),
                           "calibrated": self.calibrated,
                           "measured": False,

                           "gaps": self._gap_state()})
        ppm = abs(self._ppm_rel() + self._comp_ppm())
        resid = ppm / 1e6 * self.win_s * 1000.0 + self._spread_ms
        return _plain({"residual_ms": round(resid, 4),
                       "ok": bool(resid < self.align_tol_ms),
                       "ppm_rel": round(self._ppm_rel(), 3),
                       "comp_ppm": round(self._comp_ppm(), 3),
                       "win_s": self.win_s, "limit_ms": self.align_tol_ms,
                       "spread_ms": round(self._spread_ms, 4),
                       "calibrated": self.calibrated, "measured": True,
                       "gaps": self._gap_state()})

    def last_window_t(self) -> float | None:
        ""
        with self._lock:
            best = None
            for w in list(self._w)[-8:]:
                k = int(w[KEY])
                if best is None or k > best:
                    best = k
            if best is None:
                return None
        return (best + 1) * self.win_s

    def last_voiced_t(self, side: str, t1: float, span: float) -> float | None:
        ""
        i = 0 if str(side) == SIDES[0] else 1
        hi, lo = float(t1), float(t1) - float(span)
        with self._lock:
            best = None
            for w in self._w:
                te = (int(w[KEY]) + 1) * self.win_s
                if te > hi or te < lo:
                    continue
                if w[DONE] and int(w[VOA + i]) > 0:
                    if best is None or te > best:
                        best = te
        return best

    def _gap_state(self) -> dict:
        ""
        out = {}
        for s in SIDES:
            st = self._side[s]
            out[s] = {"gaps": int(st.get("gaps") or 0),
                      "restart": int(st.get("restart") or 0),
                      "streak": int(st.get("gap_streak") or 0),
                      "streak_s": round(
                          float(st.get("gap_streak_s") or 0.0), 2),
                      "loss": bool(st.get("loss")),
                      "cls": str(st.get("cls"))}
        return out

    def _clock_ok(self) -> bool:
        ""
        for s in SIDES:
            st = self._side[s]
            if not st["hw_ok"] and st["hw_n"] > 8:
                return False
            if st["disp"] is not None and st["disp"] > 50.0:
                return False
        return True

    def sync_code(self, t0: float | None = None,
                  t1: float | None = None):
        ""
        if not self.calibrated:
            return "not-calibrated"
        if any(st.get("settling") for st in self._side.values()):
            return "unsync"
        a, b = self._bounds(t0, t1)
        for s in SIDES:
            dt = self._side[s]["disc_t"]
            if dt is not None and dt >= a and dt <= b:
                return "capture-gap"
        rs = self.resample_state()
        if not rs["ok"]:
            return "unsync"
        if not self._clock_ok():
            return "unsync"
        ws = self._span(a, b)
        if ws:
            fr = [sum(w[FRA + i] for w in ws) for i in range(2)]
            if min(fr) == 0:
                return "capture-gap"
        return None

    def sync_reliable(self, t0: float | None = None,
                      t1: float | None = None) -> bool:
        ""
        return self.sync_code(t0, t1) is None

    def _bounds(self, t0, t1) -> tuple[float, float]:
        ""
        a = float(t0) if t0 is not None else (
            self._w[0][TMID] if self._w else 0.0)
        b = float(t1) if t1 is not None else (
            self._w[-1][TMID] if self._w else 0.0)
        return a, b

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _spec(self, x):
        ""
        self._bump("fft")
        n = 1 << x.size.bit_length()
        w = np.hanning(x.size)
        fx = np.fft.rfft((x - x.mean()) * w, n)
        return np.abs(fx) ** 2, np.fft.rfftfreq(n, 1.0 / self.sr)

    def _band_sim(self, x, y) -> float:
        ""
        px, f = self._spec(x)
        py, _f = self._spec(y)
        va = [float(px[(f >= lo) & (f < hi)].sum()) for lo, hi in BANDS]
        vb = [float(py[(f >= lo) & (f < hi)].sum()) for lo, hi in BANDS]
        a = np.asarray(va, dtype=np.float64)
        b = np.asarray(vb, dtype=np.float64)
        a = a / (a.sum() + 1e-12)
        b = b / (b.sum() + 1e-12)
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b)) / (den + 1e-12)

    def _corr(self, x, y, lag):
        ""
        if lag is None:
            return None
        k = int(round(lag))
        if k >= 0:
            a, b = y[k:], x[:x.size - k]
        else:
            a, b = y[:y.size + k], x[-k:]
        m = min(a.size, b.size)
        if m < 4 * self.frame:
            return None
        a = a[:m] - a[:m].mean()
        b = b[:m] - b[:m].mean()
        den = float(np.sqrt(np.sum(a * a)) * np.sqrt(np.sum(b * b)))
        return float(np.dot(a, b)) / (den + 1e-12)

    def _features(self, key: int):
        ""
        if key in self._feat:
            return self._feat[key]
        self._bump("features")
        p = self._pair(key)
        if p is None:
            self._feat[key] = None
            return None
        x, y = p
        g = self._gcc_peak(x, y)
        # Either polarity can be the same voice on dissimilar microphones.
        corr = self._corr(x, y, g["lag"])
        f = {"sim": self._band_sim(x, y), "lag": g["lag"],
             "ratio": g["ratio"], "corr": abs(corr) if corr is not None else None,
             "conf": g["conf"], "polarity": g["polarity"],
             "ok": bool(g["ok"])}
        if len(self._feat) > self.feat_cache:
            self._feat.clear()
        self._feat[key] = f
        return f

    def _ring_lo(self):
        ""
        lo = None
        for s in SIDES:
            ring = self._side[s]["ring"]
            if not ring:
                return None
            t0 = (ring.oldest(self.sr) if hasattr(ring, "oldest") else
                  ring[0][0] - ring[0][2].size / self.sr)
            lo = t0 if lo is None else min(lo, t0)
        return lo

    def _span_feats(self, ws: list) -> dict:
        ""
        t0 = time.perf_counter()
        try:
            return self._span_feats_raw(ws)
        finally:
            self._cost_add("features", time.perf_counter() - t0)

    def _span_feats_raw(self, ws: list) -> dict:
        ""
        if self.feat_max <= 0 or not ws:
            return {}
        tail = ws[-4 * self.feat_max:]
        lo = self._ring_lo()
        if lo is not None:
            keep = [w for w in tail if w[TMID] >= lo]
            if keep:
                tail = keep
        best = sorted(tail, key=lambda w: -(max(w[MEDA] or -120.0,
                                                w[MEDB] or -120.0)))
        picks = [self._features(w[KEY]) for w in best[:self.feat_max]]
        vals = [v for v in picks if v is not None]
        if not vals:
            return {}
        out = {}
        for k in ("sim", "corr", "conf", "ratio"):
            xs = [v[k] for v in vals if v[k] is not None]
            out[k] = float(np.median(xs)) if xs else None
        lag = None
        for v in picks:
            if v is not None and v.get("ok") and v.get("lag") is not None:
                lag = float(v["lag"])
                break
        if lag is None:
            xs = [v["lag"] for v in vals if v.get("lag") is not None]
            lag = float(xs[0]) if xs else None
        out["lag"] = lag
        return out

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def forget_role(self, role=None):
        """Remove positional lessons without interrupting ongoing clock alignment."""
        with self._lock:
            keep = [r for r in self._refs if role is not None and r[3] != role]
            self._refs = deque(keep, maxlen=self.ref_max)
            # Both offsets and the orientation of a two-role map depend on
            # the rejected reference. A surviving role starts provisionally.
            self._off = {}
            self._role_side = {}
            if keep:
                self._bind_reference_side(keep[-1][3], keep[-1][5])

    def _centers(self):
        """Each role gets equal weight, even after a long one-sided exchange."""
        with self._lock:
            refs = tuple(self._refs)
        by_role = {}
        for r in refs:
            by_role.setdefault(r[3], []).append(r[0])
        return {role: _middle(vals) for role, vals in by_role.items()}

    def _ref_d(self):
        ""
        if not self._refs:
            return None
        if self.profile == "dual_omni":
            centers = self._centers()
            if centers:
                return sum(centers.values()) / len(centers)
            return None
        return _middle([r[0] for r in self._refs])

    def _good(self, ws: list) -> list:
        ""
        return [w for w in ws if w[DONE] and w[D] is not None
                and not w[CLIPA] and not w[CLIPB]]

    def adaptive_inputs(self, end):
        """Report only sustained mismatches on comparable speech, never silence."""
        with self._lock:
            ws = self._span(float(end)-5., float(end))
        good = self._good(ws)
        return (len(good) >= self.min_win and
                (self._adaptive_pair(good)
                 or any(v["penalty_db"] for v in self._processing(ws).values())))

    def _adaptive_pair(self, ws):
        """Noise mismatch signals uncertainty, never an estimate of gain."""
        if not ws or len(ws[0]) <= max(FLA, FLB, LEVA, LEVB):
            return True
        st = self._wstats(ws)
        if any(v["noise"] is None or v["snr"] is None or v["snr"] < self.snr_db
               or v["clip"] or v["loss"] or v["gap"] for v in st.values()):
            return True
        if abs(st["a"]["noise"] - st["b"]["noise"]) >= self.snr_db:
            return True
        return any(v["penalty_db"] for v in self._processing(ws).values())

    def _bind_reference_side(self, role: str, louder: str, adaptive=True) -> None:
        ""
        # A directional pattern does not equalise preamp gains. In cardioid
        # mode too, a tie cannot reverse the configured mapping, and the
        # second role must never bind to a side already owned by the first.
        if self.profile not in ("dual_omni", "dual_cardioid") or role not in ("staff", "client"):
            self._role_side[role] = louder
            return
        staff = [r[0] for r in self._refs if r[3] == "staff"]
        client = [r[0] for r in self._refs if r[3] == "client"]
        if staff and client:
            gap = float(np.median(staff) - np.median(client))
            if abs(gap) >= self.rel_db:
                self._role_side = {"staff": "a" if gap > 0 else "b",
                                   "client": "b" if gap > 0 else "a"}
                return

        if role not in self._role_side:
            other = self._role_side.get("client" if role == "staff" else "staff")
            # A single reference is provisional. On dissimilar inputs keep
            # the configured layout until we have independent role samples.
            own = staff if role == "staff" else client
            if other is not None:
                side = "b" if other == "a" else "a"
            elif not adaptive and own and abs(float(np.median(own))) >= self.iso_poor_db:
                side = louder
            else:
                side = "a" if role == "staff" else "b"
            self._role_side[role] = side

    def add_reference(self, role: str, t0: float, t1: float) -> bool:
        ""
        ws = self._good(self._span(float(t0), float(t1)))
        if len(ws) < self.min_win:
            return False
        d = _middle([float(w[D]) for w in ws])
        ma = _middle([w[MEDA] for w in ws])
        mb = _middle([w[MEDB] for w in ws])
        side = "a" if ma >= mb else "b"
        adaptive = self.profile == "dual_omni" and self._adaptive_pair(ws)
        with self._lock:
            if self.profile == "dual_omni" and self._refs:
                if len(self._refs) == self.ref_max and self.ref_max >= 2:
                    # Evict the oldest majority sample, preserving the rare role.
                    if self._refs[0][3] != role and sum(r[3] != role for r in self._refs) == 1:
                        del self._refs[1]
                # Offsets learned against the previous centre are stale.
                self._off.clear()
            self._refs.append((d, ma, mb, str(role), ws[-1][TMID], side))
            self._bind_reference_side(str(role), side, adaptive)
            if self.profile == "dual_omni" and len(self._role_side) == 2:
                centers = self._centers()
                base = sum(centers.values())/len(centers)
                self._off.update({name: value-base for name, value in centers.items()})
        return True

    def learn_offset(self, role: str, t0: float, t1: float) -> bool:
        ""
        base = self._ref_d()
        if base is None:
            return False
        ws = self._good(self._span(float(t0), float(t1)))
        if len(ws) < self.min_win:
            return False
        rel = [float(w[D]) - base for w in ws]
        d = _middle(rel)
        vp = sum(1 for v in rel if v > self.dir_db)
        vn = sum(1 for v in rel if v < -self.dir_db)
        if max(vp, vn) / len(ws) < self.stab:
            return False
        ma = _middle([w[MEDA] for w in ws])
        mb = _middle([w[MEDB] for w in ws])
        self._off[str(role)] = d
        self._bind_reference_side(str(role), "a" if ma >= mb else "b")
        return True

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _span(self, t0: float, t1: float) -> list:
        ""
        return [w for w in self._w if t0 <= w[TMID] <= t1]

    def _tie(self, n: int, delta: float, t0: float, t1: float) -> str:
        ""
        code = self.sync_code(t0, t1)
        if code is not None:
            return code
        return f"tie:{n}/{delta:+.1f}"

    def _conflict(self, delta: float, side: str):
        ""
        if not self._off:
            return None
        own = None
        opp = None
        for role, off in self._off.items():
            rs = self._role_side.get(role)
            if rs is None:
                continue
            r = abs(delta - off)
            if rs == side:
                own = r if own is None else min(own, r)
            else:
                opp = r if opp is None else min(opp, r)
        if own is None or opp is None:
            return None
        if opp + self.dir_db < own:
            other = "b" if side == "a" else "a"
            return f"conflict:{other}/{delta:+.1f}"
        return None

    @staticmethod
    def _processing(ws):
        """Suspect nonlinear input processing only from repeated paired evidence.
        A fixed sensitivity offset, quiet room or isolated mic is insufficient.
        """
        if _audio_rs is not None:
            rows = [None if (w[GAPA] or w[GAPB] or w[LOSSA] or w[LOSSB]
                             or w[CLIPA] or w[CLIPB] or not w[FRA] or not w[FRB]
                             or w[LEVA] is None or w[LEVB] is None)
                    else (w[LEVA], w[LEVB], bool(w[VOA]), bool(w[VOB])) for w in ws]
            return {s: dict(compressed=c, gated=g, penalty_db=p)
                    for s, (c, g, p) in zip(SIDES, _audio_rs.processing(rows))}
        out = {s: {"compressed": False, "gated": False, "penalty_db": 0.}
               for s in SIDES}
        pairs, cuts, audible, was = [], [0, 0], [0, 0], [False, False]
        for w in ws:
            if any(w[k] for k in (GAPA, GAPB, LOSSA, LOSSB, CLIPA, CLIPB)) or not (
                    w[FRA] and w[FRB] and w[LEVA] is not None and w[LEVB] is not None):
                was = [False, False]
                continue
            for i in (0, 1):
                loud = w[VOA+1-i] and w[LEVA+1-i] > -55.
                if loud and w[LEVA+i] < -85. and was[i]:
                    cuts[i] += 1
                was[i] = bool(loud and w[LEVA+i] > -68.)
                audible[i] += int(was[i])
            if w[VOA] and w[VOB] and min(w[LEVA], w[LEVB]) > -68.:
                pairs.append((w[LEVA], w[LEVB]))
        for i, s in enumerate(SIDES):
            if cuts[i] >= 2 and audible[i] >= 4:
                out[s].update(gated=True, penalty_db=5.)
        if len(pairs) >= 10:
            x, y = zip(*pairs)
            def spread(z):
                data = sorted(z)
                p = len(data) // 10
                return data[-1-p] - data[p]
            dx, dy = spread(x), spread(y)
            if max(dx, dy) >= 11 and 1. <= min(dx, dy) < .45 * max(dx, dy):
                mx, my = sum(x)/len(x), sum(y)/len(y)
                xx = sum((v-mx)**2 for v in x)
                yy = sum((v-my)**2 for v in y)
                xy = sum((u-mx)*(v-my) for u, v in pairs)
                if xy > .8 * math.sqrt(xx * yy):
                    s = SIDES[int(dy < dx)]
                    out[s].update(compressed=True, penalty_db=max(3., out[s]["penalty_db"]))
        return out

    def input_processing(self, end):
        with self._lock:
            start = max([float(end)-5.] + [s["disc_t"] for s in self._side.values()
                                         if s["disc_t"] is not None])
            ws = self._span(start, float(end))
        return self._processing(ws)

    def _decide(self, ws: list, t0: float, t1: float):
        ""
        fn = self._decide_cardioid if self.profile == "dual_cardioid" else self._decide_omni
        side, confidence, why, info = fn(ws, t0, t1)
        if side in SIDES and self.profile == "dual_omni":
            if any(v["penalty_db"] for v in self.input_processing(t1).values()):
                confidence = round(confidence * .8, 3)
        return side, confidence, why, info

    def _decide_omni(self, ws: list, t0: float, t1: float):
        ""
        info: dict = {"meas": [], "rel": [], "n": 0, "votes": 0, "basis": ""}
        if not ws:

            return (None, 0.0, "windows:0", info)
        fresh = [w for w in ws if w[TMID] >= t1 - self.fresh_s]
        if not fresh:
            return None, 0.0, "expired", info
        ws = fresh
        fr = [sum(w[FRA + i] for w in ws) for i in range(2)]
        vo = [sum(w[VOA + i] for w in ws) for i in range(2)]
        for i, s in enumerate(SIDES):
            if fr[i] == 0:
                return None, 0.0, f"no-data:{s}", info
        for i, s in enumerate(SIDES):
            if vo[i] == 0:
                return None, 0.0, f"silent:{s}", info
        meas = [w for w in ws if w[DONE] and w[D] is not None]
        if not meas:
            for i, s in enumerate(SIDES):
                if sum(w[CLIPA + i] for w in ws):
                    return None, 0.0, f"clipped:{s}", info
            if any(not w[DONE] for w in ws):
                return None, 0.0, f"incomplete:{len(ws)}", info
            return None, 0.0, f"unmeasured:{len(ws)}", info
        if len(meas) < self.min_win:
            return None, 0.0, f"windows:{len(meas)}", info
        centers = self._centers()
        if not centers:
            return None, 0.0, "no-reference", info
        base = sum(centers.values()) / len(centers)
        paired = "staff" in centers and "client" in centers
        if paired and abs(centers["staff"] - centers["client"]) < self.rel_db:
            return None, 0.0, "overlapping-references", info
        rel = [float(w[D]) - base for w in meas]

        signed = [r for w, r in zip(meas, rel)
                  if (w[VOA] + w[VOB]) >= self.min_fr]
        if len(signed) < self.min_win:
            return None, 0.0, f"windows:{len(signed)}", info
        n = len(signed)
        separation = abs(centers["staff"] - centers["client"]) if paired else None
        if _audio_rs is not None:
            vp, vn, delta, status, conf = _audio_rs.direction(
                signed, self.dir_db, self.rel_db, self.stab, self.min_win, separation)
        else:
            vp = sum(1 for v in signed if v > self.dir_db)
            vn = sum(1 for v in signed if v < -self.dir_db)
            delta = float(np.median(signed))
            votes = max(vp, vn)
            adaptive = (paired and n >= 2*self.min_win and votes/n < self.stab
                        and abs(delta) >= self.rel_db
                        and abs(abs(delta) - separation/2) <= separation/2
                        and separation >= 2*self.rel_db and votes >= self.min_win
                        and votes*2 > n and votes >= .8*(vp+vn)
                        and (vp > vn) == (delta > 0))
            if adaptive:
                status = 3
            elif vp == vn:
                status = 1
            elif votes / n < self.stab:
                status = 2
            else:
                status = 1 if abs(delta) < self.rel_db else 0
            conf = min(0.75, 0.40 + (votes / n - 0.5)
                       + (abs(delta) - self.rel_db) / 16.0)
        votes = max(vp, vn)
        side = "a" if vp > vn else "b"
        info["meas"] = meas
        info["rel"] = [(w[TMID], w[D], r) for w, r in zip(meas, rel)]
        info["n"] = n
        info["votes"] = votes
        # Adaptive majority is only valid with two clean, uninterrupted inputs.
        if status == 3 and not any(w[GAPA] or w[GAPB] or w[LOSSA] or w[LOSSB] for w in ws):
            st = self._wstats(meas)
            if all(v["snr"] is not None and v["snr"] >= self.snr_db
                   and not v["clip"] for v in st.values()):
                info["basis"] = f"adaptive:{n}/{votes}/d{delta:+.1f}"
                return side, .5, info["basis"], info
        if status == 1:
            return None, 0.0, self._tie(n, delta, t0, t1), info
        if status:
            return None, 0.0, f"votes:{vp}/{vn}", info
        cf = self._conflict(delta, side)
        if cf is not None:
            return None, 0.0, cf, info
        basis = f"win:{n}/{votes}/d{delta:+.1f}"
        feats = self._span_feats(meas)
        if feats.get("corr") is not None and feats["corr"] < self.corr_min:
            conf = conf * 0.85
        if self.sync_reliable(t0, t1) and feats.get("lag") is not None:
            basis += f"/lag{feats['lag']:+.0f}"
        basis += f"/stab{votes / n:.2f}"
        info["basis"] = basis
        return side, round(conf, 3), basis, info

    def evidence(self, t0: float, t1: float):
        ""
        a = float(t0)
        b = float(t1)
        with self._stage("evidence"):
            dec, conf, code, _info = self._decide(self._span(a, b), a, b)
        return dec, conf, code

    def language_side(self, start, probe_end, end, *, opening=False, verify_tail=False):
        """Return an eligible input for a second language check, never a language."""
        if (self.profile not in ("dual_omni", "dual_cardioid")
                or not start < probe_end <= end or not self.sync_reliable(start, end)):
            return None
        with self._lock:
            windows = self._span(start, end)
            centers = self._centers()
        if (any(w[k] for w in windows for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(v["penalty_db"] for v in self.input_processing(probe_end).values())):
            return None
        good = self._good(windows)
        prefix = [w for w in good if w[TMID] <= probe_end]
        if len(prefix) < self.min_win:
            return None
        side, confidence, _ = self.evidence(start, probe_end)
        if opening:
            # Before learning either position, only permit a check of the
            # configured visitor input. A clear staff-side onset vetoes it.
            if centers or side == "a" or _middle([w[D] for w in prefix]) > self.iso_poor_db:
                return None
            return "b"
        if set(centers) != {"staff", "client"}:
            return None
        isolation = self.isolation(start, probe_end)["code"]
        if isolation not in ("weak", "single-voice", "penetration"):
            # A missing correlation estimate is distinct from missing samples.
            steady = isolation == "not-measured" and side and confidence >= .60
            if not verify_tail or not (steady or isolation == "two-voices"):
                return None
        separation = abs(centers["staff"] - centers["client"])
        if separation < 2 * max(self.rel_db, self.iso_poor_db):
            return None
        # Subtract the learned bias, including for unequal USB/analog gains
        # and reversed input assignments. Reject a change of side in the tail.
        center = sum(centers.values()) / 2
        if verify_tail:
            # With unequal gains the raw channels can look equally loud.
            # Only admit an extra check with a measured position throughout.
            if (len(good) - len(prefix) < self.min_win
                    or any(v["penalty_db"] for v in self.input_processing(end).values())):
                return None
            relative = "a" if _middle([w[D] for w in good]) > center else "b"
            if side and side != relative:
                return None
            side = relative
        elif not side or confidence < .60:
            return None
        sign = 1 if side == "a" else -1
        votes = [sign * (w[D] - center) for w in good]
        front = votes if verify_tail else votes[:len(prefix)]
        if (min(votes) < -self.rel_db
                or sum(d >= self.rel_db for d in front) < max(.75, self.stab) * len(front)
                or abs(_middle(front) - separation/2) > min(6., separation * .35)):
            return None
        return side

    def handoff_sides(self, start, at, end):
        """Require two sustained, opposing positions around a measured level change."""
        if (self.profile not in ("dual_omni", "dual_cardioid")
                or at-start < 2.5 or not 2.5 <= end-at <= 4.
                or not self.sync_reliable(start, end)):
            return None
        with self._lock:
            ws = self._span(start, end)
        if (any(w[k] for w in ws for k in (CLIPA, CLIPB, GAPA, GAPB, LOSSA, LOSSB))
                or any(v["penalty_db"] for v in self.input_processing(end).values())):
            return None
        # A directional microphone can suppress the far speaker completely.
        # Use the same comparable levels as the profile's transition detector.
        if self.profile == "dual_cardioid":
            measured = self._voiced_deltas(ws)
        else:
            measured = [(w[TMID], w[D]) for w in self._good(ws)]
        positions = []
        for a, b in ((max(start, at-4.), at-.25), (at+.25, end)):
            side, confidence, _ = self.evidence(a, b)
            levels = [d for t, d in measured if a <= t <= b]
            if not side or confidence < .60 or len(levels) < self.min_win:
                return None
            positions.append((side, _middle(levels)))
        (old, left), (new, right) = positions
        step = left - right if old == "a" else right - left
        if old != new and step >= max(12., 2*self.dir_db):
            return old, new
        return None

    @staticmethod
    def handoff_edges(previous, reply, cut):
        """Keep the previous voice fading on one mic while the reply starts on the other."""
        if (previous.size != reply.size or previous.size % 512 or cut < 75
                or previous.size//512 - cut < 75):
            return None

        def levels(pcm):
            power = np.mean(pcm.reshape(-1, 512)**2, axis=1)
            return 10*np.log10(np.convolve(power, np.full(5, .2), "same") + 1e-10)

        # Each side is compared to its own level before and after the turn.
        # Frames are 32 ms. Keep at most two seconds of overlapping speech.
        a, b = levels(previous), levels(reply)
        old = np.percentile(a[cut-72:cut-9], 65)
        floor = np.median(a[-16:])
        peak = np.percentile(b[cut+9:], 65)
        quiet = np.median(b[cut-62:cut-18])
        if not (old - floor >= 5. and peak - quiet >= 5.):
            return None
        last = np.flatnonzero(a[cut:cut+57] >= max(floor+4., old-9.))
        first = np.flatnonzero(b[cut-14:cut+26] >= max(quiet+4., peak-10.))
        if not first.size:
            return None
        end = cut + (int(last[-1]) if last.size else 0) + 6
        start = min(cut, cut-14 + int(first[0]) - 4)
        return min(end, start+62), start

    def _clean_pair_windows(self, t0, t1, minimum):
        """Comparable closed windows for a level step or voice-distance check."""
        with self._lock:
            if self.profile != "dual_omni" or not self.sync_reliable(t0, t1):
                return []
            ws = self._span(t0, t1)
        good = self._good(ws)
        if (len(good) < max(minimum, self.stab * len(ws))
                or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(v["penalty_db"] for v in self._processing(ws).values())):
            return []
        return good

    def pause_contrast(self, t0, cut, t1):
        """Verify a VAD pause against two separated groups of paired levels.

        The boundary comes from the original microphone. Even when the
        hardware clocks are not calibrated, the relative level change can
        corroborate it. Never estimate arrival time, direction or identity.
        """
        if self.profile != "dual_omni" or not 0 < t0 < cut < t1:
            return False
        with self._lock:
            if self.sync_code(t0, t1) == "capture-gap":
                return False
            ws = self._span(t0, t1)
        if (not ws or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(v["penalty_db"] for v in self._processing(ws).values())):
            return False
        # Ignore the window spanning the pause. Require sustained, distinct
        # levels on both sides, not a single loud frame or gradual drift.
        half = self.win_s / 2
        groups = ([w for w in ws if w[TMID] <= cut-half],
                  [w for w in ws if w[TMID] >= cut+half])
        values = []
        for side, group in enumerate(groups):
            good = self._good(group)
            if (len(good) < max(3, self.min_win, self.stab * len(group))
                    or abs(good[0 if side else -1][TMID]-cut) > 2*self.win_s
                    or any(not math.isfinite(w[D]) for w in good)
                    or any(not 0 < b[TMID]-a[TMID] <= 2*self.win_s for a,b in zip(good,good[1:]))):
                return False
            values.append([w[D] for w in good])
        left, right = values
        # Compare ranges, so a constant sensitivity offset cancels out.
        step = _middle(right) - _middle(left)
        if abs(step) < 2 * max(self.rel_db, self.dir_db):
            return False
        edge = abs(right[0] - left[-1])
        noise = max(abs(a-b) for run in values for a,b in zip(run,run[1:]))
        return (max(min(right)-max(left), min(left)-max(right)) >= self.dir_db
                and edge >= .5 * abs(step) and edge > noise)

    def level_transition(self, t0, t1):
        """Possible boundary in a mixed LID window, never a role or a voice.

        Compare a short two-level model with one median. A constant sensitivity
        offset cancels out. Require an actual step, not a valley, drift or peak.
        The caller must independently verify the two languages on disjoint PCM.
        """
        if not 3. <= t1 - t0 <= 9.:
            return None
        good = self._clean_pair_windows(t0, t1, 5)
        if (not good or good[0][TMID] - t0 > 2*self.win_s
                or t1 - good[-1][TMID] > 2*self.win_s):
            return None
        d = [w[D] for w in good]
        best = 0.
        at = None
        for i in range(3, len(d)-1):
            a, b = good[i-1][TMID], good[i][TMID]
            if not 0 < b-a <= 1.5*self.win_s:
                continue
            # Use local plateaus. On a long unread window there may be
            # another voice further away on either side of the actual switch.
            before, after = d[i-3:i], d[i:i+3]
            left, right = _middle(before), _middle(after)
            step = right-left
            if (abs(step) < max(2*self.rel_db, 2*self.dir_db)
                    or (d[i]-d[i-1])/step < .5
                    or (d[i-1]-left)/step > .35 or (d[i]-left)/step < .65):
                continue
            if ((d[i-2]-left)/step > .5 or (d[i+1]-left)/step < .5
                    or a-good[i-2][TMID] > 1.5*self.win_s
                    or good[i+1][TMID]-b > 1.5*self.win_s):
                continue
            center = _middle(before+after)
            loss = sum(abs(v-left) for v in before)+sum(abs(v-right) for v in after)
            base = sum(abs(v-center) for v in before+after)
            if loss < .75*base and base-loss > best:
                best, at = base - loss, (a + b) / 2
        return at

    def _cardioid_levels(self, t0, t1):
        """Clean windows and stable calibration from the same two inputs."""
        with self._lock:
            if self.profile != "dual_cardioid" or not self.sync_reliable(t0, t1):
                return None
            ws = self._span(t0, t1)
            cal = self._cal
            if any(cal["n"][s] < max(self.calib_n, len(ws)+self.min_win) for s in SIDES):
                return None
            near, pen, spread = (tuple(cal[k][s] for s in SIDES)
                                 for k in ("near", "pen", "spread"))
        if (any(v is None or not math.isfinite(v) for v in near + pen + spread)
                or min(pen) < self.iso_poor_db or sum(pen) < 1.5*self.iso_good_db
                or max(spread) >= self.calib_rel_db/2):
            return None
        good = self._good(ws)
        if (len(good) < max(self.min_win, self.stab*len(ws))
                or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(v["penalty_db"] for v in self._processing(ws).values())):
            return None
        return good, near, pen, spread

    def holds_cardioid_side(self, t0, t1, role, side):
        """Check the direction of ongoing speech without assigning an identity."""
        if role not in ("staff", "client") or side not in SIDES:
            return False
        with self._lock:
            if self.role_for_side(side) != role:
                return False
            ref = self._centers().get(role)
            levels = self._cardioid_levels(t0, t1)
        if ref is None or levels is None:
            return False
        good, _, pen, _ = levels
        midpoint = (pen[0] - pen[1]) / 2.
        sign = 1 if side == "a" else -1
        return (t1 - good[-1][TMID] <= 2.5 * self.win_s
                and sign * (ref - midpoint) >= 2 * self.dir_db
                and abs(good[0][D] - ref) <= 2 * self.rel_db
                and all(sign * (w[D] - midpoint) >= self.dir_db for w in good))

    def between_cardioids(self, t0, t1):
        """Weak speech inconsistent with either established close-up position.

        Use each input's own near level. A fixed sensitivity difference
        shifts D and both expected endpoints equally. Used to reject distant
        interjections while the staff reference is still missing.
        """
        levels = self._cardioid_levels(t0, t1)
        if levels is None:
            return False
        good, near, pen, spread = levels
        for k, reference in zip((MEDA, MEDB), near):
            values = [w[k] for w in good]
            if None in values or reference - _middle(values) < 2*self.dir_db:
                return False
        a, b = (p - max(3*self.rel_db, dev + self.rel_db) for p, dev in zip(pen, spread))
        return sum(-b < w[D] < a for w in good) >= self.stab * len(good)

    def _voiced_deltas(self, windows):
        return [(w[TMID], w[LEVA] - w[LEVB]) for w in self._meas(windows)
                if not (w[CLIPA] or w[CLIPB]) and None not in (w[LEVA], w[LEVB])
                and max(w[VOA], w[VOB]) >= self.min_fr]

    def cardioid_transition(self, t0, t1):
        if self.profile != "dual_cardioid":
            return None
        return self._voiced_transition(t0, t1)

    def handoff_transition(self, t0, t1):
        """Propose a time only. Handoff still requires two independent directions and languages."""
        if self.profile == "dual_omni":
            at = self.level_transition(t0, t1)
            if at is not None:
                return at
        elif self.profile != "dual_cardioid":
            return None
        # An interruption can leave one marginal frame without a paired VAD
        # measurement. Require contiguous audio even when only one VAD fired.
        return self._voiced_transition(t0, t1)

    def _voiced_transition(self, t0, t1):
        """Return only the transition time. Constant gain cancels in the step."""
        if t1 - t0 < 4*self.win_s:
            return None
        with self._lock:
            if not self.sync_reliable(t0, t1):
                return None
            levels = self._voiced_deltas(self._span(t0, t1))
        if len(levels) < 4 or t1 - levels[-1][0] > 2.5*self.win_s:
            return None
        first = float(np.median([v for _,v in levels[:3 if len(levels)>=6 else 2]]))
        last = float(np.median([v for _,v in levels[-2:]]))
        if abs(last-first) < max(12., 2*self.dir_db):
            return None
        # At least two consistent windows on each side. A loss of data,
        # a spike or several turns cannot serve as a single boundary.
        z = [(v-first)/(last-first) for _,v in levels]
        cut = next((i for i,x in enumerate(z) if x >= .5), len(z))
        if (cut < 2 or cut > len(z)-2 or min(z[cut:]) < .45
                or max(z[:cut-1]) > .4 or min(z[cut+1:]) < .6
                or any(y[0]-x[0] > 1.1*self.win_s for x,y in zip(levels,levels[1:]))):
            return None
        return .5 * (levels[cut-1][0] + levels[cut][0])

    def staff_onset(self, t0, t1, levels=None):
        """Suggest a boundary for independent voice checks, never assign a role."""
        if self.profile != "dual_omni" or not 6. <= t1-t0 <= 18.:
            return None
        with self._lock:
            centers = self._centers()
            if "client" not in centers or not self.sync_reliable(t0, t1):
                return None
            ws = self._span(t0,t1)
        if (not ws
                or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(r["penalty_db"] for r in self._processing(ws).values())):
            return None
        good = [w for w in self._good(ws) if None not in (w[LEVA],w[LEVB])]
        if len(good) < 2*self.min_win or good[0][TMID]-t0 > 5*self.win_s:
            return None
        # Compare shifts within each mic. Constant gain on either one cancels.
        # A quiet valley has to separate two sustained positions.
        def speech(rows, near):
            floor = max((r[near] for r in rows), default=0.) - 12.
            return [r for r in rows if r[near] >= floor]

        for i,w in enumerate(good):
            at = w[TMID]
            if i < self.min_win or at-t0 < 2. or t1-at < 2.5:
                continue
            later = [r for r in good[i+1:] if r[TMID]-at <= 3.]
            if len(later) < self.min_win:
                continue
            # If staff is not learned, require a sustained shift away
            # from the client. This candidate never becomes a reference.
            staff = centers.get("staff")
            if staff is None:
                staff = float(np.median([r[D] for r in later]))
                if sum(abs(r[D]-staff) <= 1.5*self.rel_db for r in later) < self.stab*len(later):
                    continue
            gap = staff - centers["client"]
            if abs(gap) < 2*self.rel_db:
                continue
            near = LEVA if gap > 0 else LEVB
            before = speech(good[:i],near)
            after = speech(later,near)
            if min(len(before),len(after)) < self.min_win:
                continue
            pre = np.median([r[near] for r in before])
            post = np.median([r[near] for r in after])
            if post-pre < max(4., 2*self.rel_db) or pre-w[near] < 10.:
                continue
            if any(np.median([r[k] for r in before])-w[k] < 8. for k in (LEVA, LEVB)):
                continue
            d0, d1 = (float(np.median([r[D] for r in group]))
                      for group in (before,after))
            if ((d1-d0)/gap >= .5 and abs(d1-staff) <= self.rel_db
                    and abs(d0-staff) >= .5*abs(gap)):
                return at
        # A common pause may straddle two coarse windows. Recheck the
        # original capture levels only with two learned positions. The
        # caller still has to verify the speaker change and the new text.
        if not levels or "staff" not in centers:
            return None
        return self._fine_staff_onset(t0, t1, centers, good, levels)

    def _fine_staff_onset(self, t0, t1, centers, good, levels):
        staff = centers["staff"]
        gap = staff - centers["client"]
        # A candidate still needs a valley on both tracks, a level step,
        # independent language checks and a change of speaker. Keep the
        # stricter gate for a coarse position vote alone.
        if abs(gap) < max(2*self.dir_db, 1.5*self.rel_db):
            return None
        near = 0 if gap > 0 else 1
        # Both level rings have one RMS value per 512-sample block, stamped
        # at capture end. Reject holes or stale rings instead of filling them.
        step = 512 / self.sr
        times = np.arange(t0 + step, t1 - step, step)
        signals = []
        for track in levels:
            rows = np.asarray([(t,db) for t,db in track if t0 <= t <= t1])
            if len(rows) < 2 or not np.isfinite(rows).all():
                return None
            ts = rows[:,0]
            if (ts[0]-t0 > step+.004 or t1-ts[-1] > step+.004
                    or np.any(np.abs(np.diff(ts)-step) > .004)):
                return None
            signals.append(np.interp(times,ts,rows[:,1]))
        db = np.column_stack(signals)
        # Look for a shared low point lasting roughly 160 ms. Constant mic
        # gain cancels in the sum's local minima and the comparisons below.
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(db,5,axis=0),axis=2)
        energy = smooth.sum(axis=1)
        radius = round(.4/step)
        windows = np.lib.stride_tricks.sliding_window_view(energy,2*radius+1)
        minima = np.flatnonzero(windows.argmin(axis=1)==radius)+radius
        voiced = np.array([r[TMID] for r in good])
        def side(lo,hi):
            if np.count_nonzero((voiced>=lo)&(voiced<=hi)) < self.min_win:
                return None
            group = db[(times>=lo)&(times<=hi)]
            floor = np.percentile(group,90,axis=0) - 12.
            active = group[np.all(group>=floor,axis=1)]
            if len(active)*step < .6:
                return None
            return np.median(active,axis=0), float(np.median(active[:,0]-active[:,1]))

        candidate = None
        for i in minima:
            at = float(times[i+2])
            if at-t0 < 2. or t1-at < 2.5:
                continue
            before = side(at-3.,at-.1)
            after = side(at+.1,at+3.)
            if before is None or after is None:
                continue
            pre,d0 = before
            post,d1 = after
            drop = pre - smooth[i]
            if (drop.min() < 8. or drop[near] < 10.
                    or post[near]-pre[near] < max(4.,2*self.rel_db)
                    or (d1-d0)/gap < .5 or abs(d1-staff) > self.rel_db
                    or abs(d0-staff) < .5*abs(gap)):
                continue
            if candidate is not None:
                return None  # multiple plausible transitions
            candidate = at
        return candidate

    def distant_from_staff(self, t0, t1, *, voice_conflict=False, sustained=False):
        """Opposing evidence for language-only admission, never an identity vote."""
        if self.profile != "dual_omni":
            return False
        with self._lock:
            if not self.sync_reliable(t0, t1):
                return False
            centers = self._centers()
            if set(centers) != {"client", "staff"}:
                return False
            refs = tuple(self._refs)
            ws = self._span(t0, t1)
        gap = centers["staff"] - centers["client"]
        # A repeatable two-input level drop supplies independent evidence.
        # Use the same position separation as a paired handoff in this case.
        if abs(gap) < max((2 if sustained else 3)*self.dir_db, 2*self.rel_db):
            return False
        good = self._good(ws)
        if len(good) < max(self.min_win, self.stab*len(ws)):
            return False
        if (any(w[LOSSA] or w[LOSSB] or w[GAPA] or w[GAPB] for w in ws)
                or any(x["penalty_db"] for x in self._processing(ws).values())):
            return False
        # Compare each microphone with itself. A quieter person at the same
        # position retains the inter-channel difference and is not penalized.
        near = 0 if gap > 0 else 1
        if sustained:
            # Without a voice model, require repeatable staff references,
            # a distant opening AND a large drop on both microphones. A quiet
            # speaker at their own position is not a reason to suppress text.
            if (not t0 + 5. <= t1 <= t0 + 10. or sum(r[3] == "staff" for r in refs) < 2
                    or (t1 > t0 + 5. and not self.distant_from_staff(t0, t0 + 5., sustained=True))):
                return False
        for i, role, drop in ((near, "staff", 6.), (1-near, "client", 3.)):
            normal = np.median([r[1+i] for r in refs if r[3] == role])
            if normal - np.median([w[MEDA+i] for w in good]) < drop + (3. if sustained else 0.):
                return False
            if sustained and any(w[MEDA+i] >= normal-1.5 for w in good[-3:]):
                return False
        progress = [(centers["staff"] - w[D])/gap for w in good]
        if sustained and t1 > t0 + 5.:
            return float(np.median(progress)) >= .5
        # Only a separate voice mismatch can break a noisy window vote.
        # The level drop on both channels and reliable sync remain mandatory.
        if voice_conflict and float(np.median(progress)) >= .5:
            return True
        return sum(x >= .45 for x in progress) >= self.stab * len(good)

    def paired_handoff(self, t0, t1, previous):
        """Bracket a single move between calibrated positions. No identity vote."""
        if self.profile != "dual_omni" or previous not in ("staff", "client"):
            return None
        with self._lock:
            centers = self._centers()
            if len(centers) != 2 or not self.sync_reliable(t0, t1):
                return None
            ws = self._span(t0, t1)
        other = "client" if previous == "staff" else "staff"
        if previous not in centers or other not in centers:
            return None
        gap = centers[other] - centers[previous]
        narrow = abs(gap) < 2*self.rel_db
        if (abs(gap) < max(2*self.dir_db, 1.5*self.rel_db)
                or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                or any(p["penalty_db"] for p in self._processing(ws).values())):
            return None
        good = [w for w in self._good(ws) if None not in (w[LEVA], w[LEVB])]
        n = max(3, self.min_win)
        if len(good) < 2*n:
            return None
        # Discard low-level windows relative to each input's own speech peaks.
        floors = [max(w[k] for w in good)-12. for k in (LEVA, LEVB)]
        speech = [w for w in good if w[LEVA] >= floors[0] and w[LEVB] >= floors[1]]
        if len(speech) < 2*n:
            return None
        z = [(w[D]-centers[previous])/gap for w in speech]
        # Require sustained movement, including the final voiced windows. A
        # lone loud syllable, a return to the first side or a dropout cannot split.
        for i in range(n, len(z)-n+1):
            if (max(z[i-n:i]) > .65 or min(z[i:]) < .45
                    or np.median(z[:i]) > .25 or np.median(z[i:]) < .75
                    or z[i-1] > .25 or z[i] < .75):
                continue
            # Averaging different distances can bring the learned positions
            # closer together. Require the actual move to cross both centers
            # and persist well outside the uncertainty in the reference gap.
            if narrow and (z[i-1] > 0. or z[i] < 1. or
                           (np.median(z[i:]) - np.median(z[i-n:i])) * abs(gap) < 3*self.rel_db):
                continue
            a, b = speech[i-1][TMID], speech[i][TMID]
            if b-a <= 3.1*self.win_s:
                return a, b
        return None

    def _clock_windows(self, t0, t1):
        """Only ppm jitter, never an uncalibrated, broken or misaligned pair."""
        with self._lock:
            if (self.profile != "dual_omni" or not t1 > t0
                    or self.sync_code(t0, t1) != "unsync" or self._clock_ok()):
                return None
            states = [self._side[s] for s in SIDES]
            if any(not st["hw_ok"] or st.get("settling") or st.get("loss")
                   or (st["disc_t"] is not None and st["disc_t"] >= t0)
                   for st in states):
                return None
            rs = self.resample_state()
            # Budget the observed rate scatter over the *whole* utterance.
            scatter_ms = sum(st["disp"] or 0. for st in states) * (t1 - t0) / 1000.
            if not rs["ok"] or not rs["residual_ms"] + scatter_ms <= self.align_tol_ms:
                return None
            ws = self._span(t0, t1)
            good = self._good(ws)
            # The end of a turn can include several windows of real silence.
            # Count one-sided activity against consistency, never missing PCM as silence.
            active = sum(max(w[VOA], w[VOB]) >= self.min_fr for w in ws)
            # A window closes only after its far edge plus the peer wait.
            # Require a continuous run, allowing for quantised midpoints.
            if (len(good) < max(self.min_win, self.stab * active)
                    or any(not w[FRA] or not w[FRB] for w in ws)
                    or ws[0][TMID] - t0 > self.win_s
                    or t1 - ws[-1][TMID] > self.wait_s + 1.5 * self.win_s
                    or any(y[TMID] - x[TMID] > self.win_s + 1e-6 for x, y in zip(ws, ws[1:]))
                    or any(w[k] for w in ws for k in (CLIPA, CLIPB, LOSSA, LOSSB, GAPA, GAPB))
                    or any(v["penalty_db"] for v in self._processing(ws).values())):
                return None
            return good, tuple((st["gaps"], st["restart"]) for st in states)

    def clock_voice_evidence(self, t0, t1):
        """Corroborate a voice without a timing vote or a calibration sample.

        Level difference and noise-relative levels must agree. A hotter
        input alone cannot qualify.
        """
        measured = self._clock_windows(t0, t1)
        if not measured:
            return None
        good, generation = measured
        stats = self._wstats(good)
        a, b = (stats[s]["snr"] for s in SIDES)
        if (a is None or b is None or not min(a, b) >= self.snr_db
                or not abs(a - b) >= 2 * self.rel_db):
            return None
        side, sign = ("a", 1) if a > b else ("b", -1)
        margin = max(self.dir_db, 2 * self.rel_db)
        levels = [sign * w[D] for w in good]
        if (min(levels) <= -self.rel_db
                or sum(d >= margin for d in levels) < self.stab * len(good)):
            return None
        delta = float(_middle(levels))
        with self._lock:
            client = self._centers().get("client")
            if (self.role_for_side(side) == "client"
                    or (client is not None and delta - sign * client < margin)):
                return None
        # The FFT in isolation must not stall the capture callback. A weaker
        # input is usable only when it carries a clear copy of this same voice.
        iso = self.isolation(t0, t1)
        if iso["code"] not in ("penetration", "single-voice") or iso["best"] != side:
            return None
        peer = "b" if side == "a" else "a"
        copy = (iso["code"] == "penetration" and min(a, b) >= 2 * self.snr_db
                and iso["penetration"][peer]["code"] == "penetration")
        return ClockVoiceEvidence(side, delta, generation, SIDES if copy else (side,),
                                  stats[side]["level"])

    def clock_background(self, t0, t1, ref):
        """Veto evidence only. Near input got quieter AND lost its advantage."""
        measured = self._clock_windows(t0, t1)
        if not measured or measured[1] != ref.generation:
            return False
        good = measured[0]
        level, sign = (MEDA, 1) if ref.near == "a" else (MEDB, -1)
        drop = 3 * self.rel_db
        # Compare the same utterance statistic on both sides of the lock.
        # A single loud syllable is fine, a return to the near position is not.
        levels = [w[level] for w in good]
        if None in levels or ref.near_db - _middle(levels) < drop:
            return False
        margin = ref.delta - drop
        return (margin >= self.rel_db and all(sign * w[D] < margin for w in good)
                and sum(abs(w[D]) <= self.rel_db for w in good) >= self.stab * len(good))

    def comparable_levels(self, t0, t1):
        """Two independent, uncalibrated levels. Compare only within each input."""
        good = self._clean_pair_windows(t0, t1, 2)
        if not good:
            return None
        return tuple(_middle([w[k] for w in good]) for k in (MEDA, MEDB))

    def position_change(self, t0, t1, *, require_rise=False):
        """Stable departure from client reference, without guessing identity."""
        displacement, arrival = self.client_motion(t0, t1)
        return arrival == "rise" if require_rise else displacement

    def stronger_client_position(self, t0, t1, *, allow_quiet_dip=False):
        """Does the same already localized client side dominate even more?

        A gain mismatch alone is insufficient. The near input must rise,
        the other must recede, and all good windows must stay on that side.
        """
        with self._lock:
            centers = self._centers()
            if self.profile != "dual_omni" or set(centers) != {"client"}:
                return False
            ref = centers["client"]
            side = "a" if ref > 0 else "b"
            if abs(ref) < 2*self.rel_db or self.role_for_side(side) != "client":
                return False
            refs = tuple(self._refs)
        good = self._clean_pair_windows(t0, t1, self.min_win)
        if not good or self.isolation(t0, t1)["two_voices"]:
            return False
        sign = 1 if ref > 0 else -1
        d = [w[D]*sign for w in good]
        if _middle(d) < max(self.iso_good_db, abs(ref)+2*self.rel_db):
            return False
        near = 0 if side == "a" else 1
        far = 1 - near
        baseline = [_middle([r[i+1] for r in refs]) for i in (0, 1)]
        if _middle([w[MEDA+far] for w in good]) - baseline[far] > -self.dir_db:
            return False
        weak = [i for i, x in enumerate(d) if x < abs(ref) - self.dir_db]
        if weak:
            # Only for a calibrated client veto. One quiet *interior* window
            # must not hide a rise if both inputs dipped together. Preserve
            # every window for contrast, direction and the far-input check.
            if (not allow_quiet_dip or len(weak) != 1 or weak[0] in (0, len(good)-1)
                    or len(good)-1 < max(self.min_win, self.stab*len(good))
                    or d[weak[0]] < self.dir_db
                    or any(good[weak[0]][MEDA+i] > baseline[i] - self.dir_db for i in (0, 1))):
                return False
            good = good[:weak[0]] + good[weak[0]+1:]
        return _middle([w[MEDA+near] for w in good]) - baseline[near] >= 2*self.rel_db

    def client_motion(self, t0, t1):
        """Separate a relative move from an independently audible arrival.

        A quiet arrival can qualify for a provisional translation only.
        It is insufficient for language selection or a microphone reference.
        """
        with self._lock:
            if self.profile != "dual_omni" or not self.sync_reliable(t0, t1):
                return False, None
            centers = self._centers()
            if set(centers) != {"client"}:
                return False, None
            refs = tuple(self._refs)
            ws = self._span(t0, t1)
        good = self._good(ws)
        if len(good) < self.min_win or len(good) < self.stab*len(ws):
            return False, None
        brief = len(good) < 2 * self.min_win
        st = self._wstats(ws)
        if any(v["snr"] is None or v["snr"] < 2*self.snr_db or v["clip"]
               or v["loss"] or v["gap"] for v in st.values()):
            return False, None
        rel = [w[D] - centers["client"] for w in good]
        delta = _middle(rel)
        sign = 1 if delta > 0 else -1
        directional = [w for w, dx in zip(good, rel) if dx * sign > self.dir_db]
        if (abs(delta) < self.rel_db or len(directional) < self.stab * len(rel)
                or self.isolation(t0, t1)["two_voices"]):
            return False, None
        # Direction alone needs the wider margin. Compare each input only
        # against its own reference, on the very same directional windows.
        moved = abs(delta) >= 2 * self.rel_db
        if any(p["penalty_db"] for p in self._processing(ws).values()):
            return moved and not brief, None
        # Coming closer to an already localized customer microphone is
        # insufficient evidence of a new arrival, even at high gain.
        if moved and delta * centers["client"] > 0 and self.stronger_client_position(t0, t1):
            return False, None
        near = 0 if delta > 0 else 1
        baseline = _middle([r[1 + near] for r in refs])
        gains = [w[MEDA + near] - baseline for w in directional]
        votes = sum(g > self.dir_db for g in gains)
        rise = _middle(gains)
        if brief:
            # Strong agreement on every window can rescue a short reply.
            # Keep the general movement and enrollment criteria unchanged.
            if moved and rise >= 3 * self.rel_db and votes == len(good):
                return False, "brief"
            return False, None
        if rise >= 2 * self.rel_db and votes >= self.stab * len(gains):
            return moved, "rise"
        if (moved and len(gains) >= 3 * self.min_win and rise >= 0.
                and votes >= self.min_win):
            return True, "quiet"
        return moved, None

    def interruption_end(self, start, first, limit, end):
        """Locate a return to the initial position inside a failed decoder chunk."""
        unit = 2 * self.win_s
        if (min(first-start, limit-first) < 4*unit or end-first < 7*unit
                or not self.sync_reliable(start,end)):
            return None
        # Separate stable initial, intermediate and returning voices. Never use
        # a gain contrast without motion in the difference between microphones.
        positions = []
        for a, b in ((start, first-unit), (first+self.win_s, (first+limit)/2+self.win_s), (end-3*unit, end)):
            good = self._clean_pair_windows(a, b, self.min_win+1)
            # close_windows intentionally keeps the newest window open to
            # wait for the partner. Only the live edge has this extra delay.
            grace = min(self.wait_s, self.win_s) if b == end else 0.
            if (not good or good[0][TMID]-a > unit or b-good[-1][TMID] > unit + grace
                    or self.isolation(a, b)["two_voices"]):
                return None
            positions.append(tuple(_middle([w[k] for w in good]) for k in (D, MEDA, MEDB)))
        old, mid, back = positions
        sign = 1 if mid[0] > old[0] else -1
        near = 1 if sign > 0 else 2
        def separation(x,y):
            return abs(x[0]-y[0]) + abs(x[near]-y[near])
        # The returning position must be closer to the initial one than
        # either is to the excursion, in both gain and relative channel level.
        if (abs(old[0]-back[0]) > 2*self.rel_db
                or 1.5 * separation(old,back) >= min(separation(mid,x) for x in (old,back))
                or not all(sign*(mid[0]-x[0]) >= self.rel_db
                           and mid[near]-x[near] >= 2*self.rel_db for x in (old,back))):
            return None
        # Compare a single boundary to no change. The cost of assigning
        # the next window to the middle instead of to the return is additive.
        rows = self._clean_pair_windows(first, end, 2*self.min_win)
        def distance(w, x):
            return abs(w[D]-x[0]) + abs(w[MEDA+near-1]-x[near])
        score = best = 0.
        at = None
        for i, w in enumerate(rows):
            if i and score > best and w[TMID]-rows[i-1][TMID] <= 1.5*self.win_s:
                best = score
                at = (w[TMID]+rows[i-1][TMID])/2
            score += distance(w, back) - distance(w, mid)
        if (at is not None and best > max(0.,score) + self.rel_db*self.min_win
                and first+3*unit < at < end-2*unit and at <= limit + unit):
            return min(at,limit)
        return None

    def returned_to_client(self, t0, cut, t1):
        """The first reply departs from the one known position and comes back.

        A CPU decoder already read the first part in the other language.
        The caller must also check the second text before committing a split.
        """
        return (t0 < cut < t1 and self.position_change(t0, cut, require_rise=True)
                and self.matches_client_position(cut, t1))

    def matches_client_position(self, cut, t1):
        """Both halves agree with the single learned customer position."""
        if cut is None or t1 is None or not 0 < cut < t1:
            return False
        with self._lock:
            centers = self._centers()
            if set(centers) != {"client"}:
                return False
            good = self._clean_pair_windows(cut, t1, 2 * self.min_win)
        if (not good or good[0][TMID] - cut > 2 * self.win_s
                or t1 - good[-1][TMID] > 2 * self.win_s + min(self.wait_s, self.win_s)
                or self.isolation(cut, t1)["two_voices"]):
            return False
        rel = [w[D] - centers["client"] for w in good]
        middle = len(rel) // 2
        return (abs(_middle(rel)) <= self.dir_db
                and abs(_middle(rel[:middle])) <= self.rel_db
                and abs(_middle(rel[middle:])) <= self.rel_db)

    def uncalibrated_shift(self, t0, t1):
        """A shift away from the only known position is not a role ID."""
        if self.profile != "dual_omni":
            return False
        centers = self._centers()
        if len(centers) != 1:
            return False
        ws = self._good(self._span(t0, t1))
        if len(ws) < self.min_win:
            return True
        shift = float(np.median([w[D] for w in ws])) - next(iter(centers.values()))
        return self._adaptive_pair(ws) and abs(shift) < self.iso_good_db

    def role_for_side(self, side: str):
        ""
        s = str(side).strip().lower()
        if s not in SIDES:
            return None
        for role, sd in self._role_side.items():
            if sd == s:
                return str(role)
        return None

    def side_for_role(self, role: str):
        ""
        r = str(role).strip()
        sd = self._role_side.get(r)
        if sd is None:
            for role, val in self._role_side.items():
                if str(role).strip().lower() == r.lower():
                    sd = val
                    break
        return sd if sd in SIDES else None

    def summary(self, t0: float, t1: float) -> dict:
        ""
        t0 = float(t0)
        t1 = float(t1)
        ws = self._span(t0, t1)
        dec, conf, code, info = self._decide(ws, t0, t1)
        meas = info["meas"]

        full = [w for w in ws if w[DONE] and w[D] is not None]
        if self.profile == "dual_cardioid" and info.get("cheap"):

            feats = {}
        else:
            feats = self._span_feats(full)
        qual = self.quality(t0, t1)
        cnt = {"no_data": {"a": 0, "b": 0}, "silent": {"a": 0, "b": 0},
               "voiced": {"a": 0, "b": 0}, "clip_frames": {"a": 0, "b": 0}}
        unm = inc = clip = 0
        for w in ws:
            if not w[DONE]:
                inc += 1
            if w[RSN].startswith("unmeasured"):
                unm += 1
            if w[CLIPA] or w[CLIPB]:
                clip += 1
            for i, s in enumerate(SIDES):
                cnt["voiced"][s] += w[VOA + i]
                cnt["clip_frames"][s] += w[CLIPA + i]
                if w[FRA + i] == 0:
                    cnt["no_data"][s] += 1
                elif w[VOA + i] == 0:
                    cnt["silent"][s] += 1
        lev = {}
        nz = {}
        snr = {}
        late = {"a": 0, "b": 0}
        for i, s in enumerate(SIDES):
            xs = [w[MEDA + i] for w in ws if w[MEDA + i] is not None]
            lev[s] = float(np.median(xs)) if xs else None

            fl = [w[FLA + i] for w in ws if w[FLA + i] is not None]
            nz[s] = float(np.median(fl)) if fl else None
            snr[s] = (lev[s] - nz[s]) if (lev[s] is not None
                                          and nz[s] is not None) else None
            late[s] = int(sum(1 for w in ws if w[LATE] and w[FRA + i]))
        code_s = self.sync_code(t0, t1)
        lag = feats.get("lag") if code_s is None else None
        with self._lock:

            pcm = {s: self._side[s]["s_idx"] / self.sr for s in SIDES}
        return _plain({
            "t0": t0, "t1": t1, "secs": t1 - t0,
            "pcm_s": pcm, "windows": len(ws),
            "measured": len(meas), "unmeasured": unm,
            "incomplete": inc, "clipped": clip,
            "no_data": cnt["no_data"], "silent": cnt["silent"],
            "voiced": cnt["voiced"], "clip_frames": cnt["clip_frames"],
            "late": late, "level": lev, "noise": nz, "snr": snr,
            "direction": dec, "conf": conf,
            "basis": code, "reason": code, "rel": info["rel"],
            "corr": feats.get("corr"), "sim": feats.get("sim"),
            "lag_samp": lag, "gcc_ratio": feats.get("ratio"),
            "sync_ok": code_s is None, "sync_code": code_s,
            "skew_ms": self.skew_ms(), "drift_ppm": self.drift_ppm(),
            "residual_ms": self.resample_state()["residual_ms"],
            "clock_ok": self._clock_ok(), "role_side": dict(self._role_side),
            "cls": {s: self._side[s]["cls"] for s in SIDES},
            "master": self.master,
            "profile": self.profile, "strategy": self.profile,
            "iso_blend": self._iso["blend"],
            "iso_code": self._iso["code"],
            "two_voices": bool(info.get("two")),
            "penetration": {s: float(info.get("pen", {}).get(s, 0.0))
                            for s in SIDES},
            "needs_nn": bool(info.get("needs_nn")),
            "quality": qual, "best": qual.get("best"),
            "input": {s: self.input_state(s) for s in SIDES},
            "state": self.state()})

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def state(self) -> dict:
        ""
        out = {}
        for s in SIDES:
            st = self._side[s]
            with self._lock:
                end = st["last_t"]
                nsp = len(st["spans"])
                nrm = len(st["ring"])
                act = self._clk_act(st, end or 0.0)
            out[s] = {"blocks": st["seq"], "s_idx": st["s_idx"],
                      "gaps": st["gaps"], "gap_streak": st["gap_streak"],
                      "gap_streak_s": round(st["gap_streak_s"], 4),
                      "gap_live": bool(st["gap_live"]),
                      "last_t": end, "loss": bool(st["loss"]),
                      "dup": st["dup"], "restart": st["restart"],
                      "bad_form": st["bad_form"], "empty": st["empty"],
                      "non_finite": st["non_finite"],
                      "last_seq": st["last_seq"],
                      "sr_meas": st["sr_meas"],
                      "floor_db": st["floor"], "voiced": st["voiced"],
                      "active_s": round(act, 3),
                      "drift_ppm": st["ppm"], "cls": st["cls"],
                      "spans": nsp, "disc_t": st["disc_t"],
                      "hw_ok": bool(st["hw_ok"]),
                      "hw_bad": st["hw_bad"], "disp": st["disp"],
                      "ring_blocks": nrm}

            iv = self.input_state(s)
            for k2 in ("speech", "level_db", "noise_db", "snr_db",
                       "voiced_frames", "clipped_frames", "healthy",
                       "gap", "code"):
                out[s][k2] = iv[k2]
        out["role_side"] = dict(self._role_side)
        out["calibrated"] = bool(self.calibrated)
        out["skew_ms"] = self.skew_ms()
        out["add_err"] = int(self._add_err)
        out["profile"] = self.profile
        out["iso_blend"] = self._iso["blend"]
        out["iso_code"] = self._iso["code"]
        out["calib_ready"] = bool(self._cal["pen"]["a"] is not None
                                  or self._cal["pen"]["b"] is not None)
        out["fft"] = int(self._cost["fft"])
        return _plain(out)

    # ==================================================================

    # ==================================================================

    def _cost_reset(self) -> None:
        ""
        self._cost = {"ms": {}, "fft": 0, "gcc": 0, "features": 0,
                      "blocks": 0, "windows": 0}
        self._cost_tls = threading.local()

    def _bump(self, key: str, n: int = 1) -> None:
        ""
        loc = getattr(self._cost_tls, "n", None)
        if loc is None:
            loc = self._cost_tls.n = {}
        loc[key] = loc.get(key, 0) + n
        with self._lock:
            for k, v in loc.items():
                if v:
                    self._cost[k] += v
                    loc[k] = 0

    def _cost_add(self, name: str, dt: float) -> None:
        ""
        loc = getattr(self._cost_tls, "ms", None)
        if loc is None:
            loc = self._cost_tls.ms = {}
        e = loc.get(name)
        if e is None:
            e = loc[name] = [0.0, 0]
        e[0] += dt
        e[1] += 1
        with self._lock:
            for k, v in loc.items():
                if not v[1]:
                    continue
                st = self._cost["ms"].get(k)
                if st is None:
                    st = self._cost["ms"][k] = {"total": 0.0, "calls": 0,
                                                "ema": 0.0}
                st["total"] += v[0]
                st["calls"] += v[1]
                avg = v[0] / v[1]
                st["ema"] = (avg if st["calls"] == v[1]
                             else st["ema"] + self.cost_ema * (avg
                                                                - st["ema"]))
                v[0] = 0.0
                v[1] = 0

    @contextlib.contextmanager
    def _stage(self, name: str):
        ""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._cost_add(name, time.perf_counter() - t0)

    def cost(self) -> dict:
        ""
        with self._stage("cost"):
            out = {}
            for k, v in self._cost["ms"].items():
                out[k] = {"ms": round(1000.0 * v["ema"], 4),
                          "ms_total": round(1000.0 * v["total"], 4),
                          "calls": v["calls"]}
            return _plain({"stages": out, "fft": self._cost["fft"],
                           "gcc": self._cost["gcc"],
                           "features": self._cost["features"],
                           "blocks": self._cost["blocks"],
                           "windows": self._cost["windows"],
                           "profile": self.profile})

    def set_profile(self, profile: str) -> str:
        ""
        p = str(profile).strip().lower()
        if p not in PROFILES:
            return self.profile
        with self._lock:
            if p == self.profile:
                return self.profile
            self.profile = p
            self._cal = self._new_cal()
            self._iso = {"blend": 0.5, "n": 0, "gain_min": None,
                         "code": "warmup"}
            for s in SIDES:
                st = self._side[s]
                st["fring"].clear()
                st["sp_state"] = False
                st["sp_run"] = 0
                st["sp_off"] = 0
                st["sp_on_t"] = None
            self._feat.clear()
            self._cost_reset()
        return self.profile

    def _new_cal(self) -> dict:
        ""
        return {"near": {"a": None, "b": None},
                "pen": {"a": None, "b": None},
                "n": {"a": 0, "b": 0},
                "spread": {"a": None, "b": None}}

    def _iso_target(self, gain: float) -> float:
        ""
        lo = self.iso_poor_db
        hi = self.iso_good_db
        if gain >= hi:
            return 0.0
        if gain <= lo:
            return 1.0
        return float((hi - gain) / (hi - lo))

    def _iso_step(self, target: float) -> None:
        ""
        with self._lock:
            b = self._iso["blend"]
            self._iso["blend"] = min(1.0, max(0.0, b + self.iso_ema
                                              * (target - b)))
            self._iso["n"] += 1
            self._iso["gain_min"] = (target if self._iso["gain_min"] is None
                                     else min(self._iso["gain_min"], target))
            self._iso["code"] = "measured"

    def _cal_tick(self, w: tuple) -> None:
        ""
        dom = None
        for i, s in enumerate(SIDES):
            oth = 1 - i
            if (w[ACTA + i] and w[QUIA + oth] and not w[CLIPA + i]
                    and not w[CLIPA + oth] and not w[GAPA + i]
                    and not w[GAPA + oth] and not w[LOSSA + i]
                    and not w[LOSSA + oth] and w[MEDA + i] is not None
                    and w[LEVA + oth] is not None):
                dom = (s, float(w[MEDA + i]) - float(w[LEVA + oth]),
                       float(w[MEDA + i]))
                break
        if dom is None:
            if w[ACTA] and w[ACTB] and not w[CLIPA] and not w[CLIPB]:
                self._iso_step(1.0)
            return
        s, gain, near = dom
        with self._lock:
            c = self._cal
            prev = c["pen"][s]
            dev = abs(gain - prev) if prev is not None else 0.
            c["pen"][s] = (gain if prev is None
                           else prev + self.calib_ema * (gain - prev))
            prev = c["near"][s]
            c["near"][s] = (near if prev is None
                            else prev + self.calib_ema * (near - prev))
            prev = c["spread"][s]
            c["spread"][s] = (dev if prev is None
                              else prev + self.spread_ema * (dev - prev))
            c["n"][s] += 1
        self._iso_step(self._iso_target(gain))

    def _wstats(self, ws: list) -> dict:
        ""
        if _audio_rs is not None:
            return _audio_rs.stats(ws, (MEDA, FLA, LEVA, ONA, OFFA, VOA, FRA, CLIPA,
                                        GAPA, LOSSA, ACTA, QUIA))
        out = {}
        for i, s in enumerate(SIDES):
            lev = [w[MEDA + i] for w in ws if w[MEDA + i] is not None]
            fl = [w[FLA + i] for w in ws if w[FLA + i] is not None]
            on = [w[ONA + i] for w in ws if w[ONA + i] is not None]
            off = [w[OFFA + i] for w in ws if w[OFFA + i] is not None]
            v = {"level": float(np.median(lev)) if lev else None,
                 "noise": float(np.median(fl)) if fl else None,
                 "loud": (float(np.median([w[LEVA + i] for w in ws
                                           if w[LEVA + i] is not None]))
                          if any(w[LEVA + i] is not None for w in ws)
                          else None),
                 "voiced": int(sum(w[VOA + i] for w in ws)),
                 "frames": int(sum(w[FRA + i] for w in ws)),
                 "clip": int(sum(w[CLIPA + i] for w in ws)),
                 "gap": bool(any(w[GAPA + i] for w in ws)),
                 "loss": bool(any(w[LOSSA + i] for w in ws)),
                 "act": int(sum(1 for w in ws if w[ACTA + i])),
                 "quiet": int(sum(1 for w in ws if w[QUIA + i])),
                 "on": (float(min(on)) if on else None),
                 "off": (float(max(off)) if off else None),
                 "n": len(ws)}
            v["snr"] = (v["level"] - v["noise"]) if (v["level"] is not None
                                                     and v["noise"]
                                                     is not None) else None
            out[s] = v
        return out

    def input_state(self, side: str) -> dict:
        ""
        st = self._side.get(side)
        if st is None:
            return _plain({"speech": False, "level_db": None,
                           "noise_db": None, "snr_db": None,
                           "voiced_frames": 0, "clipped_frames": 0,
                           "t_last": None, "healthy": False, "gap": False,
                           "code": "no-side"})
        with self._stage("input_state"):
            with self._lock:
                fr = list(st["fring"])
                t_last = st["last_t"]
                gap_live = bool(st["gap_live"])
                loss = bool(st["loss"])
                glast = st["gap_last"]
                floor = st["floor"]
                sp = bool(st["sp_state"])
        w = fr[-1] if fr else None
        lev = (w.med if w is not None else None)
        nz = (w.floor if w is not None else floor)
        if lev is None and w is not None:
            lev = w.loud
        snr = (lev - nz) if (lev is not None and nz is not None) else None
        now = None
        for s2 in SIDES:
            v = self._side[s2]["last_t"]
            if v is not None:
                now = v if now is None else max(now, v)
        gap = bool(gap_live or (glast is not None and t_last is not None
                                and t_last - glast <= self.gap_recent_s))
        stale = bool(now is not None and t_last is not None
                     and now - t_last > self.stale_s)
        healthy = bool(t_last is not None and not loss and not gap
                       and not stale and floor is not None)
        if sp:
            code = "ok"
        elif t_last is None:
            code = "no-data"
        elif loss:
            code = "loss"
        elif gap:
            code = "gap"
        elif stale:
            code = "stale"
        elif floor is None:
            code = "warmup"
        elif w is not None and w.voiced > 0:
            code = "short"
        else:
            code = "silent"
        return _plain({"speech": sp, "level_db": lev, "noise_db": nz,
                       "snr_db": snr,
                       "voiced_frames": (int(w.voiced) if w else 0),
                       "clipped_frames": (int(w.clip) if w else 0),
                       "t_last": t_last, "healthy": healthy, "gap": gap,
                       "code": code})

    def quality(self, t0: float, t1: float) -> dict:
        ""
        a, b = self._bounds(t0, t1)
        with self._stage("quality"):
            all_ws = self._span(a, b)
            all_st = self._wstats(all_ws)
            ws = (self._meas(all_ws) if self.profile == "dual_cardioid"
                  else [w for w in all_ws
                        if w[DONE] and w[D] is not None])
            st = self._wstats(ws)
            holes = {"a": 0, "b": 0}
            if self.profile == "dual_cardioid":
                for w in all_ws:
                    h = self._hole(w)
                    if h is not None:
                        holes[h] += 1
            out = {}
            for s in SIDES:
                v = st[s]
                if all_st[s]["frames"] == 0:
                    ok, reason = False, f"no-data:{s}"
                elif not ws:
                    ok, reason = False, f"windows:{len(ws)}"
                elif v["loss"]:
                    ok, reason = False, f"loss:{s}"
                elif v["gap"] or holes[s]:
                    ok, reason = False, f"gap:{s}"
                elif v["clip"]:
                    ok, reason = False, f"clipped:{s}"
                elif v["voiced"] == 0:
                    ok, reason = False, f"silent:{s}"
                elif v["noise"] is None:
                    ok, reason = False, "warmup"
                elif v["voiced"] < self.q_min_fr:
                    ok, reason = False, "few-frames"
                elif v["snr"] is None or v["snr"] < self.snr_db:
                    ok, reason = False, "low-snr"
                else:
                    ok, reason = True, "ok"
                out[s] = {"level_db": v["level"], "noise_db": v["noise"],
                          "snr_db": v["snr"], "clipped": v["clip"],
                          "voiced": v["voiced"], "ok": ok, "reason": reason}
            processing = self.input_processing(b)
            for s in SIDES:
                out[s].update(processing[s])
            best = None
            good = [s for s in SIDES if out[s]["ok"]]
            if len(good) == 1:
                best = good[0]
            elif len(good) == 2:
                sa, sb = good
                da, dbv = (out[s]["snr_db"] - out[s]["penalty_db"] for s in good)
                if da is not None and dbv is not None \
                        and abs(da - dbv) > 1e-9:
                    best = sa if da > dbv else sb
            out["best"] = best
            out["strategy"] = self.profile
            out["windows"] = len(ws)
            return _plain(out)

    @staticmethod
    def _paired_edge(windows, key):
        deltas = [(w[key+1] - w[key])*1000. for w in windows
                  if w[key] is not None and w[key+1] is not None]
        return float(np.median(deltas)) if deltas else None

    def isolation(self, t0: float, t1: float) -> dict:
        ""
        a, b = self._bounds(t0, t1)
        with self._stage("isolation"):
            ws = [w for w in self._span(a, b)
                  if w[DONE] and w[D] is not None]
            st = self._wstats(ws)
            both = [w for w in ws if w[ACTA] and w[ACTB]]
            gain = {"a": [], "b": []}
            for w in ws:
                for i, s in enumerate(SIDES):
                    oth = 1 - i
                    if (w[ACTA + i] and not w[ACTA + oth]
                            and w[MEDA + i] is not None
                            and w[LEVA + oth] is not None):
                        gain[s].append(float(w[MEDA + i])
                                       - float(w[LEVA + oth]))
            cal = self._cal
            g = {}
            for s in SIDES:
                g[s] = (float(np.mean(gain[s])) if gain[s]
                        else cal["pen"][s])
            feats = self._span_feats(both) if both else {}
            corr = feats.get("corr")
            spec = feats.get("sim")
            lag = feats.get("lag")
            lag_ms = (lag / self.sr * 1000.0) if (lag is not None
                                                  and self.sync_code(a, b)
                                                  is None) else None
            on = off = None
            if st["a"]["on"] is not None and st["b"]["on"] is not None:
                on = (st["b"]["on"] - st["a"]["on"]) * 1000.0
            if st["a"]["off"] is not None and st["b"]["off"] is not None:
                off = (st["b"]["off"] - st["a"]["off"]) * 1000.0
            if self.profile == "dual_omni":
                # An onset on A and a different syllable seconds later on B
                # are not two observations of the same acoustic event.
                on = self._paired_edge(both, ONA)
                off = self._paired_edge(both, OFFA)
            snr = {s: st[s]["snr"] for s in SIDES}
            dom = "a"
            if (snr["b"] or 0.0) > (snr["a"] or 0.0):
                dom = "b"
            pen = {}
            for s in SIDES:
                if not both:
                    code = ("speaker" if st[s]["act"]
                            else ("quiet" if st[s]["quiet"]
                                  else "not-measured"))
                    pen[s] = {"conf": 0.0, "code": code}
                    continue
                if st[s]["clip"]:
                    pen[s] = {"conf": 0.0, "code": "clipped"}
                    continue
                if corr is None and spec is None:
                    pen[s] = {"conf": 0.0, "code": "not-measured"}
                    continue
                signs = 0
                if snr[s] is not None and snr[s] >= self.iso_voice_db:
                    signs += 1
                if corr is not None and corr >= self.iso_corr:
                    signs += 1
                if spec is not None and spec >= self.iso_spec:
                    signs += 1
                if on is not None and off is not None \
                        and abs(on) <= self.iso_edge_ms \
                        and abs(off) <= self.iso_edge_ms:
                    signs += 1
                conf = 0.18 * signs
                if s == dom:
                    conf *= 0.6
                pen[s] = {"conf": round(min(self.pen_cap, conf), 3),
                          "code": ("penetration"
                                   if min(self.pen_cap, conf) >= self.pen_min
                                   else "weak")}
            ind = 0
            if corr is not None and corr <= self.iso_corr_lo:
                ind += 1
            if spec is not None and spec <= self.iso_spec_lo:
                ind += 1
            if on is not None and abs(on) > self.iso_edge_ms:
                ind += 1
            if off is not None and abs(off) > self.iso_edge_ms:
                ind += 1
            loud = all((snr[s] or 0.0) >= self.iso_voice_db for s in SIDES)
            clipped = bool(st["a"]["clip"] or st["b"]["clip"])
            two = bool(both and loud and not clipped
                       and ind >= self.iso_votes)
            if not ws:
                code = "no-data"
            elif st["a"]["frames"] == 0 or st["b"]["frames"] == 0:
                code = "no-data:" + ("a" if st["a"]["frames"] == 0 else "b")
            elif any(st[s]["loss"] for s in SIDES) \
                    or any(st[s]["gap"] for s in SIDES):
                code = "gap"
            elif clipped:
                code = "clipped"
            elif two:
                code = "two-voices"
            elif not both:
                code = "single-voice"
            elif corr is None and spec is None:
                code = "not-measured"
            elif pen[dom]["code"] != "penetration" \
                    and pen["b" if dom == "a" else "a"]["code"] \
                    == "penetration":
                code = "penetration"
            else:
                code = "weak"
            needs = bool(both and not two and not clipped
                         and pen["a"]["code"] != "penetration"
                         and pen["b"]["code"] != "penetration")
            blend = 1.0 if self.profile == "dual_omni" else self._iso["blend"]
            spans = {}
            for s in SIDES:
                spans[s] = ([st[s]["on"], st[s]["off"]]
                            if st[s]["on"] is not None
                            and st[s]["off"] is not None else None)
            return _plain({"gain_ab_db": g["a"], "gain_ba_db": g["b"],
                           "corr": corr, "lag_ms": lag_ms,
                           "spectral": spec, "onset_ms": on,
                           "offset_ms": off,
                           "level_over_noise": snr,
                           "penetration": pen, "two_voices": two,
                           "iso_blend": blend, "strategy": self.profile,
                           "code": code, "spans": spans,
                           "needs_nn": needs, "votes": int(ind),
                           "best": dom, "windows": len(ws),
                           "both_windows": len(both)})

    def calib(self) -> dict:
        ""
        with self._stage("calib"):
            cal = self._cal
            nz, near, n, sp = {}, {}, {}, {}
            frames = {}
            for s in SIDES:
                stt = self._side[s]
                nz[s] = stt["floor"]
                frames[s] = int(stt["voiced"])
                near[s] = cal["near"][s]
                n[s] = int(cal["n"][s])
                sp[s] = cal["spread"][s]
            ready = bool(all(nz[s] is not None for s in SIDES)
                         and all(frames[s] >= self.calib_fr
                                 for s in SIDES))
            cnt = n["a"] + n["b"]
            rel = min(1.0, cnt / max(1.0, 2.0 * self.calib_n))
            sd = max([v for v in sp.values() if v is not None] + [0.0])
            rel = round(max(0.0, rel * (1.0 - min(1.0, sd / self.calib_rel_db))),
                        3)
            gd = None
            if near["a"] is not None and near["b"] is not None:
                gd = near["a"] - near["b"]
            code = "ok"
            if not ready:
                for s in SIDES:
                    if frames[s] == 0:
                        code = f"no-data:{s}"
                        break
                else:
                    code = "warmup"
            return _plain({"noise": nz, "near": near,
                           "penetration": {"ab": cal["pen"]["a"],
                                           "ba": cal["pen"]["b"]},
                           "gain_diff_db": gd, "reliability": rel,
                           "ready": ready, "n": n, "spread": sp,
                           "iso_blend": self._iso["blend"],
                           "strategy": self.profile, "code": code})

    def teach_ok(self, t0: float, t1: float):
        ""
        a, b = self._bounds(t0, t1)
        with self._stage("teach"):
            ws = self._meas(self._span(a, b))
            if not ws:
                return False, f"windows:{len(ws)}"
            sc = self.sync_code(a, b)
            if sc is not None:
                return False, f"sync:{sc}"
            st = self._wstats(ws)
            for s in SIDES:
                v = st[s]
                if v["frames"] == 0:
                    return False, f"no-data:{s}"
                if v["loss"]:
                    return False, f"loss:{s}"
                if v["gap"]:
                    return False, f"gap:{s}"
                if v["clip"]:
                    return False, f"clipped:{s}"
            if st["a"]["voiced"] == 0 and st["b"]["voiced"] == 0:
                return False, "silent"
            iso = self.isolation(a, b)
            if iso["two_voices"]:
                return False, "two-voices"
            gm = [v for v in (iso["gain_ab_db"], iso["gain_ba_db"])
                  if v is not None]
            if not gm or min(gm) < self.iso_good_db:
                return False, "weak-isolation"
            dom = None
            for s in SIDES:
                if st[s]["act"] >= self.cardi_win and \
                        st[s]["act"] > st["b" if s == "a" else "a"]["act"]:
                    dom = s
            if dom is None:
                oth = {s: ("b" if s == "a" else "a") for s in SIDES}
                side = None
                for s in SIDES:
                    c1 = iso["penetration"][s]["conf"]
                    c2 = iso["penetration"][oth[s]]["conf"]
                    if c1 >= self.pen_min and c1 > c2:
                        side = oth[s]
                if side is None:
                    if iso["code"] == "not-measured":
                        return False, "not-measured"
                    return False, "penetration-unresolved"
                dom = side
            if st[dom]["voiced"] < self.q_min_fr:
                return False, "few-frames"
            flips = 0
            prev = None
            for w in ws:
                cur = ("a" if w[ACTA] and not w[ACTB]
                       else ("b" if w[ACTB] and not w[ACTA] else None))
                if cur is not None and prev is not None and cur != prev:
                    flips += 1
                if cur is not None:
                    prev = cur
            if flips > self.teach_flip:
                return False, "overlap"
            return True, "ok"

    def _solo_side(self, ws: list):
        ""
        if _audio_rs is not None:
            rows = [(bool(w[ACTA]), bool(w[ACTB]), bool(w[QUIA]), bool(w[QUIB])) for w in ws]
            return _audio_rs.solo(rows, self.min_win, self.cardi_win)
        n = len(ws)
        if n < self.min_win:
            return None
        for i, s in enumerate(SIDES):
            oth = 1 - i
            a = sum(1 for w in ws if w[ACTA + i])
            q = sum(1 for w in ws if w[QUIA + oth])
            if a >= self.cardi_win and a * 2 > n and q * 2 > n:
                return s
        return None

    def _hole(self, w) -> str:
        ""
        fa, fb = w[FRA], w[FRB]
        if fb * 2 < fa:
            return "b"
        if fa * 2 < fb:
            return "a"
        return None

    def _meas(self, ws: list) -> list:
        ""
        need = self.min_fr
        out = []
        for w in ws:
            if w[LOSSA] or w[LOSSB] or w[GAPA] or w[GAPB]:
                continue
            if self._hole(w) is not None:
                continue
            if w[DONE] or w[VOA] >= need or w[VOB] >= need:
                out.append(w)
        return out

    def _solo_conf(self, ws: list, side: str) -> tuple:
        ""
        i = 0 if side == "a" else 1
        n = len(ws)
        a = max(1, sum(1 for w in ws if w[ACTA + i]))
        q = sum(1 for w in ws if w[QUIA + (1 - i)])
        mg = [w[MEDA + i] - w[FLA + i] for w in ws
              if w[MEDA + i] is not None and w[FLA + i] is not None]
        if _audio_rs is not None:
            conf = _audio_rs.cardioid_confidence(a, n, mg, self.act_db)
        else:
            marg = (float(np.median(mg)) - self.act_db) if mg else 0.0
            conf = min(0.75, 0.45 + 0.20 * (a / float(n))
                       + max(0.0, marg) / 24.0)
        d = [w[D] for w in ws if w[D] is not None]
        tag = f"d{float(np.median(d)):+.1f}" if d else "d?"
        return (round(conf, 3), f"cardi:{n}/{a}/q{q}/{tag}")

    def _decide_cardioid(self, ws: list, t0: float, t1: float):
        ""
        info = {"meas": [], "rel": [], "n": 0, "votes": 0, "basis": "",
                "cheap": False, "two": False, "needs_nn": False,
                "pen": {"a": 0.0, "b": 0.0}}
        if not ws:
            return (None, 0.0, "windows:0", info)
        fresh = [w for w in ws if w[TMID] >= t1 - self.fresh_s]
        if not fresh:
            return (None, 0.0, "expired", info)
        ws = fresh
        fr = [sum(w[FRA + i] for w in ws) for i in range(2)]
        vo = [sum(w[VOA + i] for w in ws) for i in range(2)]
        for i, s in enumerate(SIDES):
            if fr[i] == 0:
                return (None, 0.0, f"no-data:{s}", info)
        for i, s in enumerate(SIDES):
            if any(w[LOSSA + i] for w in ws):
                return (None, 0.0, f"loss:{s}", info)
        for i, s in enumerate(SIDES):
            if any(w[GAPA + i] for w in ws):
                return (None, 0.0, f"gap:{s}", info)
        for s in SIDES:
            if any(self._hole(w) == s for w in ws):
                return (None, 0.0, f"gap:{s}", info)
        if vo[0] == 0 and vo[1] == 0:
            return (None, 0.0, "silent", info)
        meas = self._meas(ws)
        if not meas:
            for i, s in enumerate(SIDES):
                if sum(w[CLIPA + i] for w in ws):
                    return (None, 0.0, f"clipped:{s}", info)
            if any(not w[DONE] for w in ws):
                return (None, 0.0, f"incomplete:{len(ws)}", info)
            return (None, 0.0, f"unmeasured:{len(ws)}", info)
        if len(meas) < self.min_win:
            return (None, 0.0, f"windows:{len(meas)}", info)
        for i, s in enumerate(SIDES):
            if sum(w[CLIPA + i] for w in meas):
                return (None, 0.0, f"clipped:{s}", info)
        info["meas"] = meas
        info["n"] = len(meas)
        solo = self._solo_side(meas)
        if solo is not None and self._iso["blend"] >= 0.6:

            omni = self._decide_omni(ws, t0, t1)
            if omni[0] is not None and omni[0] != solo:
                solo = None
        if solo is not None:
            conf, basis = self._solo_conf(meas, solo)
            info["cheap"] = True
            info["basis"] = basis
            return (solo, conf, basis, info)
        iso = self.isolation(t0, t1)

        self._iso["code"] = str(iso["code"])
        info["needs_nn"] = bool(iso["needs_nn"])
        pen = iso["penetration"]
        info["pen"] = {s: pen[s]["conf"] for s in SIDES}
        if iso["two_voices"]:
            info["two"] = True
            info["basis"] = "two-voices"
            return (None, 0.0, "two-voices", info)
        cand = None
        for s in SIDES:
            oth = "b" if s == "a" else "a"
            if pen[s]["conf"] >= self.pen_min and \
                    pen[s]["conf"] > pen[oth]["conf"]:
                cand = (oth, pen[s]["conf"])
        if cand is not None:
            side, pc = cand
            conf = min(0.75, 0.45 + 0.5 * (pc - self.pen_min))
            info["basis"] = f"pen:{side}/{pc:.2f}"
            return (side, round(conf, 3), info["basis"], info)
        omni = self._decide_omni(ws, t0, t1)
        if omni[0] is not None:
            info.update({"meas": omni[3]["meas"], "rel": omni[3]["rel"],
                         "votes": omni[3]["votes"],
                         "basis": "blend:" + omni[2]})
            wgt = 0.6 + 0.4 * self._iso["blend"]
            return (omni[0], round(min(0.75, omni[1] * wgt), 3),
                    info["basis"], info)
        info["basis"] = omni[2]
        return (None, 0.0, omni[2], info)

    def trace(self) -> dict:
        ""
        with self._lock:
            wins = [list(w) for w in self._w]
            opens = sorted(self._open)
            shifts = [list(p) for p in self._shifts]
            maps = {s: self._side[s]["map"].snapshot() for s in SIDES}
            spans = {s: list(self._side[s]["spans"]) for s in SIDES}
        return _plain({
            "sides": self.state(),
            "windows": wins,
            "window_fields": ["key", "t_mid", "d", "med_a", "med_b",
                              "fr_a", "fr_b", "vo_a", "vo_b", "ns_a",
                              "ns_b", "clip_a", "clip_b", "floor_a",
                              "floor_b", "late", "done", "reason",
                              "on_a", "on_b", "off_a", "off_b",
                              "gap_a", "gap_b", "loss_a", "loss_b",
                              "act_a", "act_b", "qui_a", "qui_b",
                              "loud_a", "loud_b"],
            "open": opens,
            "refs": [list(r) for r in self._refs],
            "offsets": dict(self._off),
            "role_side": dict(self._role_side),
            "shifts": shifts,
            "shift_fields": ["t_mid", "lag_samp", "conf", "ok",
                             "polarity", "ratio", "win_s"],
            "spans": {s: [list(x) for x in spans[s]] for s in SIDES},
            "maps": {s: [list(x) for x in maps[s]] for s in SIDES},
            "skew_ms": self.skew_ms(), "calibrated": self.calibrated,
            "drift_ppm": self.drift_ppm(),
            "resample": self.resample_state(),
            "est_win": self.est_win, "late": self._late,
            "closed": self._closed, "features": dict(self._feat),
            "add_err": self._add_err, "cdbs": len(self._cdbs),
            "master": self.master, "cfg": dict(self.cfg),
            "profile": self.profile, "iso": dict(self._iso),
            "calib": self.calib(), "cost": self.cost(),
            "vad": {s: {"speech": bool(self._side[s]["sp_state"]),
                        "run": int(self._side[s]["sp_run"]),
                        "off": int(self._side[s]["sp_off"]),
                        "t_sp": self._side[s]["sp_t"],
                        "on_t": self._side[s]["sp_on_t"],
                        "end_t": self._side[s]["sp_end_t"],
                        "level_db": self._side[s]["lv_last"],
                        "peak_db": self._side[s]["pk_last"],
                        "gap_last": self._side[s]["gap_last"],
                        "feat_windows": len(self._side[s]["fring"])}
                    for s in SIDES}})

    def reset(self) -> None:
        ""
        self._side = {s: self._new_side(s) for s in SIDES}
        self._open = {}
        self._w.clear()
        self._cdbs.clear()
        self._refs.clear()
        self._off.clear()
        self._role_side.clear()
        self._feat.clear()
        self._shifts.clear()
        self._skew = 0.0
        self._spread_ms = 0.0
        self._ppm_ac = None
        self.est_win = self.est_win0
        self.calibrated = False
        self._late = 0
        self._closed = 0
        self._add_err = 0
        self._chain_t = None
        self._cal = self._new_cal()
        self._iso = {"blend": 0.5, "n": 0, "gain_min": None,
                     "code": "warmup"}
        self._cost_reset()
