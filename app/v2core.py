# -*- coding: utf-8 -*-
""
from __future__ import annotations

import re

import numpy as np

ROUTER_MARGIN = 0.25
ROUTER_MIN = 0.55
MIC_PREF_DUAL = 0.15
MIC_BAL_W = 0.22
MIC_BAL_BOOST = 1.4

MIC_BAL_DEAD_DB = 1.0
MIC_BAL_FULL_DB = 3.5
DIAR_STRONG = 0.35
VOICE_STRONG = 0.30
VOICE_WEAK = 0.10
LANG_BIAS = 0.20
Q_LOW = 0.60
Q_MARGIN_EXTRA = 0.10

HYST_IN = 0.55

HYST_OUT = 0.40
MIN_RUN_S = 0.15
OVER_THR = 0.5
OVER_SHARE = 0.30

def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)

def max_run(act: np.ndarray, ch: int, close_gap: int = 1) -> int:
    ""
    v = np.asarray(act[:, ch], dtype=np.int8)
    if not v.any():
        return 0
    d = np.diff(np.concatenate(([0], v, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    merged = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] <= close_gap:
            merged[-1][1] = e
        else:
            merged.append([int(s), int(e)])
    return max(e - s for s, e in merged)

def overlap_share(probs, thr: float = OVER_THR) -> float:
    ""
    if probs is None or len(probs) == 0:
        return 0.0
    act = probs > thr
    return float((act.sum(axis=1) >= 2).mean())

def joined_channel(probs_row, cur: int, thr: float = OVER_THR) -> int | None:
    ""
    on = [c for c in range(len(probs_row))
          if c != cur and float(probs_row[c]) > thr]
    if not on:
        return None
    return max(on, key=lambda c: float(probs_row[c]))

def mic_balance_weight(dev_db: float) -> tuple[str | None, float]:
    ""
    a = abs(float(dev_db))
    if a <= MIC_BAL_DEAD_DB:
        return None, 0.0
    role = "staff" if dev_db > 0 else "client"
    w = clamp01((a - MIC_BAL_DEAD_DB) / (MIC_BAL_FULL_DB - MIC_BAL_DEAD_DB))
    return role, w * MIC_BAL_W

# ---------------------------------------------------------------------------
class SpeakerBus:
    ""

    def __init__(self, n_ch: int = 8):
        self.n_ch = n_ch
        self.bind: dict[int, str] = {}

    def reset(self) -> None:
        self.bind.clear()

    def unrole(self, role: str) -> None:
        ""
        for c in [c for c, r in self.bind.items() if r == role]:
            del self.bind[c]

    # ------------------------------------------------------------------
    def dominant(self, probs: np.ndarray, prev: int | None = None,
                 hyst_in: float = HYST_IN, hyst_out: float = HYST_OUT,
                 min_run_s: float = MIN_RUN_S) -> tuple[int | None, float]:
        ""
        if probs is None or len(probs) == 0:
            return None, 0.0
        act = probs > 0.5                       # [frames, n_ch]
        share = act.mean(axis=0)
        if min_run_s > 0.0:
            need = max(1, int(min_run_s * 100))
            for k in range(share.shape[0]):
                if share[k] > 0.0 and max_run(act, k) < need:
                    share[k] = 0.0
        ch = int(np.argmax(share))
        if prev is not None and 0 <= prev < share.shape[0] \
                and prev != ch and share[prev] >= hyst_out \
                and (share[prev] >= share[ch] or share[ch] < hyst_in):
            ch = prev
        best = float(share[ch])
        other = float(np.max(np.delete(share, ch))) if len(share) > 1 else 0.0
        if best < 0.25:

            return None, 0.0
        conf = clamp01((best - other) / max(best, 1e-6) * min(1.0, best / 0.5))
        return ch, conf

    def arg(self, ch: int | None, conf: float) -> dict[str, float]:
        ""
        if ch is None or conf <= 0.0:
            return {"staff": 0.0, "client": 0.0}
        role = self.bind.get(ch)
        if role is None:
            return {"staff": 0.0, "client": 0.0}
        a = DIAR_STRONG * conf
        return {role: a, "staff" if role == "client" else "client": 0.0}

    def bind_from(self, ch: int | None, role: str, conf: float,
                  min_conf: float = 0.35) -> bool:
        ""
        if ch is None or conf < min_conf:
            return False
        cur = self.bind.get(ch)
        if cur is not None and cur != role:
            return False
        self.bind[ch] = role
        return True

# ---------------------------------------------------------------------------
def score_roles(diar_arg: dict[str, float],
                sims: dict[str, float] | None,
                mic_role: str | None,
                lang: str | None, lang_prob: float,
                staff_lang: str | None, cust_lang: str | None,
                confused: frozenset[str] = frozenset(),
                mic_bias: dict[str, float] | None = None,
                lang_bias: float | None = None,
                ) -> dict[str, float]:
    ""
    s = 0.5 + float(diar_arg.get("staff", 0.0))
    c = 0.5 + float(diar_arg.get("client", 0.0))

    for role, sim in (sims or {}).items():
        if sim >= VOICE_STRONG_THR:
            add = VOICE_STRONG * clamp01((sim - VOICE_STRONG_THR) / 0.3 + 0.6)
            if role == "staff":
                s += add
            else:
                c += add
        elif sim >= VOICE_STRONG_THR - 0.10:
            if role == "staff":
                s += VOICE_WEAK
            else:
                c += VOICE_WEAK

    if mic_role == "staff":
        s += MIC_PREF_DUAL
    elif mic_role == "client":
        c += MIC_PREF_DUAL

    for role, add in (mic_bias or {}).items():
        if role == "staff":
            s += add
        elif role == "client":
            c += add

    bias = LANG_BIAS if lang_bias is None else float(lang_bias)
    if lang and lang_prob >= 0.55 and lang not in confused:
        if staff_lang and lang == staff_lang:
            s += bias * lang_prob
        if cust_lang and lang == cust_lang:
            c += bias * lang_prob
    return {"staff": clamp01(s), "client": clamp01(c)}

VOICE_STRONG_THR = 0.35

def decide(scores: dict[str, float], q: float = 1.0,
           margin: float | None = None,
           minimum: float | None = None) -> str | None:
    ""
    s, c = scores.get("staff", 0.0), scores.get("client", 0.0)
    mar = ROUTER_MARGIN if margin is None else float(margin)
    mn = ROUTER_MIN if minimum is None else float(minimum)
    if max(s, c) < mn:
        return None
    if abs(s - c) < mar + (Q_MARGIN_EXTRA if q < Q_LOW else 0.0):
        return None
    return "staff" if s > c else "client"

# ---------------------------------------------------------------------------
class EnrollMeter:
    ""

    def __init__(self, need_s: float):
        self.need_s = float(need_s)
        self.acc = {"staff": 0.0, "client": 0.0}
        self.done = {"staff": False, "client": False}

    def reset(self) -> None:
        for r in ("staff", "client"):
            self.acc[r] = 0.0
            self.done[r] = False

    def reset_role(self, role: str) -> None:
        ""
        self.acc[role] = 0.0
        self.done[role] = False

    def add(self, role: str, secs: float, allowed: bool) -> int:
        if allowed and not self.done[role] and secs > 0:
            self.acc[role] = min(self.need_s, self.acc[role] + secs)
        return self.pct(role)

    def done_now(self, role: str, has_emb: bool) -> None:
        if has_emb:
            self.done[role] = True

    def pct(self, role: str) -> int:
        if self.done[role]:
            return 100
        return int(min(99.0, self.acc[role] / max(self.need_s, 1e-6) * 100.0))

# ---------------------------------------------------------------------------
class VoiceGate:
    ""

    def __init__(self, thr: float, free: int = 2, start_add: float = 0.07,
                 ramp: float = 0.02, cap_add: float = 0.17,
                 soften_after: int = 3, soften_step: float = 0.05,
                 floor_add: float = -0.01, hard_slack: float = 0.05,
                 conf_soft: float = 0.34):

        self.conf_soft = float(conf_soft)
        self.conf: dict[str, float | None] = {}
        self.start_add = float(start_add)
        self.free = max(0, int(free))
        self.ramp = float(ramp)
        self.soften_after = max(1, int(soften_after))
        self.soften_step = float(soften_step)
        self.hard_slack = float(hard_slack)
        self.retune(thr, cap_add=cap_add, floor_add=floor_add)
        self.reset()

    def retune(self, thr: float, cap_add: float = 0.17,
               floor_add: float = -0.01) -> None:
        ""
        self.thr = float(thr)
        self.cap = self.thr + float(cap_add)
        self.floor = self.thr + float(floor_add)

    def reset(self) -> None:

        self.st = {r: {"bubbles": 0, "drops": 0, "relax": 0.0}
                   for r in ("staff", "client")}
        self.conf = {r: None for r in ("staff", "client")}

    def reset_role(self, role: str) -> None:
        ""
        self.st[role] = {"bubbles": 0, "drops": 0, "relax": 0.0}
        self.conf[role] = None

    def set_conf(self, role: str, conf: float | None) -> None:
        ""
        self.conf[role] = None if conf is None else max(0.0, min(1.0, float(conf)))

    def threshold(self, role: str, hard: float | None = None) -> float | None:
        ""
        s = self.st.get(role)
        if s is None:
            return None
        conf = self.conf.get(role)
        if conf is not None:

            if conf < self.conf_soft:

                base = self.floor
            else:

                t = (conf - self.conf_soft) / max(1e-6,
                                   1.0 - self.conf_soft)
                t = max(0.0, min(1.0, t))
                base = self.floor + (self.cap - self.floor) * t * t * (3 - 2 * t)
            if hard is not None:
                base = max(float(hard), base)
            return max(self.floor, base - float(s["relax"]))
        if hard is not None:
            hard = float(hard)
            if s["bubbles"] >= self.free:
                hard = max(hard, min(self.cap, self.thr + self.start_add
                                     + self.ramp * (s["bubbles"] - self.free)))

            return max(self.floor, hard - float(s["relax"]))
        if s["bubbles"] < self.free:
            return None
        base = self.thr + self.start_add \
            + self.ramp * (s["bubbles"] - self.free)
        return max(self.floor, min(self.cap, base) - s["relax"])

    def allows(self, role: str, sim: float | None,
               hard: float | None = None) -> tuple[bool, float | None]:
        ""
        thr = self.threshold(role, hard=hard)
        if thr is None:
            return True, None
        return (sim is not None and sim >= thr), thr

    def confirm(self, role: str) -> None:
        ""
        s = self.st.get(role)
        if s is None:
            return
        s["bubbles"] += 1
        s["drops"] = 0
        s["relax"] *= 0.5

    def reject(self, role: str) -> None:
        ""
        s = self.st.get(role)
        if s is None:
            return
        s["drops"] += 1
        if s["drops"] % self.soften_after == 0:
            s["relax"] += self.soften_step

_REPEAT_RX = re.compile(r"(.{2,12})\1{3,}")

def repeat_loop(text: str) -> bool:
    ""
    s = re.sub(r"\W+", "", text or "", flags=re.UNICODE).lower()
    if len(s) < 8:
        return False
    m = _REPEAT_RX.search(s)
    return bool(m) and len(m.group(0)) >= max(8, 0.5 * len(s))
