# -*- coding: utf-8 -*-
""
from __future__ import annotations

import asyncio
import datetime
import difflib
import gc
import hashlib
import itertools
import json
import math
import os
import unicodedata
from concurrent.futures import ThreadPoolExecutor
import queue
from requests.exceptions import Timeout as RequestTimeout
import re
import subprocess
import sys
import threading
import atexit
import time
import webbrowser
from collections import Counter, deque, namedtuple
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse, Response

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hw import early_pin as _early_pin        # noqa: E402
EARLY_PIN = _early_pin()                           # noqa: E402

from app import v2core                     # noqa: E402
from app import model_trust
from app.model_download import ModelDownloads  # noqa: E402

from app.anglicisms import Dictionary, InvalidTerm, MAX_BYTES as DICT_MAX_BYTES, same_reading
from app.audio_core import core as _audio_rs
from app.local_ui import LocalUI
from app.asr_nemotron import NemotronASR, CpuProbeRead, capture_asr_tokens  # noqa: E402
from app import asr_tiny, tiny_languages  # noqa: E402
from app.cpu_hybrid import CpuPressure, CpuStream, calibrated_pause, same_quantities, spoken_end, spoken_span  # noqa: E402

from app.langlock import (retired_language, MIN_P_CONFIRM, MIN_TURN_S, inline_identifier,
                          SUPPORTED)            # noqa: E402
from app.continuation import combine as combine_continuation
from app.audio import (BLOCK, CaptureGate, device_label, feed_format,
                       LevelProbe,
                       mic_access, mic_access_note,
                       list_input_devices, pick_device, refresh_input_devices, release,
                       same_physical, timed_input, endpoint_matches,
                       replay_mode, resolve_index, subscribe)   # noqa: E402
from app.diar import DiarEngine            # noqa: E402
from app.dsp import ChannelStats, loud_verdict, seg_stats, tilt_db   # noqa: E402
from app.denoise import SpectralGate        # noqa: E402
from app.currency import (CURRENCIES, asr_words, cur_for_lang,  # noqa: E402
                           mt_hint, post_fix)
from app.mt import (MT, DeadlineExceeded, ConfabFailed,   # noqa: E402
                    WrongLangFailed, GenerationBudgetExceeded, BackgroundYield)
from app.speaker import SpeakerEngine       # noqa: E402
from app.vpworker import VpProxy            # noqa: E402
from app.stereo import StereoTracker         # noqa: E402
from app.acengine import PairEngine          # noqa: E402
from app.vad import SileroVAD               # noqa: E402

CFG = yaml.safe_load((ROOT / "app" / "config.yaml").read_text(encoding="utf-8"))

CUR_CFG = CFG.get("currency", {}) or {}
CUR_DEFAULT = str(CUR_CFG.get("default", "JPY")).upper()
CUR_MT_POLICY = str(CUR_CFG.get("mt_hint", "auto")).lower()

CUR_POST = bool(CUR_CFG.get("post_fix", True))

CUR_ASR_BOOST = bool(CUR_CFG.get("asr_boost", True))

SR = 16000

PIPE = CFG.get("pipeline", {})
SILENCE_END = float(os.environ.get("LOCALSTAFF_SILENCE_END", 0)
                    or PIPE.get("silence_end_s", 0.65))
MIN_SPEECH = float(PIPE.get("min_speech_s", 0.35))

THOUGHT_HOLD_S = float(os.environ.get("LOCALSTAFF_THOUGHT_HOLD", 0)
                       or PIPE.get("thought_hold_s", 4.0))
THOUGHT_HOLD = THOUGHT_HOLD_S > 0.0

# QWEN_TASK_03 P1.1: «0.7 s pause plus 4.0 s is still possible for any text
# without terminal punctuation»; «do not tune to the test timestamps»)
HOLD_LOOKAHEAD_S = float(PIPE.get("hold_lookahead_s", 2.0))

HOLD_BUDGET_S = float(PIPE.get("hold_budget_s", 6.0))
RESUME_GAP = float(PIPE.get("resume_gap_s", 2.5))
# Extra time allowed for uncertain live text, independent of the later merge.
RESUME_HOLD = .8

HOLD_DANGLING = frozenset((
    "и", "а", "но", "да", "или", "не", "же", "бы", "ли",
    "что", "чтоб", "чтобы", "если", "когда", "пока", "будто", "коли",
    "также", "тоже", "ещё", "еще", "потому", "поэтому",
    "после", "до", "без", "при", "для", "над", "под", "перед", "через",
    "среди", "вдоль", "вокруг", "между", "ради", "из", "от", "у", "к",
    "ко", "со", "обо", "в", "на", "за", "о", "об", "про", "с", "по",
    "and", "but", "or", "so", "because", "if", "when", "while", "after",
    "before", "the", "a", "an", "to", "of", "in", "on", "at", "for",
    "with", "about", "from", "by",
))

_HOLD_JA_TAIL = re.compile(r"[をにでへとのがもば]$")

_HOLD_JA_STEM = re.compile(r"ござい$")

# partial, pause eligible, hold reason/duration, ASR done, final, first

STAGE_VIEW = {}
STAGE_DONE = deque(maxlen=16)

def _stage_done(eid, stages):
    ""
    d = dict(stages)
    d["id"] = eid
    STAGE_DONE.append(d)

def _stage_note(eid, name, t):
    ""
    ch = MT_CH.get(eid)
    if ch is None:
        return
    ch._stage_mark(name, t)
    if name == "trans":
        ce = ch._stage_t.get("cap_end")
        if ce is not None:
            ch._stage_t["rt"] = t - ce
MAX_TURN = float(PIPE.get("max_turn_s", 25))
LONG_SEARCH = float(PIPE.get("long_search_s", 12))
LONG_PAUSE = float(PIPE.get("long_pause_s", 18))
PARTIAL_EVERY = float(PIPE.get("partial_every_s", 0.9))

CPU_PARTIAL_EVERY = float(PIPE.get("cpu_partial_every_s", 1.8))
CPU_PARTIAL_MAX = 4.0

CPU_PART_BASE = CPU_PARTIAL_EVERY
CPU_FIRST_PARTIAL_S = 1.2

CM = CFG.get("cpu_mode", {}) or {}
CM_ON = bool(CM.get("enable", True))
CM_LIVE = bool(CM.get("live_text", False))
CM_PROBE = bool(CM.get("sentence_probe", True))

CM_CHUNK_S = float(os.environ.get("LOCALSTAFF_CM_CHUNK_S", 0)
                   or CM.get("chunk_after_s", PIPE.get("live_chunk_s",
                              18.0)))
CM_FIX_ASR = bool(CM.get("fix_asr", False))

CM_ROUND_TRIP = os.environ.get("LOCALSTAFF_ROUND_TRIP", "") not in ("", "0") \
    or bool(CM.get("round_trip", False))
CM_CLIENT_VOICE = bool(CM.get("client_voice", False))
CM_CTX_ENTRIES = int(CM.get("ctx_entries", 2))

CM_MT_THREADS = int(os.environ.get("LOCALSTAFF_CPU_MT_THREADS", 0) or
                     CM.get("mt_threads", 0) or 0)
CM_DIAR_THREADS = int(os.environ.get("LOCALSTAFF_CPU_DIAR_THREADS", 0) or
                      CM.get("diar_threads", 0) or 0)

CM_DIAR_MODE = str(os.environ.get("LOCALSTAFF_DIAR_MODE", "")
                 or CM.get("diar_mode", "") or "").strip().lower()

EXEC_MODES = ("standard", "cpu")
EXEC_MODE = "standard"

def cpu_product_mode() -> bool:
    ""
    return EXEC_MODE == "cpu"

def _valid_exec_mode(v) -> str | None:
    v = str(v or "").strip().lower()
    return v if v in EXEC_MODES else None

def _mode_default(probe=None) -> str:
    ""

    sel = (os.environ.get("LOCALSTAFF_EXEC_MODE") or "").strip().lower()
    if sel in ("cpu", "standard"):
        return sel
    try:
        from . import hw as hwmod
        h = (probe or hwmod.probe)()
    except Exception:
        return "standard"

    if isinstance(h, dict) and "gpu" in h and not str(h.get("gpu") or "").strip():
        return "cpu"
    return "standard"

CM_OVERLOAD = bool(CM.get("overload", True))
CM_OVERLOAD_COOL = float(CM.get("overload_cool_s", 25.0))
_sat_t = 0.0
_lag_lock = threading.Lock()

def note_lag(tm: float, epoch=None) -> None:
    ""
    global _sat_t
    with _lag_lock:
        if epoch is None or epoch == sess.epoch:
            _sat_t = tm

def overloaded() -> bool:
    ""
    return CM_OVERLOAD and _sat_t > 0 and (time.monotonic() - _sat_t) < CM_OVERLOAD_COOL

def asr_on_card() -> bool:
    ""
    return (asr is not None
            and str(getattr(asr, "device", "")) in ("gpu", "vulkan", "cuda"))

def relief(show: bool = False) -> bool:
    ""
    if cpu_only():
        return True
    if not overloaded():
        return False
    return not (show and asr_on_card())

VP_THREADS = int((CFG.get("vp") or {}).get("threads", 4) or 4)
os.environ.setdefault("LOCALSTAFF_VP_THREADS", str(max(1, min(8, VP_THREADS))))
try:
    VP_THREADS = max(1, min(8, int(os.environ.get("LOCALSTAFF_VP_THREADS") or 4)))
except ValueError:
    VP_THREADS = 4

def _diar_card_busy() -> bool:
    ""
    return bool(asr is not None
                and str(getattr(asr, "device", "")) in ("gpu", "vulkan", "cuda")
                and mt is not None
                and str(getattr(mt, "backend", "")) in ("cuda", "vulkan"))

def _diar_forced() -> bool:
    ""
    return os.environ.get("LOCALSTAFF_DIAR_GPU", "") not in ("", "0")

def _diar_cuda_room() -> float | None:
    """Zero free memory is a measurement. Only missing data permits a probe."""
    try:
        from .asr import free_vram_gb
        value = free_vram_gb(force=True)
        return None if value is None else max(0., float(value))
    except Exception:
        return None

def _diar_plan() -> tuple:
    ""

    if cpu_product_mode():
        return ("off", "")
    if NO_DIAR:
        return ("off", "")
    if not diar_gpu:
        return ("cpu", "")
    try:
        from . import gpu
        prov = (gpu.onnx_providers(True) or ["CPUExecutionProvider"])[0]
    except Exception:
        return ("cpu", "onnxruntime без провайдера карты")
    if prov == "CPUExecutionProvider":
        return ("cpu", "на карте нет CUDA/DirectML провайдера")
    cuda = prov.startswith("CUDA")
    check_reserve = cuda and DIAR_CUDA_FIRST and load_plan.get("pending_diar_gb")
    if (_diar_card_busy() or check_reserve) and not _diar_forced():

        if cuda and DIAR_CUDA_FIRST:
            room = _diar_cuda_room()
            need = max(DIAR_CUDA_MIN_FREE, _conversation_reserve_gb())
            if room is None or room + 1e-6 >= need:
                return ("gpu", "CUDA")
            return ("cpu", f"CUDA-диару не хватает видеопамяти "
                           f"({room:.1f} ГБ свободно)")
        if not cuda and gpu.ort_gpu_present() and not gpu.ort_gpu_attached():

            return ("cpu", "карта отдана распознавателю и переводчику, а "
                            "CUDA-комплект ONNX не прикреплён к запуску")
        return ("cpu", "карта отдана распознавателю и переводчику")
    return ("gpu", "CUDA" if cuda else "DirectML")

def diar_dev_text() -> str:
    ""
    dev, why = _diar_plan()
    if dev == "off":
        return "выключена"
    if dev == "gpu":
        return f"карта {why}"
    return f"ядра — {why}" if why else "ядра"

def _diar_mode(on_cpu: bool) -> str:
    ""
    if CM_ON and CM_DIAR_MODE and on_cpu and cpu_only():
        return CM_DIAR_MODE
    return DIAR_MODE

def path_note(channels: int = 1) -> str:
    ""
    from .hw import _process_slots
    cores = _process_slots() or os.cpu_count() or 0
    ch = max(1, int(channels or 1))
    mthr = int(getattr(mt, "_thr", 0) or 0) if mt else 0
    athr = int(getattr(asr, "threads", 0) or 0)
    dthr = 0 if cpu_product_mode() else DIAR_THREADS
    vthr = VP_THREADS if speaker is not None else 0
    budget = dthr * ch + vthr + mthr + athr
    return (f"путь моделей: логических ядер {cores}, диаризация {dthr} пот. × {ch} "
            f"канал(ов) ({diar_dev_text()}), замок "
            f"{(speaker.device if speaker else 'нет')} ({vthr} пот.), "
            f"переводчик {(mt.backend if mt else 'нет')} ({mthr} пот.), "
            f"распознаватель {(asr.device if asr else 'нет')} ({athr} пот.); потоков "
            f"{budget} на {cores} логических ядер"
            + (" — ядра делятся на троих" if budget > cores else ""))

def cpu_only() -> bool:
    ""
    if not CM_ON:
        return False
    if asr is None or getattr(asr, "device", "") in ("cuda", "vulkan"):
        return False
    return (mt is not None and getattr(mt, "state", "") == "ok"
            and getattr(mt, "backend", "") == "cpu")

def voice_client_on() -> bool:
    ""
    return client_voice_mem and not (cpu_only() and not CM_CLIENT_VOICE)

LIVE_CHUNK_S = float(PIPE.get("live_chunk_s", 18.0))

GPU_PARTIAL_EVERY = float(PIPE.get("gpu_partial_every_s", 1.6))
GPU_PARTIAL_MAX = float(PIPE.get("gpu_partial_max_s", 4.0))
DRAFT = bool(PIPE.get("draft_translation", True))

DRAFT_EVERY = float(PIPE.get("draft_every_s", 2.5))
DRAFT_MAX_S = float(PIPE.get("draft_max_s", 12.0))

DRAFT_ON_CPU = bool(PIPE.get("draft_on_cpu", False))

DRAFT_STALE_S = float(PIPE.get("draft_stale_s", 1.5))
DRAFT_CPU_TOKENS = int(PIPE.get("draft_cpu_max_tokens", 48))

# (audit QWEN_TASK_03 P0.5: «a socket timeout is not a total deadline»).
# Limits include queue time and all retries. A job's measured budget is
# frozen when enqueued, so a slowdown cannot extend it indefinitely.
MT_DL_FINAL = float(PIPE.get("job_dl_final", 40))
MT_DL_DRAFT = float(PIPE.get("job_dl_draft", 6))
MT_DL_FIX = float(PIPE.get("job_dl_fix", 30))
MT_DL_RT = float(PIPE.get("job_dl_rt", 60))
MT_STATS = {"dl_retry": 0, "dl_shed": 0, "dl_failed": 0,
            "cosmetic_shed": 0,
            "confab_retry": 0, "confab_shed": 0, "confab_failed": 0}

# wait, generation and end-to-end percentiles and terminal counts in memory

MT_METRICS = {"queue_ms": deque(maxlen=256),
              "gen_ms": deque(maxlen=256),
              "e2e_ms": deque(maxlen=256),

              "head_ms": deque(maxlen=256),
              "terminal": {"accepted": 0, "failed": 0, "cancelled": 0},
              "failed_by_code": {}}

def _mt_percentile(name, p):
    ""
    rows = sorted(MT_METRICS.get(name) or ())
    if not rows:
        return 0.0
    k = min(len(rows) - 1, max(0, int(round(p / 100.0 * (len(rows) - 1)))))
    return float(rows[k])

FIX_ASR = (bool(PIPE.get("fix_asr", True))
           and os.environ.get("LOCALSTAFF_FIX_ASR", "1") != "0")
FIX_ASR_MODE = (os.environ.get("LOCALSTAFF_FIX_MODE", "")
                or str(PIPE.get("fix_asr_mode", "after"))).lower()
FIX_ASR_MIN = int(PIPE.get("fix_asr_min_chars", 12))

RT = (bool(PIPE.get("round_trip", True))
      and os.environ.get("LOCALSTAFF_ROUND_TRIP", "1") != "0")
RT_MIN = int(PIPE.get("round_trip_min_chars", 8))
RT_TIMEOUT = int(PIPE.get("round_trip_timeout", 20))
RT_CAP = int(PIPE.get("round_trip_max_tokens", 256))
LOCK_CONF = float(PIPE.get("lang_lock_confidence", 0.5))
VAD_ON = 0.5

LEADIN_S = float(os.environ.get("LOCALSTAFF_LEADIN_S", 0)
                 or PIPE.get("leadin_s", 0.45))
LEADIN_BLOCKS = max(0, int(round(LEADIN_S * SR / 512)))

SENT_SPLIT = bool(PIPE.get("sentence_split", True))
SENT_SPLIT_MIN_S = float(PIPE.get("sentence_split_min_s", 6.0))
SENT_SPLIT_HARD_S = float(PIPE.get("sentence_split_hard_s", 12.0))
SENT_SPLIT_COOL_S = float(PIPE.get("sentence_split_cool_s", 1.5))
SENT_PUNCT = str(PIPE.get("sentence_punct", "。．！？!?.!?；;"))

SENT_SPLIT_DECAY = float(PIPE.get("sentence_split_decay", 0.45))
SENT_SPLIT_MIN_WAIT = float(PIPE.get("sentence_split_min_wait_s", 0.8))

SENT_SPLIT_PAUSE_S = float(PIPE.get("sentence_split_pause_s", 0.35))

SENT_SPLIT_PROBE_MIN_S = float(PIPE.get("sentence_split_probe_s", 0.8))

BUBBLE_MIN_SENTS = max(1, int(PIPE.get("bubble_min_sentences", 2)))
BUBBLE_LONG_S = float(PIPE.get("bubble_long_s", 6.0))

SEG_COMMIT = bool(PIPE.get("segment_commit", True))
SEG_MIN_LETTERS = int(PIPE.get("segment_min_letters", 16))

SEG_REST_MIN = int(PIPE.get("segment_rest_min_letters", 8))
SEG_LONG_S = float(PIPE.get("segment_long_s", 10.0))

TAIL_MERGE_CHARS = int(PIPE.get("tail_merge_chars", 40))
TAIL_MERGE_S = float(PIPE.get("tail_merge_s", 6.0))
TAIL_MERGE_GAP_S = float(PIPE.get("tail_merge_gap_s", 6.0))

ASR_CHUNK_S = float(PIPE.get("asr_chunk_s", 8.0))
ASR_CHUNK_OVERLAP_S = float(PIPE.get("asr_chunk_overlap_s", 0.3))

STUCK_ATTEMPTS = 4

REREAD_CALLS = 8
PROBE_PARTS = 3

THIRD_TRUST_S = float(PIPE.get("third_trust_s", 2.5))

DET_HEAD_S = float(PIPE.get("det_head_s", 1.8))

VIS_EMB_MIN = float(PIPE.get("vis_voice_min_s", 1.2))
VIS_REJECT_S = float(PIPE.get("vis_reject_s", 2.5))
VIS_REJECT_MARGIN = float(PIPE.get("vis_reject_margin", 0.10))

DROP_TAIL_MIN_S = float(PIPE.get("drop_tail_min_s", 1.0))

DROP_TAIL_MAX_S = float(PIPE.get("drop_tail_max_s", 8.0))

DROP_TAIL_HOLD_S = float(PIPE.get("drop_tail_hold_s", 3.0))

DROP_TAIL_CONT_S = float(PIPE.get("drop_tail_cont_s", 0.85))

DropTail = namedtuple(
    "DropTail", "blocks t_end src times t0 t1 covered gen epoch turn utt_id"
    " closed voiced_s cause")
VIS_RISE_STEP = float(PIPE.get("vis_rise_step", 0.05))

VIS_GATE_EVERY = 0.5

VC_REFRESH_S = 0.5
VC_DUTY = 3.0
VC_SLOTS = 8

VC_SMOOTH_TTL = 30.0
VIS_CPU_LANG_S = 2.5

SPK = CFG.get("speaker_lock", {})

STC = CFG.get("stereo", {})
STC_ON = bool(STC.get("enable", True))

PAIR_CFG = CFG.get("mics", {})
AC_ON = bool(PAIR_CFG.get("pair_enable", True))

AC_COORD = bool(PAIR_CFG.get("pair_coord_enable", True))

AC_SRC_HOLD = float(PAIR_CFG.get("pair_src_hold_s", 1.5))

AC_WIN_S = float(PAIR_CFG.get("pair_win_s", 0.5))

AC_SRC_SPAN = max(AC_SRC_HOLD,
                  (int(PAIR_CFG.get("pair_min_win", 3)) + 2)
                  * AC_WIN_S)

AC_SRC_PEND_S = max(3.0 * AC_SRC_HOLD, 5.0)

AC_SRC_GAIN_DB = float(PAIR_CFG.get("pair_src_gain_db", 3.0))

AC_SRC_MIN_FR = int(PAIR_CFG.get("pair_src_min_fr", 4))

AC_SRC_HEAD_S = float(PAIR_CFG.get("pair_src_head_s", 3.0))

SRC_HEAD_END_TOL_S = float(PAIR_CFG.get("src_head_end_tol_s", 0.5))

def _head_seam_ok(sh, t_turn: float) -> bool:
    ""
    try:
        if len(sh) < 6 or str(sh[5]) != "switch":
            return False
        e = float(sh[4])
        t = float(t_turn)
        return (e <= t + 0.25) and (e >= t - AC_SRC_HEAD_S)
    except Exception:                       # noqa: BLE001
        return False

AC_SRC_STALE_S = float(PAIR_CFG.get("pair_src_stale_s",
                                    max(2.0 * AC_SRC_SPAN, 5.0)))

AC_INP_QUIET_DB = float(PAIR_CFG.get("pair_cardi_quiet_db", 3.0))

AC_PROFILE_RAW = PAIR_CFG.get("pair_profile", None)
AC_PROFILE = str(AC_PROFILE_RAW or "dual_omni")
AC_PROFILE_FOLLOW = AC_PROFILE_RAW is None

AC_DUAL_PROFS = ("dual_omni", "dual_cardioid")

AC_LEAD_CAP_S = float(PAIR_CFG.get("pair_lead_cap_s", 0.25))

AC_DIFFUSE_DB = float(PAIR_CFG.get("pair_diffuse_db", 3.0))
AC_DIFFUSE_CORR = float(PAIR_CFG.get("pair_diffuse_corr", 0.65))
AC_DIFFUSE_VOICED = int(PAIR_CFG.get("pair_diffuse_voiced", 3))

AC_DIFFUSE_DEBUG = bool(os.environ.get("LOCALSTAFF_DEBUG_DIFFUSE"))

_soft_raw = PAIR_CFG.get("pair_teach_soft_codes", None)
if _soft_raw is None:
    _soft_raw = ("penetration-unresolved", "not-measured", "sync:",
                 "windows:", "weak-isolation")
if not isinstance(_soft_raw, (list, tuple)):
    _soft_raw = str(_soft_raw).split(",")
AC_TEACH_SOFT = tuple(str(x).strip() for x in _soft_raw
                      if str(x).strip())
_thr = SPK.get("threshold", "auto")

SPEAKER_THR_AUTO = str(_thr).strip().lower() == "auto"
SPEAKER_THR = 0.35 if SPEAKER_THR_AUTO else float(_thr)

SPEAKER_NOT = SPEAKER_THR * 0.4
SPEAKER_ENROLL_S = float(SPK.get("min_enroll_s", 4.0))

client_voice_mem = bool(SPK.get("client_voice", False))

VOICE_CONF_RATE = float(SPK.get("conf_rate", 0.22))
VOICE_CONF_SOFT = float(SPK.get("conf_soft", 0.55))

VOICE_CONF_FIRST = float(SPK.get("conf_first", 0.60))
VOICE_CONF_RATE_C = float(SPK.get("conf_rate_client", 0.45))

SPEAKER_MIN_UTT = float(SPK.get("min_utt_s", 1.0))

SPEAKER_WIN_S = float(SPK.get("window_s", 8.0))

SPEAKER_BLEND_W = float(SPK.get("blend_w", 0.15))

GATE_RAMP = float(SPK.get("gate_ramp", 0.04))
GATE_CAP_ADD = float(SPK.get("gate_cap_add", 0.29))

GATE_START_ADD = float(SPK.get("gate_start_add", 0.07))

SPEAKER_BLEND_MIN = float(SPK.get("blend_min", 0.65))

SPEAKER_ENROLL_X = float(SPK.get("enroll_cross", SPEAKER_THR + 0.10))

SPEAKER_ENROLL_SAME = float(SPK.get("enroll_same", 0.80))

TRUST_EVERY = float(SPK.get("trust_every", 1.0))
TRUST_KILL = float(SPK.get("trust_kill", 0.92))

BAL_RECENT_S = min(SPEAKER_WIN_S, 5.0)  # ignore earlier turns when scoring endpoint contrast
BAL_WITNESS_W = float(SPK.get("balance_witness_w", 0.15))
BAL_GATE_SOFTEN = float(SPK.get("balance_gate_soften", 0.05))
BAL_TRUST_CAP = 0.65

GATE_NEAR = float(SPK.get("gate_near", 0.03))
GATE_NEAR_SEP = float(SPK.get("gate_near_sep", 0.15))

TRUST_STALL_S = float(SPK.get("trust_stall_s", 2.0))
TRUST_STALL_FROM = float(SPK.get("trust_stall_from", 0.35))
TRUST_ESCALATE = float(SPK.get("trust_escalate", 0.30))
TRUST_SPIKE = float(SPK.get("trust_spike", 0.15))

SPLIT_RESUME_S = float(SPK.get("split_resume_s", 0.35))
SPLIT_JUDGE_S = float(SPK.get("split_judge_s", 0.9))

SPLIT_HOLD_S = float(SPK.get("split_hold_s", 5.0))

DIAR_SPLIT = bool(SPK.get("diar_split", True))
DIAR_SPLIT_CONF = float(SPK.get("diar_split_conf", 0.55))
DIAR_SPLIT_BEFORE_S = float(SPK.get("diar_split_before_s", 0.30))
DIAR_SPLIT_HOLD_S = float(SPK.get("diar_split_hold_s", 0.50))

SRC_SPLIT = bool(SPK.get("src_split", True))
SRC_SPLIT_WIN_S = float(SPK.get("src_split_win_s", 0.9))
SRC_SPLIT_STRIDE_S = float(SPK.get("src_split_stride_s", 0.3))
SRC_SPLIT_BEFORE_S = float(SPK.get("src_split_before_s", 1.2))
SRC_SPLIT_HOLD_S = float(SPK.get("src_split_hold_s", 0.7))
SRC_SPLIT_COOL_S = float(SPK.get("src_split_cool_s", 3.0))

SRC_SPLIT_DOM_DB = float(SPK.get("src_split_dom_db", 8.0))

SRC_SPLIT_LAG_S = float(SPK.get("src_split_lag_s", 2.5))
SRC_SPLIT_WAIT_S = float(SPK.get("src_split_wait_s", 8.0))

SRC_TRACE = bool(os.environ.get("PDC_SRC_TRACE"))
DIAR_SPLIT_COOL_S = float(SPK.get("diar_split_cool_s", 5.0))

DSP_REJ_TTL_S = float(SPK.get("diar_split_reject_s", 2.0))

CONFIRM_MIN_S = float(SPK.get("confirm_min_s", 1.2))

VOICE_SLICE_S = float(SPK.get("voice_slice_s", 2.0))

VOICE_CLUSTER_SIM = float(SPK.get("voice_cluster_sim", 0.30))

VOICE_ENROLL_SELF = float(SPK.get("enroll_self_min", 0.55))

VOICE_BAN_ON = bool(SPK.get("voice_ban", True))
VOICE_BAN_X = float(SPK.get("voice_ban_x", 0.55))

VOICE_BAN_KEEP = int(SPK.get("voice_ban_keep", 4))

VOICE_BAN_TTL = float(SPK.get("voice_ban_ttl_s", 90.0))
VOICE_BAN_STRICT_X = float(SPK.get("voice_ban_strict_x", 0.80))

VOICE_JUDGE_S = float(SPK.get("voice_judge_s", 4.0))

OWNER_SLICE_S = float(SPK.get("owner_slice_s", 2.0))
OWNER_EVERY = float(SPK.get("owner_every_s", 1.0))
OWNER_EVERY_CPU = float(SPK.get("owner_every_cpu_s", 1.2))
ORPHAN_MIN_S = float(SPK.get("orphan_min_s", 3.2))

ORPHAN_QUIET_TAIL_S = float(SPK.get("orphan_quiet_tail_s", 6.0))

OWNER_BACK_S = float(SPK.get("owner_back_s", 1.0))

OWNER_WIN_LEVEL = float(SPK.get("owner_win_level", 0.30))

OWNER_VAD_MIN_S = float(SPK.get("owner_vad_min_s", 0.5))

def _cluster_mean(vecs, weights=None, min_sim=None):
    ""
    if not vecs:
        return None
    u = [np.asarray(v, dtype=np.float64) for v in vecs]
    n = len(u)
    if n == 1:
        nn = float(np.linalg.norm(u[0]))
        return u[0] / nn if nn > 1e-9 else None
    thr = VOICE_CLUSTER_SIM if min_sim is None else float(min_sim)
    w = [float(np.linalg.norm(v)) for v in u] if weights is None \
        else [float(x) for x in weights]
    un = [v / (float(np.linalg.norm(v)) or 1.0) for v in u]

    groups = []
    for i in range(n):
        gi, gs = -1, thr
        for k, (c, idx) in enumerate(groups):
            s = float(un[i] @ c)
            if s >= gs:
                gi, gs = k, s
        if gi < 0:
            groups.append([un[i].copy(), [i]])
            continue
        idx = groups[gi][1]
        idx.append(i)
        mm = np.sum([un[j] for j in idx], axis=0)
        nm = float(np.linalg.norm(mm))
        if nm > 1e-9:
            groups[gi][0] = mm / nm
    best = max(groups, key=lambda g: (len(g[1]), sum(w[i] for i in g[1])))[1]
    m = np.sum([un[i] * w[i] for i in best], axis=0)
    nn = float(np.linalg.norm(m))
    return m / nn if nn > 1e-9 else None

voice_gate = v2core.VoiceGate(
    SPEAKER_THR,
    free=int(float(SPK.get("gate_free_bubbles", 2))),
    ramp=GATE_RAMP,
    cap_add=GATE_CAP_ADD,
    soften_after=int(float(SPK.get("gate_soften_after", 3))),
    hard_slack=float(SPK.get("gate_hard_slack", 0.05)),
    start_add=GATE_START_ADD,
    conf_soft=VOICE_CONF_SOFT,
)

ROUTER = CFG.get("router", {})
ROUTER_MARGIN = float(ROUTER.get("margin", v2core.ROUTER_MARGIN))
ROUTER_MIN = float(ROUTER.get("min", v2core.ROUTER_MIN))
ROUTER_LANG_BIAS = float(ROUTER.get("lang_bias", v2core.LANG_BIAS))

ROUTER_LANG_FALLBACK = bool(ROUTER.get("lang_fallback", True))

ROUTER_LETTERS_FAST = bool(ROUTER.get("letters_fast", True))

_LANG_CONFUSE = [{"ja", "zh", "ko"}, {"th", "vi", "km", "lo"},
                 {"id", "ms", "fil"}, {"cs", "sk", "pl"},
                 {"de", "nl", "sv", "da", "no"}]

def confused(a, b):
    return bool(a and b) and any(a in g and b in g for g in _LANG_CONFUSE)

def staff_hint(lang, prob, staff_lang):
    ""
    if lang is None or prob < LANG_GATE:
        return True
    return lang == staff_lang or confused(lang, staff_lang)

DLG = CFG.get("dialog", {})
MIN_FIRST_S = float(DLG.get("min_first_s", 1.5))
MIN_FIRST_CONF = float(DLG.get("min_first_conf", 0.45))

_lh_env = os.environ.get("LOCALSTAFF_LANG_HINT", "")
LANG_HINT = (bool(DLG.get("lang_hint", False)) if _lh_env == ""
             else _lh_env == "1")
LANG_GATE = float(DLG.get("lang_gate", 0.85))

THIRD_GRACE_S = float(DLG.get("third_grace_s", 1.0))

FOREIGN_MIN = int(DLG.get("foreign_min", 8))
FOREIGN_EVIDENCE = bool(DLG.get("foreign_evidence", True))

WAIT_QUIET_STAFF = bool(DLG.get("wait_quiet_staff", True))
STAFF_TAIL_S = float(DLG.get("staff_tail_s", 2.5))

RELISTEN_MAX_S = float(DLG.get("relisten_max_s", 7.0))
RETRANS_MAX = int(DLG.get("retranslate_max", 6))

PIN_LOCK_P = float(DLG.get("pin_lock_p", MIN_P_CONFIRM))
PIN_LOCK_S = float(DLG.get("pin_lock_s", MIN_TURN_S))

PIN_TEXT_TRUST = float(DLG.get("pin_text_trust", 0.95))
DET_PIN_MIN = float(DLG.get("det_pin_min", 0.12))
DET_MIN_S = float(DLG.get("det_min_s", 0.5))

STAFF_LOUD = bool(DLG.get("staff_loud", True))
STAFF_LOUD_MARGIN = float(DLG.get("staff_loud_margin_db", 9.0))
STAFF_LOUD_MIN_S = float(DLG.get("staff_loud_min_s", 0.7))

LOUD_REF_N = int(DLG.get("staff_loud_ref_n", 2))
LOUD_DYN_FRAC = float(DLG.get("staff_loud_dyn_frac", 0.6))
LOUD_FLOOR_DB = float(DLG.get("staff_loud_floor_db", 3.0))
LOUD_CAP_DB = float(DLG.get("staff_loud_cap_db", 15.0))
_LOUD_KEEP = 0.7
_LOUD_BG_KEEP = 0.85
_LOUD_RELEARN_DB = 12.0

MIC_PROFILE = str(CFG.get("mics", {}).get("profile", "single"))
MIC_PROFILES = ("single", "dual_cardioid", "dual_omni")
MIC_CLASS_MUL = {"open": 1.0, "close": float(
    CFG.get("mics", {}).get("close_margin_mul", 1.3))}

TILT_RESCUE_DB = {"open": 2.0, "close": 4.0}

_STAFF_LVL = {"db": None,
              "n": 0,
              "bg": None}
_LVL_LOCK = threading.RLock()

def _loud_reset(reason: str):
    with _LVL_LOCK:
        if _STAFF_LVL["n"] or _STAFF_LVL["db"] is not None:
            dlg_log(f"loudness: сброс эталона ({reason})")
        _STAFF_LVL["db"] = None
        _STAFF_LVL["n"] = 0
        _STAFF_LVL["bg"] = None

    reset_empty_stats()

def _loud_gate_state(cls: str = "open"):
    ""
    with _LVL_LOCK:
        ref, bg = _STAFF_LVL["db"], _STAFF_LVL["bg"]
        n = _STAFF_LVL["n"]
    mul = MIC_CLASS_MUL.get(cls, 1.0)
    if ref is None:
        return None, None, ""
    if n < LOUD_REF_N or bg is None:
        fixed = STAFF_LOUD_MARGIN * mul
        return ref - fixed, fixed, "фикс"
    m = max(LOUD_FLOOR_DB, min(LOUD_CAP_DB, LOUD_DYN_FRAC * (ref - bg))) * mul
    return ref - m, m, f"дин ({ref:.0f}−{bg:.0f})"

def _loud_bg_add(db: float):
    ""
    with _LVL_LOCK:
        b = _STAFF_LVL["bg"]
        _STAFF_LVL["bg"] = (db if b is None
                            else _LOUD_BG_KEEP * b + (1 - _LOUD_BG_KEEP) * db)

def _apply_mic_profile(s, p: str) -> bool:
    ""
    if p not in MIC_PROFILES or getattr(s, "mic_profile", None) == p:
        return p in MIC_PROFILES and getattr(s, "mic_profile", None) == p
    s.mic_profile = p
    s.mic_mode = "single" if p == "single" else "dual"
    s.mic_class_eff = "close" if p == "dual_cardioid" else "open"
    _loud_reset("профиль микрофонов изменён")
    for ch in list(s.channels.values()):
        try:
            ch._stereo_set(p)

            ch._bal = 0.0
            ch._bal_n = 0
        except Exception:
            pass
    dlg_log(f"mic profile: {p} (mode={s.mic_mode}, class_eff="
            f"{s.mic_class_eff})")
    hub.broadcast({"type": "state", "mic_profile": p,
                   "mic_mode": s.mic_mode,
                   "mic_class_eff": s.mic_class_eff})
    return True

def _seg_db(audio) -> float | None:
    ""
    try:
        if audio is None:
            return None
        a = np.asarray(audio, dtype=np.float32)
        if a.size < 2 * 512:
            return None
        a = a[:a.size - a.size % 512].reshape(-1, 512)
        rms = np.sqrt((a * a).mean(axis=1))
        voice = rms[rms > 1e-4]
        if voice.size == 0:
            return None
        v = float(np.percentile(voice, 60))
        return float(np.clip(20.0 * np.log10(v + 1e-9), -60.0, 0.0))
    except Exception:
        return None

DIA = CFG.get("diar", {})
DIAR_THREADS = int(DIA.get("threads", 0) or 0)
if CM_ON and CM_DIAR_THREADS > 0:
    DIAR_THREADS = CM_DIAR_THREADS
DIAR_MODE = str(DIA.get("mode", "low_latency"))

DIAR_COOL_S = float(os.environ.get("LOCALSTAFF_DIAR_COOL", 0) or
                    DIA.get("cool_s", 6.0) or 6.0)
DIAR_RTF_BUDGET = float(os.environ.get("LOCALSTAFF_DIAR_RTF", 0) or
                        DIA.get("rtf_budget", 0.75) or 0.75)

DIAR_RELIEF_MODE = str(os.environ.get("LOCALSTAFF_DIAR_RELIEF", "") or
                       DIA.get("relief_mode", "low_latency")
                       or "low_latency")
DIAR_DIR = ROOT / CFG.get("models", {}).get("diar", "models/diar")
SCORES_EVERY = float(DIA.get("scores_every_s", 0.25))
DIAR_LOOKBACK_S = float(DIA.get("lookback_s", 4.0))
DIAR_BIND_MIN = float(DIA.get("bind_min_conf", 0.35))
CROSS_GRACE_S = float(DIA.get("cross_grace_s", 1.2))

CROSS_WIN_S = float(DIA.get("cross_win_s", 1.5))
CROSS_DB = float(DIA.get("cross_db", 6.0))

DECIDE_HOLD_S = float(DIA.get("decide_hold_s", 0.6))

DECIDE_FAST_S = float(DIA.get("decide_fast_s", 0.15))

NO_DIAR = (not bool(DIA.get("enable", True))) or \
    os.environ.get("LOCALSTAFF_NO_DIAR", "") not in ("", "0")

_DIA_DEV = str(DIA.get("device", "auto")).strip().lower()
if _DIA_DEV in ("gpu", "cuda", "dml"):
    DIAR_GPU_DEFAULT = True
elif _DIA_DEV in ("cpu", "off"):
    DIAR_GPU_DEFAULT = False
else:

    try:
        from . import gpu as _gp
        DIAR_GPU_DEFAULT = bool(_gp.cuda_ready())
    except Exception:
        DIAR_GPU_DEFAULT = False

diar_gpu = (DIAR_GPU_DEFAULT or os.environ.get("LOCALSTAFF_DIAR_GPU", "")
            not in ("", "0")) and os.environ.get("LOCALSTAFF_DIAR_CPU", "") \
    in ("", "0")

DIAR_CUDA_FIRST = str(os.environ.get("LOCALSTAFF_DIAR_CUDA_FIRST", "") or
                      DIA.get("cuda_first", True)).strip().lower() \
    not in ("0", "false", "no", "off")
DIAR_CUDA_MIN_FREE = float(os.environ.get("LOCALSTAFF_DIAR_CUDA_FREE", 0) or
                           DIA.get("cuda_min_free_gb", 0.6) or 0.6)

DIAR_OVER_S = float(DIA.get("overlap_s", 1.0))
DIAR_OVER_SHARE = float(DIA.get("overlap_share", 0.30))

DIAR_HYST_IN = float(DIA.get("hyst_in", 0.55))
DIAR_HYST_OUT = float(DIA.get("hyst_out", 0.40))
DIAR_MIN_RUN_S = float(DIA.get("min_run_s", 0.15))

DIAR_SPLIT_OVER = bool(DIA.get("split_on_overlap", True))

def _confuse_set(staff_lang):
    ""
    for g in _LANG_CONFUSE:
        if staff_lang in g:
            return frozenset(g)
    return frozenset()

_dlg_fh = None
_dlg_buf: list = []
_dlg_lock = threading.Lock()
_dlg_thr = None
_dlg_stop = threading.Event()
DLG_BUF_MAX = 2000
DLG_FLUSH_S = 0.5

def _dlg_file_on() -> bool:
    ""
    if os.environ.get("LOCALSTAFF_DLG_FILE", "").strip().lower() in (
            "1", "true", "yes"):
        return True
    try:
        return bool((CFG.get("debug") or {}).get("dlg_file", False))
    except Exception:
        return False

def _diag_tail_snapshot(n: int = 50) -> list[str]:
    ""
    with _dlg_lock:
        return list(_dlg_buf[-n:])

def _dlg_flush() -> None:
    ""
    global _dlg_fh
    if not _dlg_file_on():
        return
    with _dlg_lock:
        if not _dlg_buf:
            return
        lines = _dlg_buf[:]
        _dlg_buf.clear()
    try:
        if _dlg_fh is None:
            d = ROOT / "logs"
            d.mkdir(exist_ok=True)
            _dlg_fh = open(d / "dialog.log", "a", encoding="utf-8")
        _dlg_fh.write("".join(x + "\n" for x in lines))
        _dlg_fh.flush()
    except Exception:

        try:
            if _dlg_fh is not None:
                _dlg_fh.close()
        except Exception:
            pass
        _dlg_fh = None

def _dlg_flush_loop() -> None:
    while not _dlg_stop.wait(DLG_FLUSH_S):
        try:
            _dlg_flush()
        except Exception:
            pass

def dlg_log(msg: str):
    ""
    global _dlg_thr
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} dialog: {msg}"
    print(line)
    with _dlg_lock:
        if len(_dlg_buf) >= DLG_BUF_MAX:
            del _dlg_buf[:len(_dlg_buf) - DLG_BUF_MAX + 1]
        _dlg_buf.append(line)
        if _dlg_thr is None or not _dlg_thr.is_alive():

            _dlg_thr = threading.Thread(target=_dlg_flush_loop, daemon=True,
                                        name="dlg-flush")
            _dlg_thr.start()

atexit.register(_dlg_flush)

MT.note_hook = dlg_log

LANG_NAMES = {
    "ru": "Russian", "ja": "Japanese", "en": "English", "zh": "Chinese",
    "ko": "Korean", "vi": "Vietnamese", "th": "Thai", "id": "Indonesian",
    "ms": "Malay", "fil": "Tagalog", "tl": "Tagalog", "pt": "Portuguese",
    "es": "Spanish", "fr": "French", "it": "Italian", "de": "German",
    "nl": "Dutch", "pl": "Polish", "tr": "Turkish",
    "ar": "Arabic", "fa": "Persian", "hi": "Hindi", "bn": "Bengali",
    "ur": "Urdu", "kk": "Kazakh", "uz": "Uzbek", "mn": "Mongolian",
    "my": "Burmese", "km": "Khmer", "lo": "Lao", "ne": "Nepali",
    "si": "Sinhala", "he": "Hebrew", "el": "Greek", "cs": "Czech",
    "sv": "Swedish", "ro": "Romanian", "hu": "Hungarian", "sw": "Swahili",
    "az": "Azerbaijani", "no": "Norwegian", "da": "Danish", "fi": "Finnish",
    "sr": "Serbian", "bg": "Bulgarian", "hr": "Croatian", "sk": "Slovak",
    "lt": "Lithuanian", "lv": "Latvian", "et": "Estonian", "ta": "Tamil",
    "te": "Telugu", "ml": "Malayalam", "mr": "Marathi", "gu": "Gujarati",
    "am": "Amharic", "so": "Somali", "ha": "Hausa", "yo": "Yoruba",
    "af": "Afrikaans", "ca": "Catalan", "gl": "Galician", "eu": "Basque",
    "is": "Icelandic", "ga": "Irish", "mt": "Maltese", "sq": "Albanian",
    "mk": "Macedonian", "bs": "Bosnian", "sl": "Slovenian"}
LANG_NAMES.update(tiny_languages.INDEX_NAMES)

def tiny_selected():
    """Use the loaded engine first, then the applied CPU selection or its default."""
    return cpu_product_mode() and (
        isinstance(asr, asr_tiny.TinyASR) or
        (asr is None and _model_selection.get("asr_model", asr_tiny.MODEL_ID) == asr_tiny.MODEL_ID))

def _manual_cpu():
    return cpu_product_mode() and not tiny_selected()

def _language_locked():
    # In TinyASR the receptionist can resolve an uncertain first utterance
    # without pressing Stop. A confirmed pair stays fixed for the session.
    return cpu_product_mode() and sess.active and (_manual_cpu() or bool(sess.cust_lang))

def norm_lang(code: str | None) -> str | None:
    ""
    if not code or (retired_language(code) and not (code == "uk" and tiny_selected())):
        return None
    return "fil" if code == "tl" else code

LANG_HINT_FILE = ROOT / "logs" / "last_client_lang.txt"
_lang_hint: str | None = None

def hint_lang() -> str | None:
    ""
    return _lang_hint if LANG_HINT else None

def hint_load():
    ""
    global _lang_hint
    _lang_hint = None
    if not LANG_HINT:
        return None
    try:
        code = norm_lang(LANG_HINT_FILE.read_text(encoding="utf-8").strip())
    except Exception:                         # noqa: BLE001
        return None
    _lang_hint = code if code in LANG_NAMES else None
    if _lang_hint:
        dlg_log(f"lang hint: язык прошлого разговора {_lang_hint} — "
                f"первый пузырь читается в нём (переклинивает проверка)")
    return _lang_hint

def hint_save(lang):
    ""
    global _lang_hint
    if not LANG_HINT or not lang or retired_language(lang):
        return
    _lang_hint = lang
    try:
        LANG_HINT_FILE.parent.mkdir(exist_ok=True)
        LANG_HINT_FILE.write_text(lang, encoding="utf-8", newline="\n")
    except Exception:                         # noqa: BLE001
        pass

def lang_family(*codes):
    ""
    return tuple(c for c in map(norm_lang, codes) if c in supported_langs())

_SCRIPT_RANGES = tiny_languages.SCRIPT_RANGES
_SCRIPT_RX = {k: re.compile("[" + v + "]") for k, v in _SCRIPT_RANGES.items()}
_LAT = {"en", "vi", "id", "ms", "fil", "az", "sw"} | set(
    "pt es fr de it nl sv cs ro hu pl tr".split())
_LAT.update(tiny_languages.ALPHABETS["lat"].split())
_LANG_SCRIPTS = {
    "ja": {"kana", "han"}, "zh": {"han"}, "ko": {"hang"},
    "ru": {"cyr"}, "kk": {"cyr"}, "mn": {"cyr"},
    "uz": {"cyr", "lat"},
    "th": {"thai"}, "lo": {"lao"}, "km": {"khmr"}, "my": {"mymr"},
    "hi": {"deva"}, "ne": {"deva"}, "bn": {"beng"}, "si": {"sinh"},
    "ar": {"arab"}, "ur": {"arab"}, "fa": {"arab"},
    "el": {"grek"}, "he": {"hebr"},
    **{c: {"lat"} for c in _LAT},
    **tiny_languages.SCRIPTS,
}

_MIN_FOREIGN = 5

def text_lang_conflict(text: str, langs,
                       min_foreign: int = _MIN_FOREIGN) -> bool:
    ""
    if not text:
        return False
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc is None:
            return False
        allowed |= sc
    own = foreign = 0
    for name, rx in _SCRIPT_RX.items():
        n = len(rx.findall(text))
        if name in allowed:
            own += n
        else:
            foreign = max(foreign, n)
    return own == 0 and foreign >= min_foreign

def phrase_script_votes(text: str, langs) -> tuple[int, int]:
    ""
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc is None:
            return (0, 0)
        allowed |= sc
    own = foreign = 0
    for name, rx in _SCRIPT_RX.items():
        n = len(rx.findall(text or ""))
        if name in allowed:
            own += n
        else:
            foreign += n
    return own, foreign

def script_pair_votes(text: str, lang_a, lang_b) -> tuple[int, int]:
    ""
    def cnt(lg) -> int:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if not sc:
            return 0
        return sum(len(rx.findall(text or ""))
                   for name, rx in _SCRIPT_RX.items() if name in sc)
    return cnt(lang_a), cnt(lang_b)

def _staff_source_ok(text, detected) -> bool:
    """Validate the actual source before assigning a language by role.

    No confidence threshold for a contradictory tag or a foreign alphabet.
    A Latin name is fine inside a Japanese sentence. It cannot by itself
    identify that sentence as Japanese. Unknown tags need distinctive letters.
    """
    staff = norm_lang(sess.staff_lang)
    tag = norm_lang(detected)
    if not staff or (detected and tag != staff and (
            tag == norm_lang(sess.cust_lang) or not tag or not confused(tag, staff))):
        return False
    scripts = _LANG_SCRIPTS.get(staff)
    if not scripts or not text:
        return False
    normalized = unicodedata.normalize("NFKC", text)
    # Iteration marks in names (佐々木) and the vowel mark do not identify a language.
    letters = "".join(c for c in normalized if c.isalpha() and c not in "ー々ʻʼ")
    if not letters:
        return bool(tag == staff and any(c.isdecimal() for c in normalized))
    counts = {s: len(_SCRIPT_RX[s].findall(letters)) for s in scripts}
    own = sum(counts.values())
    if not own:
        return False
    if tag != staff:
        # A stray third-language guess (e.g. zh instead of ja) is recoverable
        # only with distinct staff letters, e.g. kana. Shared Han is inconclusive.
        other = _LANG_SCRIPTS.get(norm_lang(sess.cust_lang), set()) | _LANG_SCRIPTS.get(tag, set())
        if not any(n and key not in other for key, n in counts.items()):
            return False
    if own == len(letters):
        return True
    return ("lat" not in scripts
            and own + len(_SCRIPT_RX["lat"].findall(letters)) == len(letters))

def chunk_is_other_language(text: str, est, lang) -> bool:
    ""
    if not text or not est or not lang or norm_lang(est) == norm_lang(lang):
        return False
    own, other = script_pair_votes(text, est, lang)
    return other >= _MIN_FOREIGN and other > own

def mt_pair_conflict(src, dst, text, own_lang) -> bool:
    ""
    if not src or not dst or not text:
        return False
    if norm_lang(src) == norm_lang(dst):
        return False
    if own_lang and norm_lang(own_lang) != norm_lang(dst):
        return False
    own, other = script_pair_votes(text, src, dst)
    return other >= _MIN_FOREIGN and other > own

def _manual_opening(text, lang, prob, dur):
    """Short known-language greetings still need speech and script evidence."""
    if not lang or norm_lang(lang) != sess.cust_lang or prob < MIN_FIRST_CONF:
        return False
    if dur >= MIN_FIRST_S:
        return True
    if (sess.lang_mode != "manual" or dur < max(MIN_SPEECH, 0.60)
            or prob < LANG_GATE or text_garbage(text)):
        return False
    own, other = phrase_script_votes(text, (sess.cust_lang,))
    minimum = 3 if sess.cust_lang in ("ja", "zh", "ko") else _MIN_FOREIGN
    return own >= minimum and not other and len(set(c.casefold() for c in text if c.isalpha())) >= 3

def text_lang_proof(text: str, lang) -> float:
    ""
    if not lang:
        return 0.0
    own, foreign = phrase_script_votes(text or "", (norm_lang(lang),))
    return 1.0 if own >= _MIN_FOREIGN and own > foreign else 0.0

def strip_foreign_words(text: str, langs) -> str:
    ""
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc is None:
            return text
        allowed |= sc
    out = []
    for w in (text or "").split():
        own = False
        other = set()
        for name, rx in _SCRIPT_RX.items():
            if rx.search(w):
                if name in allowed:
                    own = True
                else:
                    other.add(name)
        if own or not other or other == {"lat"}:
            out.append(w)
    return " ".join(out)

def strip_bubble_foreign(text: str, own, langs) -> str:
    ""
    code = norm_lang(own)
    if code and _LANG_SCRIPTS.get(code) is not None:
        own_n, foreign_n = phrase_script_votes(text, (code,))
        if own_n >= _MIN_FOREIGN and own_n > foreign_n:
            return strip_foreign_words(text, (code,))
    return strip_foreign_words(text, langs)

_LATIN_FUN = frozenset("""
entao nao minha meu voce voces esta estao esse essa isto porque mas muito com
sem para por que quem onde como quando ja tambem mais seu sua em numa
pero esto estos esas tiene hace hola gracias cuanto cuantos donde cuando
tambien alguien ningun ninguno usted puedo puede necesito arreglar
bonjour merci suis tres avec pour pourquoi comment ou cest jai tu vous moi
peux besoin voila monsieur
und nicht ist bitte danke ich sie wir mit auch sehr warum wie wann kann
brauche guten hallo
ciao grazie sono perche con questo questi ho puoi bisogno prego
merhaba tesekkur icin ve degil ben siz nasil lutfen bana
bardzo prosze dziekuje czy jestem mam
dekuji prosim
""".split())

_LATIN_SHORT = frozenset("""
o a e y de do da em la el lo los las le les un une der die das den dem ein
eine et il elle je tu on que qui ve bir ile
""".split())
_NON_ASCII = re.compile(r"[^a-z]")

def _fold_latin(word: str) -> str:
    ""
    return _NON_ASCII.sub("", (word or "").lower())

def latin_intruders(text: str, langs) -> list[str]:
    ""
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc is None or "lat" in sc:
            return []
        allowed |= sc
    out = []
    for w in (text or "").split():
        own = False
        lat = 0
        for name, rx in _SCRIPT_RX.items():
            n = len(rx.findall(w))
            if not n:
                continue
            if name in allowed:
                own = True
            elif name == "lat":
                lat = n
        if own or not lat:
            continue
        fold = _fold_latin(w)
        if fold in _LATIN_FUN or fold in _LATIN_SHORT \
                or any(c.isalpha() and not c.isascii() for c in w):
            out.append(w)
    return out

def strip_latin_intruders(text: str, langs) -> str:
    ""
    bad = latin_intruders(text, langs)
    if not bad:
        return text
    words = (text or "").split()
    if len(bad) * 2 > len(words):
        return text
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc:
            allowed |= sc
    own = sum(len(rx.findall(text)) for name, rx in _SCRIPT_RX.items()
              if name in allowed)
    lat = len(_SCRIPT_RX["lat"].findall(text))
    if own < _MIN_FOREIGN or own <= lat:
        return text
    kill = set(bad)
    return " ".join(w for w in words if w not in kill)

def latin_intrusion(text: str, langs) -> bool:
    ""
    allowed: set = set()
    for lg in langs:
        sc = _LANG_SCRIPTS.get(norm_lang(lg))
        if sc is None or "lat" in sc:
            return False
        allowed |= sc
    lat = len(_SCRIPT_RX["lat"].findall(text or ""))
    own = sum(len(rx.findall(text or "")) for name, rx in _SCRIPT_RX.items()
              if name in allowed)
    if lat >= _MIN_FOREIGN and lat > own:
        return not any(inline_identifier(text, norm_lang(lg)) for lg in langs)
    return False

def text_speaks(text: str, lang: str, not_lang: str) -> bool:
    ""
    a = _LANG_SCRIPTS.get(norm_lang(lang))
    b = _LANG_SCRIPTS.get(norm_lang(not_lang))
    if not a or not b or (a & b):
        return False
    own = other = 0
    for name, rx in _SCRIPT_RX.items():
        n = len(rx.findall(text))
        if not n:
            continue
        if name in a:
            own += n
        else:
            other += n
    return own >= _MIN_FOREIGN and other == 0

def text_script_only(text: str, lang) -> bool:
    ""
    a = _LANG_SCRIPTS.get(norm_lang(lang))
    if not a:
        return False
    own = other = 0
    for name, rx in _SCRIPT_RX.items():
        n = len(rx.findall(text))
        if not n:
            continue
        if name in a:
            own += n
        else:
            other += n
    return own >= _MIN_FOREIGN and other == 0

_GARBAGE_MARKS = ("解码有误", "解碼有誤", "强制熔断", "強制熔斷")
_GARBAGE_RX = re.compile(r"[?？]{3,}")

def text_garbage(text: str) -> bool:
    ""
    if not text:
        return False
    if any(m in text for m in _GARBAGE_MARKS):
        return True
    if _GARBAGE_RX.search(text):
        return True
    if v2core.repeat_loop(text):
        return True
    body = [c for c in text if not c.isspace()]
    if len(body) < 6:
        return False
    # Vowel signs can outnumber base letters in scripts such as Myanmar.
    # Only count attached marks as part of a word, never isolated marks.
    junk = 0
    base = False
    for c in body:
        if c.isalnum():
            base = True
        elif not (base and unicodedata.category(c) in ("Mn", "Mc")):
            base = False
            junk += 1
    return junk / len(body) >= 0.5

def _norm_cmp(text: str) -> str:
    ""
    return re.sub(r"[\s,.。、！？!?〜~・«»\"'()（）\[\]{}\-–—_:;]+", "",
                  text.lower())

def _lost_sentence(source: str, rewrite: str, anchors=()) -> bool:
    """Detect a deleted sentence, not just a shorter paraphrase or a deduplication."""
    old, new = _norm_cmp(source), _norm_cmp(rewrite)
    if len(new) < 5 or len(old) - len(new) < 8 or len(new) * 5 > len(old) * 4:
        return False
    parts = [_norm_cmp(s) for s in re.split(r"[。！？!?；;]+|(?<!\d)\.(?!\d)", source)]
    parts = [s for s in parts if s]
    if len(parts) < 2:
        return False
    pos = 0
    for part in parts:
        lo, hi = pos, pos + len(part)
        pos = hi
        if len(part) < 8 or part in new:
            continue
        # A back translation has no word alignment. Only a literal remainder
        # is enough evidence for rejecting it.
        if (old[:lo] + old[hi:] == new
                or (old.startswith(new) and len(new) <= lo)
                or (old.endswith(new) and hi <= len(old) - len(new))):
            return True
        # The ASR comparison already established reliable anchors on both
        # sides. Allow a couple of shared characters at a sentence boundary.
        for left, right in zip(anchors, anchors[1:]):
            a, b = left.a + left.size, right.a
            if (a <= lo + 2 and b >= hi - 2 and right.b - left.b - left.size <= 2
                    and b - a >= 8 and part[1:-1] not in new):
                return True
    return False

def _text_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()

def _spans_overlap(a, b, tol: float = 0.25) -> bool:
    ""
    try:
        if a is None or b is None:
            return True
        a0, a1 = float(a[0]), float(a[1])
        b0, b1 = float(b[0]), float(b[1])
        if a1 < a0:
            a0, a1 = a1, a0
        if b1 < b0:
            b0, b1 = b1, b0
        return not (a1 + tol < b0 or b1 + tol < a0)
    except Exception:
        return True

def _ends_sentence(text: str, punct: str) -> bool:
    ""
    t = (text or "").rstrip()
    if len(t) < 6:
        return False
    for k in range(len(t) - 1, max(-1, len(t) - 4), -1):
        ch = t[k]
        if ch not in punct:
            continue
        if ch in ".。．" and k + 1 < len(t) and t[k + 1].isdigit():
            continue
        return True
    return False

def _last_sentence_end(text: str, punct: str) -> int | None:
    ""
    t = text or ""
    if len(t.strip()) < 6:
        return None
    for k in range(len(t) - 1, -1, -1):
        ch = t[k]
        if ch not in punct:
            continue
        if ch == "." and ((k + 1 < len(t) and t[k + 1].isdigit())
                          or (k > 0 and t[k - 1].isdigit())):
            continue
        return k
    return None

def _sentence_ends(text: str, punct: str) -> int:
    ""
    t = text or ""
    n = 0
    run = False
    for k, ch in enumerate(t):
        if ch not in punct:
            run = False
            continue
        if ch == "." and ((k + 1 < len(t) and t[k + 1].isdigit())
                          or (k > 0 and t[k - 1].isdigit())):
            run = False
            continue
        if not run:
            n += 1
        run = True
    return n

_SPACED_SCRIPT = re.compile(r"[A-Za-z\u0400-\u04FF0-9]")

_DENSE_LETTER = re.compile("[" + "".join(
    _SCRIPT_RANGES[k] for k in ("kana", "han", "hang", "thai", "lao",
                                 "khmr", "mymr", "deva", "beng", "sinh",
                                 "arab")) + "]")

def _word_repeat(a: str, b: str) -> bool:
    ""
    a, b = (a or "").lower(), (b or "").lower()
    if a == b:
        return True
    same = 0
    for x, y in zip(a, b):
        if x != y:
            break
        same += 1
    return same >= 4

def _join_cpu_end(text, reread, lang):
    """Join an empty-tail retry only at a unique seam. Never rewrite a number."""
    if not reread or text_garbage(reread) or not text_lang_proof(reread, lang):
        return text
    if lang == "ja":
        # A truncated Japanese clause can end with a guessed particle.
        # Require an exact prefix, allowing only that single open particle to move.
        bare = text.rstrip("。！？.!?、… \t\r\n")
        for head in (bare, bare[:-1] if bare == text and bare.endswith(
                ("も", "は", "の", "が", "に", "を")) else ""):
            for n in range(min(len(head), len(reread), 24), 4, -1):
                key = head[-n:]
                if (not reread.startswith(key) or head.count(key) != 1
                        or reread.count(key) != 1
                        or not re.fullmatch(r"[ぁ-んァ-ヶ一-龯ー]+", key)):
                    continue
                extra = reread[n:]
                if (not re.fullmatch(r"[ぁ-んァ-ヶ一-龯ー、]{2,40}[。！？]?", extra)
                        or re.search(r"[〇零一二三四五六七八九十百千万億兆]", extra)):
                    return text
                return head + extra
        return text
    joined = _extend_endpoint(text, reread)
    if joined == text or _fact_classify(joined) != _fact_classify(text):
        return text
    return joined

def _extend_endpoint(text, reread):
    """Only append after a matching, unique suffix. Never replace a clause."""
    if not reread or text_garbage(reread):
        return text
    # Japanese boundaries often have no whitespace. Match a literal suffix
    # after the last punctuation and refuse ambiguous or multi-clause joins.
    # (.213) the trailing punctuation itself is unreliable evidence: check
    # the script on the bare tail, keep the original punctuation on join.
    bare = text.rstrip("。！？.!?、… \t\r\n")
    if bare and re.search(r"[ぁ-んァ-ヶ一-龯]$", bare):
        suffix = bare[-8:]
        if len(suffix) >= 6 and reread.count(suffix) == 1:
            extra = reread.split(suffix, 1)[1].lstrip("。！？.!?、…")
            if re.fullmatch(r"[ぁ-んァ-ヶ一-龯ー]{1,20}[。！？]?", extra):

                tp = re.search(r"[。！？]\s*$", extra)
                if not tp:
                    tp = re.search(r"[。！？]\s*$", text)
                term = tp.group(0).strip() if tp else ""
                return bare + extra.rstrip("。！？.!?、… ") + term
        return text
    left = list(re.finditer(r"\w+", text.casefold()))
    right = list(re.finditer(r"\w+", reread.casefold()))
    if not left or not right:
        return text
    # Require a lexical anchor, including the incomplete last word.
    for size in range(min(len(left), 8), 1, -1):
        key = [x.group() for x in left[-size:]]
        if sum(map(len, key)) < 7:
            continue
        hits = [i for i in range(len(right)-size+1)
                if [w.group() for w in right[i:i+size-1]] == key[:-1]
                and right[i+size-1].group().startswith(key[-1])]
        if len(hits) == 1:
            last = right[hits[0]+size-1]
            extra = reread[last.start()+len(key[-1]):]
            if (len(extra) <= 55 and _letters(extra) and not any(c.isdigit() for c in extra)
                    and not re.search(r"[.!?。！？].+\w", extra)):
                return text[:left[-1].end()] + extra
            break
    return text

def _seam_cover(prev: str, new: str) -> str | None:
    ""
    prev = (prev or "").strip()
    new = (new or "").strip()
    if not prev or not new:
        return None
    pw = re.findall(r"\w+", prev)
    nw = list(re.finditer(r"\w+", new))
    if not pw or len(nw) < len(pw):
        return None
    for k, w in enumerate(pw):
        if nw[k].group().casefold() != w.casefold():
            return None
    if len(nw) == len(pw):
        return prev
    return new

def _merge_chunk(prev: str, new: str) -> str:
    ""
    prev = (prev or "").strip()
    new = (new or "").strip()
    if not prev:
        return new
    if not new:
        return prev

    spaced = bool(_SPACED_SCRIPT.match(prev[-1]) and
                  _SPACED_SCRIPT.match(new[0]))
    dense = bool(not spaced and _DENSE_LETTER.match(prev[-1]) and
                 _DENSE_LETTER.match(new[0]))
    if dense:

        lim = min(len(prev), len(new), 12)
        for k in range(lim, 1, -1):
            if prev[-k:] == new[:k]:
                return prev + new[k:]
        # Overlapping reads may split a yen price inside its unit. A
        # doubled multiplier would change its value (六万 + 万円). Other
        # single-character repeats can be legitimate syllables or numbers.
        if (prev[-1] == new[0] and new.startswith("円", 1)
                and re.fullmatch(r"[一二三四五六七八九0-9０-９][十百千万億]|[十百千][万億]", prev[-2:])):
            return prev + new[1:]
        return prev + new
    if spaced or " " in prev or " " in new:
        pw, nw = prev.split(), new.split()
        for n in range(min(len(pw), len(nw)), 0, -1):
            if pw[-n:] == nw[:n]:
                nw = nw[n:]
                break

        for k in range(min(len(nw), 8), 1, -1):
            head = nw[:k]
            if sum(len(w) for w in head) < 8 or len(pw) < k:
                continue
            i = len(pw) - k
            if all(_word_repeat(a, b) for a, b in zip(pw[i:], head)):
                if len(pw[-1]) < len(head[-1]):
                    return " ".join(pw[:i] + head + nw[k:])
                nw = nw[k:]
                break
        if not nw:
            return prev
        return prev + " " + " ".join(nw)
    lim = min(len(prev), len(new), 12)
    for k in range(lim, 1, -1):
        if prev[-k:] == new[:k]:
            return prev + new[k:]
    return prev + new

def _letters(text: str) -> int:
    ""
    return len(re.findall(r"\w", text or "", flags=re.UNICODE))

# (audit: «a cut prefix must not eat the remainder's sign, currency symbol
# or decimal separator»)
_CUT_PROTECT = set("+−-¥$€₽£₴₸￥%‰")

_CUT_SKIP = set(".,;:!?…—–()[]{}«»\"'`|/@#&*_^<>~=。、・〜「」『』")

def _rest_semantic(rest: str) -> bool:
    ""
    return any(c.isalnum() or c in _CUT_PROTECT for c in rest or "")

def _join_tail(head: str, tail: str) -> str:
    ""
    t = (tail or "").strip().lstrip(".。!！?？,，、 ")
    h = (head or "").rstrip()
    if not h:
        return t
    if not t:
        return h
    if h[-1] in ".。!！?？" and _letters(t) <= 6 \
            and not re.match(r"[A-ZА-ЯЁ]", t):
        h = h[:-1].rstrip()

    m_h = re.search(r"\w\W*$", h)
    m_t = re.match(r"\W*(\w)", t)
    gap = "" if (m_h is None or m_t is None
                 or _SPACED_SCRIPT.match(m_h.group(0)) is None
                 or _SPACED_SCRIPT.match(m_t.group(1)) is None) else " "
    return h + gap + t

def _join_trans(head: str, tail: str) -> str:
    ""
    h = (head or "").strip()
    t = (tail or "").strip()
    if not h:
        return t
    if not t:
        return h
    m_h = re.search(r"\w\W*$", h)
    m_t = re.match(r"\W*(\w)", t)
    gap = "" if (m_h is None or m_t is None
                 or _SPACED_SCRIPT.match(m_h.group(0)) is None
                 or _SPACED_SCRIPT.match(m_t.group(1)) is None) else " "
    return h + gap + t

QUIET_MARGIN_DB = float(CFG.get("mics", {}).get("quiet_margin_db", 9.0))

DUAL_PARTNER_DB = float(CFG.get("mics", {}).get("dual_partner_db", 3.0))

PARTNER_LIVE_S = float(CFG.get("mics", {}).get("dual_partner_live_s", 1.0))

DUAL_MAIN_DB = float(CFG.get("mics", {}).get("dual_main_db", 6.0))

BACKLOG_WARN = int(CFG.get("mics", {}).get("backlog_warn_blocks", 150))
BACKLOG_TRIM = int(CFG.get("mics", {}).get("backlog_trim_blocks", 30))

Q_AGE_LAG = float(os.environ.get("LOCALSTAFF_Q_AGE_LAG", "5.0"))

PARTIAL_MAX_Q = max(0, int(CFG.get("mics", {}).get("partial_max_q_blocks", 8)))

MIC_SILENT_S = 4.0
MIC_ZERO_S = 12.0

RESCUE_GATE_SOFTEN = float(CFG.get("mics", {}).get("rescue_gate_soften", 0.06))

RESCUE_MIN_VOICED_S = float(CFG.get("mics", {}).get("rescue_min_voiced_s", 1.0))

LOUD_OVERRIDE_DB = float(CFG.get("mics", {}).get("loud_override_db", 8.0))
LOUD_OVERRIDE_MIN_S = float(
    CFG.get("mics", {}).get("loud_override_min_s", 1.5))

LEVEL_WIN_S = 20.0       # History used by the acoustic and background gates.
ASR_WHOLE_S = 22.0       # Same bound for streaming and the final full read.
# Both PCM rings need room for ongoing capture during finalization and
# for acoustic alignment. Never extend the recognition interval itself.
AUX_WIN_S = ASR_WHOLE_S + 2.0
AUX_BAL_EMA = 0.4
AUX_SPEECH_DB = 6.0

VOICED_FLOOR_DB = float(CFG.get("mics", {}).get("voiced_floor_db", 3.0))
RESCUE_MARGIN_DB = float(CFG.get("mics", {}).get("rescue_margin_db", 3.0))
TEXT_PROOF_MIN = int(CFG.get("mics", {}).get("text_proof_min", 12))

# mics.aux_strong_db / mics.aux_strong_blocks / mics.aux_seg_max_s.
AUX_SEG_DB = float(CFG.get("mics", {}).get("aux_strong_db", -38.0))
AUX_SEG_MIN = int(CFG.get("mics", {}).get("aux_strong_blocks", 6))
AUX_SEG_MAX_S = float(CFG.get("mics", {}).get("aux_seg_max_s", 12.0))

AUX_SEG_REL_DB = float(CFG.get("mics", {}).get("aux_rel_db", 8.0))
AUX_FLOOR_DB = float(CFG.get("mics", {}).get("aux_floor_db", -55.0))
AUX_FLOOR_MIN_DB = float(CFG.get("mics", {}).get("aux_floor_min_db", -60.0))
AUX_BRIDGE_Q = int(CFG.get("mics", {}).get("aux_bridge_blocks", 4))
AUX_HANG_Q = int(CFG.get("mics", {}).get("aux_hang_blocks", 8))
AUX_CTX_OVER = int(CFG.get("mics", {}).get("aux_ctx_overlap_blocks", 8))

AUX_GAP_S = float(CFG.get("mics", {}).get("aux_gap_s", 0.5))
AUX_PART_MIN = int(CFG.get("mics", {}).get("aux_partial_min_blocks", 16))
AUX_CLAIM_PAD_S = float(CFG.get("mics", {}).get("aux_claim_pad_s", 0.5))
AUX_CLAIM_FRAC = float(CFG.get("mics", {}).get("aux_claim_frac", 0.5))

AUX_KEEP_FREE_S = float(CFG.get("mics", {}).get("aux_keep_free_s", 0.6))

AUX_BARGE_HITS = 2
AUX_BARGE_FRESH_S = 3.0
AUX_BARGE_MAX_Q = 4

AUX_RESERVE_MAX_S = 8.0
AUX_RESERVE_MAX = 2

SIDE_CACHE_S = float(CFG.get("mics", {}).get("side_cache_s", 4.0))

# dependency on a confirmed staff turn to obtain the first baseline»).
SIDE_CAL_DB = float(CFG.get("mics", {}).get("side_cal_db", 4.0))

SIDE_TRANSLATE_CONF = float(
    CFG.get("mics", {}).get("side_translate_conf", 0.35))
SIDE_STRONG_CONF = float(CFG.get("mics", {}).get("side_strong_conf", 0.5))

SIDE_OBS_MAX = int(CFG.get("mics", {}).get("side_obs_max", 8))

TW_WIN_S = float(CFG.get("mics", {}).get("turn_window_s", 0.5))
TW_KEEP = int(CFG.get("mics", {}).get("turn_window_keep", 24))
TW_MIN_FR = int(CFG.get("mics", {}).get("turn_window_min_frames", 6))
TW_MIN_WIN = int(CFG.get("mics", {}).get("turn_window_min_windows", 3))
TW_DIR_DB = float(CFG.get("mics", {}).get("turn_window_dir_db", 1.5))
TW_REL_DB = float(CFG.get("mics", {}).get("turn_window_rel_db", 2.0))
TW_STAB = float(CFG.get("mics", {}).get("turn_window_stability", 0.7))
TW_CLIP_DB = float(CFG.get("mics", {}).get("turn_window_clip_db", -1.0))
TW_REF_MAX = int(CFG.get("mics", {}).get("turn_window_ref_max", 6))

TW_PRIM_DB = float(CFG.get("mics", {}).get("turn_window_prim_db", 2.0))

PROV_REF_MAX = 12

AUX_NOISE_CEIL_DB = float(CFG.get("mics", {}).get("aux_noise_ceiling_db", -25.0))

def _rms_db(block: np.ndarray) -> float:
    ""
    if (_audio_rs is not None and isinstance(block, np.ndarray) and block.ndim == 1
            and block.dtype == np.float32 and block.flags.c_contiguous):
        rms = _audio_rs.rms(block)
    else:
        rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, 1e-6)))

_LANG_CACHE: list[str] = []

def supported_langs() -> list[str]:
    ""
    global _LANG_CACHE
    if tiny_selected():
        return list(tiny_languages.LANGUAGES)
    if not _LANG_CACHE:
        full = list(CFG["langs"].get("full", []))
        if SUPPORTED:
            _LANG_CACHE = [c for c in full if c in SUPPORTED] or list(SUPPORTED)
        else:
            _LANG_CACHE = full
    return _LANG_CACHE

# ---------------------------------------------------------------------------

NOTICES = {
    "loading_wait": {
        "ja": "モデルはまだロード中です — もう少しお待ちください。",
        "ru": "Модели ещё загружаются — чуть позже.",
        "en": "Models are still loading — one moment."},
    "load_first": {
        "ja": "先に「モデルをロード」を押して、準備完了をお待ちください。",
        "ru": "Сначала нажмите «Загрузить модели» и дождитесь готовности.",
        "en": "Press “Load models” first and wait until it is ready."},
    "loading_models": {
        "ja": "モデルをメモリにロードしています…",
        "ru": "Загружаем модели в память…",
        "en": "Loading models into memory…"},
    "unloaded": {
        "ja": "モデルをアンロードしました — メモリは空きになりました。",
        "ru": "Модели выгружены — память свободна.",
        "en": "Models unloaded — memory is free now."},
    "mic_open_fail": {
        "ja": "マイクを開けません: {e}",
        "ru": "Не удалось открыть микрофон: {e}",
        "en": "Cannot open microphone: {e}"},
    "mic_busy": {
        "ja": "マイクを開けません: {e}",
        "ru": "Микрофон не открывается: {e}",
        "en": "Microphone cannot be opened: {e}"},
    "mic_alt": {
        "ja": "マイクは代替モードで開きました: {p}。認識は 16 kHz のままです。",
        "ru": "Микрофон открылся в обходном режиме: {p}. Распознавание остаётся 16 кГц.",
        "en": "Microphone opened in an alternate mode: {p}. Recognition stays at 16 kHz."},
    "mic_silent": {
        "ja": "マイクから音が来ません（{s}秒ブロックなし）。{d}",
        "ru": "Микрофон молчит: блоков нет {s} с. {d}",
        "en": "The microphone is silent: no audio blocks for {s} s. {d}"},
    "mic_zero": {
        "ja": "マイクは開きましたが信号はゼロです。{d}",
        "ru": "Микрофон открыт, но весь звук нулевой. {d}",
        "en": "The microphone is open, but the signal is all zeros. {d}"},
    "mic_switched": {
        "ja": "マイクの読み方を変えました: {p}。前の経路は黙っていました。",
        "ru": "Микрофон пересел на другой путь: {p} — прежний молчал.",
        "en": "The microphone switched to another path: {p} — the previous one was silent."},
    "mic_stalled": {
        "ja": "マイクの音が止まりました（{s}秒ブロックが来ません）。{d}",
        "ru": "Микрофон замолчал: блоки перестали приходить {s} с. {d}",
        "en": "The microphone went quiet: audio blocks stopped {s} s ago. {d}"},
    "mic_access_denied": {
        "ja": "Windowsがデスクトップアプリのマイク利用を禁止しています。"
              "設定 → プライバシーとセキュリティ → マイクで許可してください。",
        "ru": "Windows запретила приложениям рабочего стола доступ к "
             "микрофону: Параметры → Конфиденциальность и безопасность → "
             "Микрофон.",
        "en": "Windows blocks microphone access for desktop apps: Settings → "
             "Privacy & security → Microphone."},
    "chan_error": {
        "ja": "チャンネル「{r}」でエラー: {e}",
        "ru": "Ошибка в канале «{r}»: {e}",
        "en": "Error in the “{r}” channel: {e}"},
    "voice_reset_done": {
        "ja": "スタッフの声とお客様の声を忘れました — 二人とも一言ずつお話しください。",
        "ru": "Забыли оба голоса — пусть сотрудник и клиент скажут по одной фразе.",
        "en": "Both voices forgotten — staff and client, please say one phrase each."},
    "vp_reset_staff": {
        "ja": "スタッフの声を忘れました — 一言お話しください。",
        "ru": "Забыли голос сотрудника — пусть он скажет одну фразу.",
        "en": "Staff voice forgotten — please say one phrase."},
    "vp_reset_client": {
        "ja": "お客様の声を忘れました — 一言お話しください。",
        "ru": "Забыли голос клиента — пусть клиент скажет одну фразу.",
        "en": "Client voice forgotten — please say one phrase."},
    "mic_same": {
        "ja": "両マイクが同一デバイスです。単一マイクモードで動作します（会話は声で分担されます）。",
        "ru": "Оба микрофона — одно и то же устройство: работаю в режиме одного микрофона (реплики разберёт по голосам).",
        "en": "Both mics are the same device — running in single-mic mode (speech is split by voice)."},
    "vp_default": {
        "ja": "選択した声モデルがディスク上没有 — デフォルトモデルで起動します。",
        "ru": "Выбранной голосовой модели нет на диске — запускаю модель по умолчанию.",
        "en": "The chosen voice model is not on disk — starting the default one."},
    "vp_model_change": {
        "ja": "声モデルが変わりました — 以前覚えた声は忘れました。二人とも一言ずつお話しください。",
        "ru": "Модель голосового замка сменилась — запомненные голоса забыты: "
             "сотруднику и клиенту нужно сказать по одной фразе заново.",
        "en": "The voice-lock model changed — saved voices are forgotten: "
             "staff and client, please say one phrase each again."},
    "mt_fallback": {
        "ja": "翻訳エンジン{a}が起動しませんでした — {b}に切り替えます。",
        "ru": "Переводчик на {a} не запустился — переключаюсь на {b}.",
        "en": "Translator on {a} failed to start — switching to {b}."},
    "asr_tiny": {
        "en": "TinyASR is ready. The visitor can speak first or you can choose a language.",
        "ru": "TinyASR готов. Клиент может заговорить первым или вы можете выбрать язык.",
        "ja": "TinyASR の準備ができました。お客様に先に話していただくか、言語を選択してください。"},
    "asr_nemotron": {
        "ja": "音声認識はNemotron ASRで動きます。言語を先に確定してから読みます"
              "ので、他の言語の文字が混ざりません。",
        "ru": "Распознавание речи ведёт Nemotron ASR: язык закрепляется заранее,"
              " поэтому чужих букв в тексте не бывает.",
        "en": "Speech recognition runs on Nemotron ASR: the language is pinned"
              " up front, so foreign letters cannot leak into the text."},
    "asr_nemotron_dead": {
        "ja": "Nemotron ASRが起動しません — models/asr-nemotron とライブラリ "
              "transcribe-cpp を確認してください（起動時のダウンロード窓から）。",
        "ru": "Nemotron ASR не запускается — проверьте папку models/asr-nemotron "
             "и библиотеку transcribe-cpp (их устанавливает окно загрузки при запуске).",
        "en": "Nemotron ASR cannot start — check models/asr-nemotron and the "
             "transcribe-cpp library (installed from the download window)."},
    "diar_required": {
        "ja": "話者分離を開始できません。アプリを再起動して必要なファイルをダウンロードするか、通常モードに切り替えてください。",
        "ru": "Не удалось запустить разделение голосов. Перезапустите приложение для загрузки файлов или выберите обычный режим.",
        "en": "Speaker separation could not start. Restart the app to download missing files or switch to standard mode."},
    "diar_crash": {
        "ja": "話者の分離でエラー — 旧方式のロジック（声とマイクの照合）で"
              "継続します。通話内容は失われません。",
        "ru": "Разделение речи сбойнуло — продолжаю по старой логике "
              "(сопоставление по голосу/микрофону). Фразы не теряются.",
        "en": "Speaker separation hit an error — continuing in V1 mode "
              "(voice/mic matching). Speech is not lost."},

    "speak_longer": {
        "ja": "もう少し長いフレーズで話してください。"
              "そうすると言語を判定できます。",
        "ru": "Поговорите чуть более длинной фразой — "
              "так мы сможем определить язык.",
        "en": "Please speak a slightly longer phrase "
              "so we can detect your language."},

    "mode_unknown": {
        "ja": "モードが不明です: {mode}",
        "ru": "Неизвестный режим: {mode}",
        "en": "Unknown mode: {mode}"},
    "mode_busy": {
        "ja": "録音中はモードを変更できません。",
        "ru": "Нельзя сменить режим во время записи.",
        "en": "Cannot change mode while recording."},
    "lang_required": {
        "ja": "お客様のことばを選択してください。",
        "ru": "Выберите язык клиента.",
        "en": "Select the customer's language."},
    "lang_locked": {
        "ja": "ペア言語は録音中は変更できません。",
        "ru": "Пара языков зафиксирована на время записи.",
        "en": "The language pair is fixed while recording."},
    "mic_same_reject": {
        "ja": "スタッフ用とお客様用に別々のマイクを選択してください。",
        "ru": "Выберите разные микрофоны для сотрудника и клиента.",
        "en": "Select different microphones for staff and customer."},
    "performance_missing": {
        "ja": "設定で不足しているモデルをダウンロードしてください。",
        "ru": "Скачайте недостающие модели в настройках.",
        "en": "Download the missing models in settings."},
    "mt_missing": {
        "ja": "選択した翻訳モデルがありません。セットアップで追加してください。",
        "ru": "Выбранного переводчика нет на диске. Добавьте его в установщике.",
        "en": "Translation model missing. Add it in setup."},
    "start_failed": {
        "ja": "会話を開始できませんでした。もう一度お試しください。",
        "ru": "Не удалось начать разговор. Попробуйте ещё раз.",
        "en": "Could not start the conversation. Try again."},
    "load_failed": {
        "ja": "モデルを読み込めませんでした。設定を確認してください。",
        "ru": "Не удалось загрузить модели. Проверьте настройки.",
        "en": "Model load failed. Check your settings."},
    "cpu_single_mic": {
        "ja": "CPUモードでは2つのマイクが必要です。",
        "ru": "Режим CPU требует два разных микрофона.",
        "en": "CPU mode requires two different microphones."},
    "mic_missing": {
        "ja": "マイクの接続を確認してください。",
        "ru": "Проверьте подключение микрофона.",
        "en": "Check the microphone connection."},
    "mem_warn": {
        "ja": "メモリが少ないため、動作が遅くなる場合があります。",
        "ru": "Мало оперативной памяти. Программа может работать медленнее.",
        "en": "Low memory may slow down the application."},
}

ROLE_LBL = {
    "staff":  {"ja": "スタッフ", "ru": "сотрудник", "en": "staff"},
    "client": {"ja": "お客様",   "ru": "клиент",    "en": "client"},
    "shared": {"ja": "共通マイク", "ru": "общий микрофон", "en": "shared mic"},
}

def notice(key: str, **kw):
    lang = getattr(sess, "ui_lang", "ja")
    d = NOTICES.get(key, {})
    tpl = d.get(lang) or d.get("en") or key
    kw = {k: (ROLE_LBL.get(v, {}).get(lang, v) if k == "r" else v)
          for k, v in kw.items()}
    try:
        text = tpl.format(**kw)
    except Exception:
        text = tpl
    hub.broadcast({"type": "notice", "key": key, "text": text})

# ---------------------------------------------------------------------------
class Hub:
    ""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self._power_task = None
        self._power_epoch = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.latest: dict = {}
        self._flow: dict[str, list] = {}
        self.anomalies = 0

    def set_state(self, **kw):
        self.latest.update(kw)

    def _watch(self, msg: dict):
        t = msg.get("type")
        if t == "cleared":
            self._flow.clear()
            return
        if t in ("status", "hello", "state", "dialog", "lang", "notice",
                 "state_req"):
            return
        fid = msg.get("id") or (msg.get("entry") or {}).get("id")
        if not fid:
            return
        st = self._flow.setdefault(fid, [])
        bad = None
        if t == "listen":
            if msg.get("on"):
                if "open" in st:
                    bad = "double listen-on"
                else:
                    st.append("open")
            else:
                if "open" in st:
                    st.append("closed")
        elif t == "partial":
            if "open" not in st or "closed" in st:
                bad = "partial outside live turn"
        elif t == "final":
            if "final" in st:
                bad = "second final"
            st.append("final")
        elif t == "dropped":
            st.append("dropped")
        elif t == "trans":
            st.append(t)
        if bad:
            self.anomalies += 1
            line = f"ANOMALY: {bad}: {t} id={fid} flow={'>'.join(st) or '-'}"
            print(line, file=sys.stderr)
            dlg_log(line)
        if len(self._flow) > 600:
            for k in list(self._flow)[:300]:
                self._flow.pop(k, None)

    def broadcast(self, msg: dict):
        # A pending draft stays off-screen until the recognizer has a usable
        # source. This covers regular, streaming and buffered partials alike.
        if (msg.get("type") == "partial" and msg.get("chan") == "staff"
                and not _staff_source_ok(msg.get("text"), msg.get("lang"))):
            msg = dict(msg, chan="pending")

        if (msg.get("type") in ("trans", "retext")
                and msg.get("id") in sess.dropped):
            return

        gen = msg.get("session")
        if gen is not None and gen != sess.epoch:
            return
        if _DBG and msg.get("type") == "dropped":

            try:
                import traceback
                fr = traceback.extract_stack()[-2]
                dlg_log(f"dbg drop ("
                        f"{msg.get('id') or (msg.get('entry') or {}).get('id')}): "
                        f"{fr.name} @ server.py:{fr.lineno}")
            except Exception:
                pass
        try:
            self._watch(msg)
        except Exception:
            pass
        if self.loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._send(msg), self.loop)

    @staticmethod
    def _mic_levels(channels, now):
        """UI envelope only. Read existing capture meters, never touch the audio pipeline."""
        levels = {}
        for ch in channels:
            uid = getattr(ch, "utt_id", None)
            if not uid or not getattr(ch, "speaking", False):
                continue
            aux = getattr(ch, "_aux_owned", False) or getattr(ch, "_asr_src", "a") == "b"
            ring = getattr(ch, "_aq" if aux else "_pq", None)
            if not ring:
                continue
            peak = -120.0
            # Three recent 32 ms blocks. Capture can clear a deque between reads.
            try:
                for i in range(1, min(3, len(ring)) + 1):
                    stamp, db = ring[-i]
                    if -.12 <= now - stamp <= .20 and peak < db <= 6:
                        peak = db
            except IndexError:
                continue
            if uid == ch.utt_id:
                levels[uid] = max(0, min(20, round((peak + 60) / 2.2)))
        return levels

    def _arm_meter(self, epoch):
        """One loop per active conversation, regardless of engine placement."""
        if not self.clients or not sess.active or sess.epoch != epoch:
            return
        if (self._power_epoch == epoch and self._power_task is not None
                and not self._power_task.done()):
            return
        self._power_epoch = epoch
        self._power_task = asyncio.create_task(self._meter_while_speaking(epoch))

    def meter_onset(self, epoch):
        # Called once by the channel worker, never by the audio callback.
        loop = self.loop
        if loop is not None and self.clients:
            try:
                loop.call_soon_threadsafe(self._arm_meter, epoch)
            except RuntimeError:  # event loop closed during shutdown
                pass

    async def _meter_while_speaking(self, epoch):
        while self.clients and sess.active and sess.epoch == epoch:
            channels = list(sess.channels.values())
            now = time.monotonic()
            levels = self._mic_levels(channels, now)
            frame = {"type": "mic_power", "levels": levels, "session": epoch}
            # Without diarization there may be no listen-on or draft at all.
            # Indicate real speech without assigning a speaker or opening a bubble.
            for ch in channels:
                uid = getattr(ch, "utt_id", None)
                if (not uid or getattr(ch, "diar", None) is not None
                        or getattr(ch, "voiced_n", 0) < 2
                        or getattr(ch, "hidden", False) or getattr(ch, "vis_dead", False)
                        or uid in getattr(sess, "dropped", ())):
                    continue
                if uid in levels and -.12 <= now - getattr(ch, "last_voice", 0.) <= .30:
                    frame["sensing"] = uid
                    break
                # do_final clears speaking before a potentially long CPU decode.
                # Keep the dots only while the decoder is actually occupied.
                ended = getattr(ch, "turn_end", 0.)
                if uid in levels or (ended and 0 <= now - ended < 15):
                    busy = getattr(getattr(asr, "lock", None), "locked", None)
                    if busy and busy():
                        frame["processing"] = uid
            if not levels and not frame.get("processing"):
                break
            if sess.epoch != epoch or not sess.active:
                break
            # At most ten small frames/sec. Never enqueue samples behind a slow viewer.
            await self._send(frame)
            await asyncio.sleep(.10 if levels else .25)

    async def _send(self, msg: dict):
        if (msg.get("type") in ("listen", "partial") and msg.get("on", True)):
            # A tagged preview can still be queued when Stop or close wins.
            if msg.get("session") is not None and (
                    msg["session"] != sess.epoch or not sess.active or msg.get("id") in sess.dropped):
                return
            self._arm_meter(sess.epoch)
        try:
            data = json.dumps(msg, ensure_ascii=False)
        except Exception as exc:

            dlg_log(f"ANOMALY: {msg.get('type')} не сериализуется: {exc}")
            return
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(data)
            except Exception as exc:
                dead.append(ws)
                dlg_log(f"ANOMALY: клиент отвалился на {msg.get('type')}: {exc}")
        for ws in dead:
            self.clients.discard(ws)

hub = Hub()
asr: ASR | None = None
mt: MT | None = None

speaker: SpeakerEngine | VpProxy | None = None
speaker_id = ""
speaker_rev = 0

speaker_name = ""
load_errors: list[str] = []

# ---------------------------------------------------------------------------
# A single failed opening belongs to its original channel and session. The
# sample never leaves the server and cannot be queued for a second retry.
_TinyOpening = namedtuple("_TinyOpening", "uid epoch rev staff engine expires pcm dur end chosen")
FIRST_RETRY_TTL = 30.

class Session:
    ""

    def __init__(self):

        self.lock = threading.RLock()
        self.active = False
        self.merge_turns = True
        self.anglicisms = Dictionary([])
        staff = CFG.get("langs", {}).get("staff", "ja")
        self.staff_lang = staff if staff in SUPPORTED else "ja"
        self.cust_lang: str | None = None
        self.entries: list[dict] = []

        self.turn_seq = 0

        self.final_ids: set = set()

        self.dropped: set = set()
        self.channels: dict[str, Channel] = {}
        self.mics = {"staff": None, "client": None}

        self.mic_profile = (MIC_PROFILE if MIC_PROFILE in MIC_PROFILES
                            else "single")
        self.mic_mode = "single" if self.mic_profile == "single" else "dual"
        self.mic_class_eff = ("close" if self.mic_profile == "dual_cardioid"
                              else "open")
        self.ui_lang = "ja"

        self.currency = (CUR_DEFAULT if CUR_DEFAULT in CURRENCIES else "USD")

        self.currency_manual = False

        self.voice = self._fresh_voice()

        self.dialog_state = "wait_client"

        self.short_drops = 0

        self.tx_refus = {}
        self.staff_tail_until = 0.0

        self.staff_confirmed = False
        self._staff_check = None

        self.prov_refs: deque = deque(maxlen=PROV_REF_MAX)

        self.meter = v2core.EnrollMeter(SPEAKER_ENROLL_S)

        self.recent: list[tuple[float, str, tuple | None]] = []

        self.voice_ban: dict = {"staff": [], "client": []}

        self.epoch = 0

        self.cust_lang_pending: str | None = None
        self.lang_mode = "auto"
        self.lang_rev = 0
        self.lang_suggestions: tuple[str, ...] = ()
        self.tiny_opening: _TinyOpening | None = None

    @staticmethod
    def _fresh_voice():
        return {r: {"emb": None, "acc": [], "s": 0.0, "w": 0.0,
                    "conf": 0.0, "n": 0,

                    "grp": [], "cent": [], "bs": []}
                    for r in ("client", "staff")}

    def next_id(self):
        self._seq = getattr(self, "_seq", 0) + 1
        return self._seq

    def spell_terms(self, text, lang):
        if self.cust_lang and lang in (self.staff_lang, self.cust_lang):
            return self.anglicisms.apply(text, lang)
        return text

    def clear(self, keep_cust=False):

        with self.lock:

            # dequeue and snapshot lets old work adopt the new epoch»)
            for e in self.entries:
                e["rev_dead"] = True
            self.entries.clear()
            self.lang_suggestions = ()
            self.tiny_opening = None
            self.final_ids.clear()
            self.dropped.clear()
            if not keep_cust:
                self.cust_lang = None
                self.cust_lang_pending = None
                self.lang_mode = "auto"
                self.lang_rev += 1
            self.voice = self._fresh_voice()
            self.dialog_state = "wait_client"
            self.short_drops = 0
            self.tx_refus = {}
            self.staff_tail_until = 0.0

            self.staff_confirmed = False
            self._staff_check = None
            self.prov_refs.clear()
            self.meter.reset()
            voice_gate.reset()
            self.recent.clear()
            self.voice_ban = {"staff": [], "client": []}  # (.128)
            self.epoch += 1
            if self is sess:
                _clear_dialog_work()

sess = Session()

VP_STATS: dict = {
    "requests": 0,
    "embeds": 0,
    "cache_hits": 0,
    "skipped": 0,
    "unneeded": 0,
    "cancelled": 0,

    "sim_recomputes": 0,
    "errors": 0,
    "total_s": 0.0,

    "warm_s": 0.0,
    "max_ms": 0.0,
    "by_source": {},
}

def vp_req(src: str) -> None:
    ""
    VP_STATS["requests"] += 1
    bs = VP_STATS["by_source"]
    bs[src] = bs.get(src, 0) + 1

def vp_stats() -> dict:
    ""
    out = {k: (dict(v) if isinstance(v, dict) else v)
           for k, v in VP_STATS.items()}
    out["total_s"] = round(float(out["total_s"]), 3)
    out["warm_s"] = round(float(out.get("warm_s", 0.0)), 3)
    out["max_ms"] = round(float(out["max_ms"]), 1)
    return out

class MTQueue:
    ""

    def __init__(self):
        self._q = _audio_rs.TranslationJobs() if _audio_rs else deque()
        self._n = 0
        self._cv = threading.Condition()

    def put(self, job):
        kind = job[4]
        jid = job[0].get("id") if isinstance(job[0], dict) else None
        with self._cv:
            # Stop changes epoch before draining under this same condition.
            # Never acquire sess.lock while holding the queue condition.
            if self is mtq and isinstance(job[0], dict):
                stamp = job[5] if len(job) >= 6 else None
                if job[0].get("rev_dead") or (isinstance(stamp, dict)
                        and stamp.get("ep", sess.epoch) != sess.epoch):
                    return
            if _audio_rs is not None:
                self._n += 1
                self._q.submit(self._n, kind, job, jid)
                self._cv.notify()
                return
            if jid is not None and kind in ("final", "draft"):

                drop = ("draft", "segment") if kind == "final" else ("draft",)
                self._q = deque(
                    it for it in self._q
                    if not (it[1] in drop
                            and it[2][0].get("id") == jid))
            self._n += 1
            self._q.append((self._n, kind, job))
            self._cv.notify()

    def get(self, timeout=None):
        with self._cv:

            while not self._q:
                if not self._cv.wait(timeout):
                    raise queue.Empty
            return self._take()

    def get_nowait(self):
        with self._cv:
            if not self._q:
                raise queue.Empty
            return self._take()

    def _take(self):

        # «finals precede required segments, current drafts, optional
        # RT/fix» (audit P0.5)
        if _audio_rs is not None:
            return self._q.take()
        for want in ("final", "segment"):
            for i, it in enumerate(self._q):
                if it[1] == want:
                    del self._q[i]
                    return it[2]
        return self._q.popleft()[2]

    def empty(self):
        return not self._q

    def urgent(self):
        with self._cv:
            if _audio_rs is not None:
                return self._q.urgent()
            return any(kind in ("final", "segment") for _, kind, _ in self._q)

mtq = MTQueue()

draft_busy = threading.Event()

mt_foreground = threading.Event()
mt_busy = threading.Event()

MT_CH: dict[str, "Channel"] = {}

_DUMP_CAP = 600
_dump_n = 0
_dump_lock = threading.Lock()

def _dump_on() -> bool:
    if os.environ.get("LOCALSTAFF_ASR_DUMP", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        return bool((CFG.get("debug") or {}).get("asr_dump", False))
    except Exception:
        return False

def _asr_frame() -> str:
    ""
    try:
        import inspect
        f = inspect.currentframe()
        for _ in range(9):
            if f is None:
                break
            vn = f.f_code.co_varnames
            if vn and vn[0] == "self":
                return f.f_code.co_name
            f = f.f_back
    except Exception:
        pass
    return "?"

def _dump_asr(audio, text, lang, prob, hint):
    ""
    global _dump_n
    if not _dump_on():
        return
    with _dump_lock:
        _dump_n += 1
        n = _dump_n
    if n > _DUMP_CAP:
        return
    try:
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        d = ROOT / "logs" / "asr_dump"
        d.mkdir(parents=True, exist_ok=True)
        import soundfile as sf
        name = f"{n:04d}_{hint or 'auto'}.wav"
        sf.write(str(d / name), a, SR, subtype="FLOAT")
        rms = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
        peak = float(np.max(np.abs(a))) if a.size else 0.0
        rec = {"n": n, "ts": datetime.datetime.now().isoformat(timespec="seconds"),
               "where": _asr_frame(), "file": name, "dur_s": round(a.size / SR, 2),
               "rms_db": round(20.0 * np.log10(max(rms, 1e-9)), 1),
               "peak_db": round(20.0 * np.log10(max(peak, 1e-9)), 1),
               "hint": hint, "text": text or "", "lang": lang or "",
               "conf": round(float(prob or 0.0), 3)}
        with open(d / "index.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if n == 1:
            dlg_log(f"asr dump: папка {d}, запись {name}")
    except Exception:
        pass

_FEED: dict | None = None
_FEED_SIG: tuple = ()
_FEED_AT = 0.0
_ASR_COST = 0.0
_FALL_PATH = ""
_FALL_AT = 0.0

def _feed_note(audio, cap=None):
    ""
    global _FEED, _FEED_SIG, _FEED_AT, _FALL_PATH, _FALL_AT
    try:
        f = feed_format(audio, cap)
    except Exception:
        return
    sig = (f.get("sr"), f.get("dtype"), f.get("ch"), f.get("dev"),
           f.get("path"))
    now = time.monotonic()
    if _FEED is None:
        dlg_log(f"asr feed: {f.get('sr')} Hz, {f.get('dtype')}, "
                f"{f.get('ch')} ch, {f.get('bits', 0):.1f} bit")
    if _FEED is None or sig != _FEED_SIG or now - _FEED_AT >= 2.0:
        _FEED_SIG, _FEED_AT = sig, now
        hub.broadcast(dict(f, type="feed"))
    _FEED = f
    # Native WASAPI stereo is a preferred format even when ASR needs 16 kHz.
    if getattr(cap, "preferred_format", False):
        return
    p = f.get("path")
    if isinstance(p, str) and p and p != _FALL_PATH and now - _FALL_AT > 60.0:
        _FALL_PATH, _FALL_AT = p, now
        dlg_log(f"mic режим: {p}")
        notice("mic_alt", p=p)

ASR_DEC = {"calls": 0, "audio_s": 0.0, "key": None, "n": 0, "dur": 0.0,
           "max": 0, "log_t": 0.0}

EMPTY_CAUSES = ("no_audio", "no_lang", "no_speech", "script_veto",
                "conf_low", "engine")
EMPTY_STATS = {"n": 0, "no_audio": 0, "no_lang": 0, "no_speech": 0,
               "script_veto": 0, "conf_low": 0, "engine": 0}
_ASR_EMPTY = {"code": "", "lang": "", "conf": 0.0}
_EMPTY_LOCK = threading.Lock()

def _note_empty(code, lang, conf_raw):
    ""
    c = str(code or "")
    if c not in EMPTY_CAUSES:
        c = "no_speech"
    with _EMPTY_LOCK:
        _ASR_EMPTY["code"] = c
        _ASR_EMPTY["lang"] = str(lang or "")
        _ASR_EMPTY["conf"] = float(conf_raw or 0.0)
        EMPTY_STATS["n"] += 1
        EMPTY_STATS[c] += 1
    return c

def asr_empty_reason():
    ""
    with _EMPTY_LOCK:
        return (_ASR_EMPTY["code"], _ASR_EMPTY["lang"],
                float(_ASR_EMPTY["conf"]))

def reset_empty_stats():
    ""
    with _EMPTY_LOCK:
        for k in list(EMPTY_STATS):
            EMPTY_STATS[k] = 0
        _ASR_EMPTY["code"] = ""
        _ASR_EMPTY["lang"] = ""
        _ASR_EMPTY["conf"] = 0.0

def _asr_tr(audio, lang, cap=None, *, other_mic=None, voiced_seconds=0.):
    ""
    global _ASR_COST
    t0 = time.perf_counter()
    _feed_note(audio, cap)

    _dk = (id(audio), len(audio))
    ASR_DEC["calls"] += 1
    ASR_DEC["audio_s"] += len(audio) / SR
    if _dk != ASR_DEC["key"]:
        if ASR_DEC["n"] > ASR_DEC["max"]:
            ASR_DEC["max"] = ASR_DEC["n"]
        if _DBG and ASR_DEC["n"] >= 2 \
                and time.monotonic() - ASR_DEC["log_t"] > 10.0:
            ASR_DEC["log_t"] = time.monotonic()
            dlg_log(f"asr декод: один интервал расшифрован {ASR_DEC['n']} "
                    f"раз(а) — {ASR_DEC['n'] * ASR_DEC['dur']:.1f} с стены "
                    f"на {ASR_DEC['dur']:.1f} с звука")
        ASR_DEC["key"], ASR_DEC["dur"] = _dk, len(audio) / SR
        ASR_DEC["n"] = 0
    ASR_DEC["n"] += 1
    try:
        if other_mic is not None or (voiced_seconds > 0. and isinstance(asr, asr_tiny.TinyASR)):
            r = asr.transcribe(audio, lang, other_mic=other_mic, voiced_seconds=voiced_seconds)
        else:
            r = asr.transcribe(audio, lang)
    except Exception:
        import traceback
        traceback.print_exc()
        _note_empty("engine", lang, 0.0)
        _dump_asr(audio, "", None, 0.0, lang)

        _ASR_COST += time.perf_counter() - t0
        return "", None, 0.0
    if _DBG:

        dlg_log(f"dbg asr: {len(audio) / SR:.1f}s аудио → "
                f"{time.perf_counter() - t0:.2f}s вызов"
                + (f" hint={lang}" if lang else ""))
    if not r:
        _note_empty("engine", lang, 0.0)
        _dump_asr(audio, "", None, 0.0, lang)

        _ASR_COST += time.perf_counter() - t0
        return "", None, 0.0
    if not (r[0] or "").strip():

        _c = ""
        try:
            _c = str(asr.empty_reason()[0] or "")
        except Exception:                       # noqa: BLE001
            _c = ""
        _note_empty(_c, r[1], r[2])
    _dump_asr(audio, r[0], r[1], r[2], lang)
    _ASR_COST += time.perf_counter() - t0
    return r

# ---------------------------------------------------------------------------
class _SideQueue(queue.Queue):
    ""

    def drain_prefix(self, is_old, limit: int = 128) -> list:
        out = []
        lim = max(1, int(limit))
        with self.mutex:
            while len(out) < lim and self._qsize() > 0:
                head = self.queue[0]
                if not is_old(head):
                    break
                out.append(self._get())
            self.not_full.notify()
        return out

if _audio_rs is not None:
    _SideQueue = _audio_rs.FrameQueue

def _turn_buffer(frames=()):
    """Keep one owner for the ordered capture references, including lead-in."""
    buf = getattr(_audio_rs, "TurnBuffer", list)()
    if frames:
        buf.extend(frames)
    return buf

def _turn_pcm(buf, lo=0, hi=None):
    """Detached, contiguous decoder input. Preserve NumPy semantics for legacy blocks."""
    n = len(buf)
    lo, hi, _ = slice(lo, hi).indices(n)
    if hi > lo and hasattr(buf, "window"):
        pcm = buf.window(lo, hi)
        if pcm is not None:
            return pcm
    return np.concatenate(buf[lo:hi])

HYBRID_ASR = os.getenv("LOCALSTAFF_HYBRID_ASR", "auto")

def _conversation_reserve_gb():
    """Room needed after Load, excluding the streaming model itself."""
    if "growth" not in load_plan:
        return 0.
    return (load_plan.get("margin_gb", 0.) + load_plan.get("reserve_gb", 0.)
            + sum(load_plan["growth"].values()) + load_plan.get("pending_diar_gb", 0.))

def _preview_has_room(engine):
    # Windows CUDA's backend counter sometimes omits other processes. Check
    # the pinned adapter again at Start, including outstanding ONNX work.
    backend = engine.device
    if backend not in ("cuda", "vulkan") or "growth" not in load_plan:
        return True
    from . import hw as hwmod
    if backend == "cuda":
        free = _measure_free()
    else:
        try:
            free = engine._preview_free_mib() / 1024
        except Exception:
            return False
    need = _conversation_reserve_gb()
    if getattr(engine, "_preview_session", None) is None:
        need = max(hwmod.TWIN_GATE_GB[backend], need + hwmod.TWIN_GB[backend])
    return free is not None and free + 1e-6 >= need

def _configure_hybrid(engine, profile, msg):
    if not cpu_product_mode():
        _prepare_hybrid(engine, profile, enabled=msg.get("asr_streaming") is not False)
        return
    if not isinstance(engine, NemotronASR):
        return
    # The ordinary preset always uses a single offline decoder. Ignore
    # stale start messages and release any preview left by another preset.
    engine.release_preview()
    engine.hybrid_enabled = False
    # The idle ASR pool may occupy every available thread. Under competing
    # load, protect the ordinary final read even with previews switched off.
    if engine.device == "cpu" and engine.available and profile in AC_DUAL_PROFS:
        from app.cpu_runtime import detect
        topology = detect()
        logical = topology.logical if topology else 0
        workers = logical if topology and topology.physical == logical else engine.threads
        engine.cpu_pressure = CpuPressure(logical, workers,
                                          counter=getattr(engine, "_cpu_counter", None),
                                          indices=topology.indices if topology else ())

def _prepare_hybrid(engine, profile, enabled=True):
    if not isinstance(engine, NemotronASR):
        return
    if getattr(engine, "cpu_hybrid", False) or getattr(engine, "cpu_pressure", None) is not None:
        engine.release_preview()
    if not enabled:
        engine.hybrid_enabled = False
        engine.release_preview()
        return
    eligible = (HYBRID_ASR == "1" or
                (HYBRID_ASR == "auto" and engine.device in ("cuda", "vulkan")
                 and profile == "dual_omni"))
    if not eligible:
        engine.hybrid_enabled = False
        if getattr(engine, "_preview_session", None) is not None or getattr(engine, "preview_shared", False):
            engine.release_preview()
        return
    if os.getenv("LOCALSTAFF_ASR_TWIN", "1") == "1" and _preview_has_room(engine):
        engine.prepare_preview()
    elif getattr(engine, "_preview_session", None) is not None:
        engine.release_preview()
    if (engine.device in ("cuda", "vulkan") and getattr(engine, "available", False)
            and engine._preview_session is None):
        engine.prepare_shared_preview()
    engine.hybrid_enabled = eligible and (
        HYBRID_ASR == "1" or getattr(engine, "preview_shared", False)
        or getattr(engine, "_preview_session", None) is not None)

def _hybrid_alignment(before, after):
    """Return the same Unicode anchors and ratio with or without the native core."""
    if before == after:
        return ([difflib.Match(0, 0, len(before))] if len(before) >= 3 else []), 1.
    compare = getattr(_audio_rs, "hybrid_matches", None)
    if compare is not None:
        try:
            blocks = compare(before, after)
            if blocks is not None:
                size = len(before) + len(after)
                ratio = 2. * sum(n for _, _, n in blocks) / size if size else 1.
                return [difflib.Match(a, b, n) for a, b, n in blocks if n >= 3], ratio
        except (TypeError, ValueError, OverflowError, RuntimeError):
            pass
    sm = difflib.SequenceMatcher(None, before, after, autojunk=False)
    return [m for m in sm.get_matching_blocks() if m.size >= 3], sm.ratio()

def _hybrid_prefix_score(head, draft):
    # Preserve SequenceMatcher's popular-character heuristic on long drafts.
    if not head or not draft or len(draft) >= 200:
        return _text_sim(head, draft)
    return _hybrid_alignment(head, draft)[1]

def _hybrid_negations(line):
    """A second negation can reverse one clause even if both readings contain a negative."""
    words = Counter(_RT_NEG_WORD.findall(line.casefold()))
    words.update({m: line.count(m) for m in _RT_NEG_MARKERS if m in line})
    return words

def _hybrid_preserves(source, replacement, *, prefix=False, check_facts=True):
    """Protect facts already heard when accepting another GPU reading."""
    if not source or source == replacement:
        return True
    if prefix or (replacement or "").startswith(source):
        # The new suffix may legitimately introduce a negative or a new date.
        if not _rt_rel_offsets(source) <= _rt_rel_offsets(replacement):
            return False
        if _rt_has_neg(source) and not _rt_has_neg(replacement):
            return False
    elif not _rt_meaning_kept(source, replacement):
        return False
    for pattern in (r"\b(?:не|нет|нельзя|никогда|без)\b", r"\b(?:или|либо)\b|それとも|あるいは",
                    r"\b(?:сразу|сейчас)\b|今すぐ", r"\bпосле\b|完了後"):
        if re.search(pattern, source, re.I) and not re.search(pattern, replacement, re.I):
            return False
    facts = _fact_classify(source) if check_facts else ()
    if facts:
        other = _fact_classify(replacement)
        if any(not any(_fact_compat(f, g) for g in other) for f in facts):
            return False
    return True

def _confirm_pair_price(ch, streamed, reread, pcm):
    """Use one normal tail chunk only on a disputed final price after a mic switch."""
    text, lang, score = streamed
    full, iso, p = reread
    size = int(min(8., ASR_CHUNK_S) * SR)
    if (lang != iso or not score or not p or not 0 < score < p <= 1. or p < PIN_TEXT_TRUST
            or size < SR or pcm.size < 2 * size or overloaded()
            or not _hybrid_preserves(text, full, check_facts=False)):
        return False
    old, new = _fact_classify(text), _fact_classify(full)
    if not old or not new:
        return False
    kind, amount, unit = old[-1]
    if (kind not in ("approx", "exact") or not unit or unit.upper() not in CURRENCIES
            or new[-1][0] != kind or new[-1][2] != unit or new[-1][1] == amount
            or old[-1] in new or new[:len(old)-1] != old[:-1]):
        return False
    # A matching amount in a later sentence cannot settle a disagreement
    # at the start. Limit this tie-break to the final part of both texts.
    try:
        for line in (text, full):
            if MT._num_spans(line)[-1][0] < len(line) // 2:
                return False
        sample, code, prob = ch._asr_pin(pcm[-size:], lang)
    except Exception:
        return False
    if code != lang or not sample or not prob or not PIN_TEXT_TRUST <= prob <= 1.:
        return False
    return _fact_classify(sample) == [new[-1]]

def _hybrid_gap_clear(channel, interval, *, local_word=False):
    """Use existing 10 ms speaker frames only as a veto, never as a new binding."""
    # diar_ov describes the latest second. A one-word check far before
    # the end requires its own frames and zero overlap inside that word.
    if (getattr(channel, "_diar_gap", False)
            or (not local_word and getattr(channel, "diar_ov", 0.) >= DIAR_OVER_SHARE)):
        return False
    if getattr(channel, "diar", None) is None:
        return not local_word
    # The ASR timestamp includes the leading VAD buffer, the first diar row
    # does not. _current_diar excludes any following turn, even after a split.
    pre_ms = getattr(channel, "buf_pre", 0) * 512000 // SR
    start = (interval[0] - pre_ms) // 10
    stop = (interval[1] - pre_ms + 9) // 10
    if start < 0 or stop <= start or not getattr(channel, "drows", None):
        return False
    rows = Channel._current_diar(channel, stop, head=True)
    if rows is None or len(rows) < stop:
        return False
    part = rows[start:stop]
    if not np.isfinite(part).all():
        return False
    overlap = v2core.overlap_share(part)
    if overlap >= DIAR_OVER_SHARE or (local_word and overlap > 0.):
        return False
    lane, confidence = channel.bus.dominant(part, min_run_s=DIAR_MIN_RUN_S)
    if lane is None or confidence < DIAR_BIND_MIN:
        return False
    role = getattr(channel, "resolved", None)
    bound = channel.bus.bind.get(lane)
    if bound is not None:
        return bound == role
    return role not in channel.bus.bind.values()

# One literal edit, scoped to the detected language. No free rewrite and no
# vocabulary hints to the recognizer. Coverage is intentionally conservative.
_HYBRID_NEGATIVE = {code: re.compile(pattern, re.I) for code, pattern in {
    "ar": r"\b(?:لا|لن|لم|ليس)\b", "cs": r"\b(?:ne|nikdy|bez)\b",
    "de": r"\b(?:nicht|nie|niemals|kein(?:e|em|en|er|es)?)\b",
    "en": r"\b(?:(?:(?:do|does|did)\s+)?not|never|no|without)\b",
    "es": r"\b(?:no|nunca|jamás|sin)\b", "fr": r"\b(?:ne\s+pas|pas|jamais|sans)\b",
    "hi": r"(?<!\w)(?:नहीं|मत)(?!\w)", "it": r"\b(?:non|mai|senza)\b",
    "ja": r"ません", "ko": r"\b(?:안|못)\b",
    "nl": r"\b(?:niet|nooit|geen|zonder)\b", "pl": r"\b(?:nie|nigdy|bez)\b",
    "pt": r"\b(?:não|nunca|sem)\b", "ru": r"\b(?:не|нет|нельзя|никогда|без)\b",
    "tr": r"\b(?:değil|asla)\b", "vi": r"\b(?:không|đừng|chưa)\b", "zh": r"没有|沒(?:有)?|没|不",
}.items()}

def _hybrid_negative_edit(text, full, lang):
    """Locate a single dropped negative. Retain punctuation, units and all other words."""
    rx = _HYBRID_NEGATIVE.get(lang)
    if rx is None or len(text) <= len(full) or len(text) > 4096:
        return None
    target = " ".join(full.casefold().split())
    result = previous = None
    for n, match in enumerate(rx.finditer(text)):
        if n >= 16 or previous is not None and not text[previous:match.start()].strip():
            return None
        start, stop = match.span()
        previous = stop
        alternate = text[:start] + ("ます" if lang == "ja" else "") + text[stop:]
        if " ".join(alternate.casefold().split()) == target:
            if result is not None:  # adjacent repetitions have no unique location
                return None
            result = (start, stop)
    return result

_HybridOverlap = namedtuple("_HybridOverlap", "prefix tail_ms shared_ms short whole")

def _hybrid_overlap_ready(ch, nb, cut, cursor):
    """Only a short, already overlapping tail of the same speaker is eligible."""
    flags = getattr(ch, "_buf_v", ())
    snap = getattr(ch, "_sp_snap", None) or {}
    edge = snap.get("pending_cut")
    return (hasattr(_audio_rs, "hybrid_overlap") and getattr(asr, "hybrid_enabled", False)
            and getattr(ch, "_preview_tried", None) == ch.utt_id
            and getattr(ch, "resolved", None) == "staff" and ch.rec_lang == sess.staff_lang
            and getattr(ch, "_turn_gen", None) == getattr(ch, "_src_gen", None)
            and not getattr(ch, "_cpu_restored", 0) and not getattr(ch, "_skip_spans", ())
            and getattr(ch, "_diar_ambiguous_at", None) is None
            and (edge is None or edge < cut and getattr(ch, "brk_src", None) == "pause")
            and 0 <= cut < cursor < nb == snap.get("nb") == len(flags)
            and 400 <= (nb-cut)*32 <= 1200 and any(flags[cut:cursor])
            and not any(flags[cursor+7:]))

def _hybrid_same_turn(ch, samples, *, pause=False):
    """Only consider an intact paired window, without switching source or speaker."""
    snap = getattr(ch, "_sp_snap", None) or {}
    spans = snap.get("spans", ())
    size = len(getattr(ch, "_buf_v", ()))
    allowed = ("self", "pend") if pause else ("self",)
    return (getattr(asr, "hybrid_enabled", False)
            and getattr(sess, "mic_profile", None) == "dual_omni"
            and getattr(ch, "shared", False) and getattr(ch, "aux", None) is not None
            and getattr(ch, "_own", False) and not getattr(ch, "_aux_owned", False)
            and getattr(ch, "_turn_gen", None) == getattr(ch, "_src_gen", -1)
            and not getattr(ch, "_diar_gap", False) and getattr(ch, "diar_ov", 0.) < DIAR_OVER_SHARE
            and getattr(ch, "_diar_ambiguous_at", None) is None
            and 0 < getattr(ch, "rec_blocks", 0) <= size == snap.get("nb") and samples == size*512
            and (pause or snap.get("pending_cut") is None)
            and bool(spans) and spans[0]["attr"] == "self"
            and all(sp["attr"] in allowed for sp in spans))

def _hybrid_open_tail(ch, text, lang, proof, samples):
    """An unassigned first turn can request verification, never assign a role."""
    if (not isinstance(proof, _HybridOverlap) or sess.cust_lang or getattr(sess, "lang_mode", None) != "auto"
            or lang not in SUPPORTED or lang == sess.staff_lang or getattr(ch, "_lang_hyp", False)
            or getattr(ch, "resolved", None) not in (None, "client")
            or not text or proof.prefix != text or getattr(ch, "rec_lang", None) != lang
            or not text_lang_proof(text, lang) or len(_norm_cmp(text)) < 6
            or getattr(ch, "_skip_spans", ()) or not _hybrid_same_turn(ch, samples)
            or not proof.short or len(proof.short) != 1 or samples > ASR_CHUNK_S*SR):
        return False
    return sum(ch._buf_v[ch.rec_blocks:])*512 >= .4*SR

def _hybrid_tail_agrees(proof, prefix, full, samples):
    """A short tail alone cannot establish language. Match it in the full audio."""
    if not proof.whole or len(proof.whole) != 1:
        return False
    short, whole = _hybrid_packet(proof.short), _hybrid_packet(proof.whole)
    tail = _norm_cmp("".join(t[0] for t in short))
    before, after = _norm_cmp(prefix), _norm_cmp(full)
    if (len(tail) < 3 or not tail.isalpha() or after != before + tail
            or _norm_cmp("".join(t[0] for t in whole)) != after
            or _hybrid_negations(prefix) != _hybrid_negations(full)
            or _fact_classify(prefix) != _fact_classify(full)
            or _rt_rel_offsets(prefix) != _rt_rel_offsets(full)):
        return False
    duration, tail_ms = samples*1000//SR, proof.tail_ms
    if not 0 < tail_ms < duration:
        return False

    def frames(tokens, ms):
        result = []
        for piece, start, stop, prob in reversed(tokens):
            key = _norm_cmp(piece)
            if not key:
                continue
            if (not .70 <= prob <= 1. or not 0 <= start < stop <= ms+80
                    or (result and start > result[-1])):
                return []
            result.extend([start]*len(key))
            if len(result) >= len(tail):
                break
        return result

    a, b = frames(short, tail_ms), frames(whole, duration)
    delta = duration - tail_ms
    return (len(a) == len(b) == len(tail)
            and all(abs(x+delta-y) <= 240 for x, y in zip(a, b)))

def _hybrid_repeated_join(ch, proof, text, full, lang, samples):
    """Drop only an exact repeated phrase inside the two windows' shared audio."""
    if (not _hybrid_same_turn(ch, samples) or not Channel._turn_language_matches(ch, lang)
            or getattr(ch, "_skip_spans", ()) or not text.startswith(proof.prefix)
            or not proof.whole or len(proof.whole) != 1 or proof.shared_ms < 320
            or _hybrid_negations(text) != _hybrid_negations(full)
            or _fact_classify(text) != _fact_classify(full) or not _hybrid_preserves(text, full)):
        return False
    left, right = _norm_cmp(proof.prefix), _norm_cmp(text[len(proof.prefix):])
    confirmed = _norm_cmp(full)
    n = len(left)+len(right)-len(confirmed)
    if (not 6 <= n <= min(len(left)-4, len(right)-2)
            or not confirmed.startswith(left) or not confirmed.endswith(right)
            or not right[:n].isalpha() or confirmed.count(right[:n]) != 1):
        return False
    start = samples*1000//SR - proof.tail_ms
    stop = start + proof.shared_ms
    if not 0 <= start < stop < samples*1000//SR:
        return False
    # Token times are quantized in 80 ms steps. A genuine repeat outside
    # the overlap must not disappear, even if the whole read omits it.
    tokens = _hybrid_packet(proof.whole)
    pos = 0
    for part, t0, t1, prob in tokens:
        end = pos + len(_norm_cmp(part))
        if pos < len(left) and end > len(left)-n and end > pos:
            if not (start-80 <= t0 < t1 <= stop+80 and .85 <= prob <= 1.):
                return False
        pos = end
    return _norm_cmp("".join(t[0] for t in tokens)) == confirmed

def _hybrid_duplicate_at(text, pos):
    """A repeated phrase at the recorded cut. Keep normal single-word alignment."""
    left = re.findall(r"\w+", text[:pos].casefold())
    right = re.findall(r"\w+", text[pos:].casefold())
    return any(left[-n:] == right[:n] and len("".join(right[:n])) >= 6
               for n in range(2, min(len(left), len(right), 13)))

def _hybrid_quantity_match(ch, text, full, lang, score, prior, rescue, samples, split_at):
    """Protect counts at a cut. None leaves ordinary alignment in charge."""
    skip = getattr(ch, "_skip_spans", ())
    if (not getattr(asr, "hybrid_enabled", False) or getattr(sess, "mic_profile", None) != "dual_omni"
            or not (any(lo == 0 for lo, _ in skip) if rescue else split_at)):
        return None
    before, after = _norm_cmp(text), _norm_cmp(full)
    old, new = MT._num_spans(text), MT._num_spans(full)
    if bool(re.search(r"\d", before)) == bool(re.search(r"\d", after)):
        # A repeated count at the join may occur only once in the full read.
        # Veto substitutions, leaving duplicate removal to the timing checks.
        if old:
            if any(not any(x[2:4] == y[2:4] and (not x[4] or x[4] == y[4]) for y in new)
                   for x in old):
                return False
        elif before not in after:
            if any(c.isnumeric() and c not in after for c in before):
                return False
            def words(line):
                return set(re.sub(r"[-.,!?;:،。！？–—]+", " ", line.casefold()).split())
            missing = [w for w in words(text) - words(full) if not any(c.isnumeric() for c in w)]
            if missing and not same_quantities(" ".join(missing), "", lang):
                return False
        return None
    if not old or not new:
        # Without a parser for this wording, similarity cannot prove equivalence.
        return None if before in after else False
    if ([v[2:5] for v in old] != [v[2:5] for v in new]
            or _hybrid_negations(text) != _hybrid_negations(full)
            or _rt_rel_offsets(text) != _rt_rel_offsets(full)):
        return False
    if len(old) != 1 or old[0][-1] == new[0][-1]:
        return None
    i, end, kind, value, unit, _, _ = old[0]
    j, stop = new[0][:2]
    suffix = _norm_cmp(text[end:])
    if suffix != _norm_cmp(full[stop:]):
        return False
    a, b = text[:i].strip(), full[:j].strip()
    if not rescue and _norm_cmp(a) == _norm_cmp(b):
        return None
    if (not .90 <= score <= 1. or not _hybrid_same_turn(ch, samples, pause=not rescue)
            or not Channel._turn_language_matches(ch, lang)
            or ch.rec_lang != lang or ch.rec_text != text):
        return False
    if (kind != "num" or not suffix
            or unit in _FACT_DUR_CLS or unit.upper() in CURRENCIES
            or re.search(r"\d", text[:i]+text[end:]+full[:j]+full[stop:])
            or not _fact_classify(text) == _fact_classify(full) == [("exact", value, unit)]
            or not _hybrid_preserves(text, full, check_facts=False)):
        return False

    # A skipped opening can only be restored in front of an intact suffix.
    cursor, flags = ch.rec_blocks, ch._buf_v
    if rescue:
        if (len(skip) != 1 or skip[0][0] or not 0 < skip[0][1] < cursor
                or not any(flags[:skip[0][1]]) or not any(flags[skip[0][1]:cursor])):
            return False
        if lang in ("ja", "zh"):
            return len(b) > len(a) >= 2 and b.endswith(a)
        left, right = a.casefold().split(), b.casefold().split()
        return bool(left and len(right) > len(left) and right[-len(left):] == left)

    # A pause can split one word. Only repair that exact join, never the
    # surrounding words or an existing Latin identifier.
    edge = ch._sp_snap.get("pending_cut")
    if (skip or edge is None or not cursor < edge < len(flags)
            or not PIN_TEXT_TRUST <= score <= 1. or score <= prior
            or not 0 < split_at < i or not (flags[cursor-1] and flags[cursor])):
        return False
    first = text[:split_at].rstrip(" .?!。？！").casefold().split()
    rest = text[split_at:i].split()
    target = b.casefold().split()
    if len(first) < 3 or not rest:
        return False
    stub = first.pop()
    if (not stub.isalpha() or re.search("[a-z]", stub) or len(stub) > 4
            or target[:len(first)] != first):
        return False
    repair = target[len(first):]
    last = [word.casefold() for word in rest]
    if repair == last:
        return bool(re.fullmatch("[A-Z][a-zA-Z]+", rest[0]))
    if not repair or not repair[0].isalpha() or repair[0][0] != stub[0]:
        return False
    if len(repair) == len(last) and repair[1:] == last[1:]:
        return same_reading(rest[0], repair[0], lang)
    return repair[1:] == last and len(stub) < len(repair[0]) <= len(stub)+5

def _hybrid_spoken_edge(base, text, stable):
    """A bare word at a partial boundary may be incomplete. Do not revise known facts."""
    if (not base or not text or not stable or not text.startswith(stable)
            or any(c.isdigit() for c in base + text)
            or not _hybrid_preserves(base, text, prefix=True, check_facts=False)
            or _hybrid_negations(base) != _hybrid_negations(text)):
        return None
    old, new = MT._num_spans(base), MT._num_spans(text)
    if len(old) != 1 or len(new) != 1:
        return None
    i, end, _, a, _, _, spoken = old[0]
    j, stop, _, b, unit, label, said = new[0]
    # Only a physical measurement with the unit spoken in the stable part.
    # Exclude prices, deadlines, ranges, approximation and bare model IDs.
    if (not spoken or not said or not label or a == b
            or unit in _FACT_DUR_CLS or not any(k == unit for k, _ in MT._MEAS_CLASSES)
            or _fact_classify(base) != [('exact', a, '')]
            or _fact_classify(text) != [('exact', b, unit)]
            or _fact_classify(stable) != [('exact', b, unit)]
            or not stable[stop:].lstrip().startswith(label)
            or base[end:].strip(' .,!?。！？、…')):
        return None
    short, word = base[i:end].casefold(), text[j:stop].casefold()
    gap = len(word) - len(short)
    if (not short.isalpha() or not word.isalpha() or not 1 <= gap <= 4
            or not any(short == word[:k] + word[k + gap:] for k in range(2, len(short)-1))):
        return None
    before, after = _norm_cmp(base[:i]), _norm_cmp(text[:j])
    if (len(before) < 8 or before[-6:] != after[-6:]
            or _hybrid_prefix_score(before, after) < .98):
        return None
    return word

def _hybrid_confirm_edge(ch, turn, tap, pcm, chosen):
    """Check just the spoken number. Never import any other words from the stream."""
    witness = getattr(_audio_rs, 'hybrid_witness', None)
    cursor, half = ch.rec_blocks, 48  # 1.536 s on either side of the ordinary read
    # _finish_tail appends to rec_text, but must leave the turn and cursor intact.
    expected = turn.identity(ch)
    if (not witness or len(tap) != 1 or not tap[0][1] or turn.lo
            or turn.cursor * 512 != pcm.size or cursor < half
            or pcm.size - cursor * 512 <= max(half*512, ASR_CHUNK_S * SR)
            or ch.rec_text != chosen or turn.key != turn.identity(ch, prefix=turn.base)
            or not Channel._turn_language_matches(ch, turn.lang)
            or not getattr(ch, '_own', True) or ch.stop_evt.is_set()
            or getattr(ch, '_turn_gen', None) != getattr(ch, '_src_gen', None)
            or getattr(ch, '_diar_ambiguous_at', None) is not None
            or (getattr(ch, '_sp_snap', None) or {}).get('pending_cut') is not None
            or getattr(ch, '_extra_reads', 0) or overloaded() or not asr_on_card()
            or (getattr(ch, 'q', None) is not None and ch.q.qsize() > PARTIAL_MAX_Q)):
        return None
    text, score, _ = turn.result
    stable = tap[0][1]
    if not PIN_TEXT_TRUST <= score <= 1.:
        return None
    word = _hybrid_spoken_edge(turn.base, text, stable)
    if not word or not chosen.startswith(turn.base):
        return None
    current = MT._num_spans(chosen)
    if len(current) != 1 or current[0][1] > len(turn.base):
        return None
    i, j = current[0][:2]
    amended = chosen[:i] + word + chosen[j:]
    if (_fact_classify(amended) != _fact_classify(text)
            or current[0][5] != MT._num_spans(text)[0][5]
            or chosen[i:j] != turn.base[i:j]):
        return None
    snap = ch._sp_snap or {}
    spans = [v for v in snap.get('spans', ()) if v['b0'] < cursor+15 and v['b1'] > cursor-5]
    if (snap.get('nb') != turn.cursor or any(v['attr'] != 'self' for v in spans)
            or not any(v['b0'] <= cursor-5 and v['b1'] >= cursor+15 for v in spans)
            or not _hybrid_gap_clear(ch, (cursor*32-160, cursor*32+480), local_word=True)):
        return None
    ch._extra_reads = 1
    with capture_asr_tokens(True) as check:
        read = ch._asr_pin(pcm[(cursor-half)*512:(cursor+half)*512], turn.lang)
    if (not read or not read[0] or norm_lang(read[1]) != turn.lang
            or not PIN_TEXT_TRUST <= (read[2] or 0) <= 1. or len(check) != 1
            or ch.stop_evt.is_set() or expected != turn.identity(ch)
            or not text_lang_proof(read[0], turn.lang) or text_garbage(read[0])
            or _fact_classify(read[0]) != _fact_classify(text)):
        return None
    interval = witness(text, stable, read[0], word, (turn.cursor*32, cursor*32, half*32),
                       _hybrid_packet(tap), _hybrid_packet(check))
    if (interval and interval[0] >= cursor*32-160 and interval[1] <= cursor*32+480
            and _hybrid_gap_clear(ch, interval, local_word=True)):
        return amended
    return None

def _hybrid_packet(tap):
    tokens = tap[0][0]
    if not tokens or len(tokens) > 1024:
        return []
    return [(t.text, t.t0_ms, t.t1_ms, t.p) for t in tokens]

def _hybrid_overlap_end(ch, proof, text, full, lang, samples, anchors, ratio):
    """A completed sentence and an independent full read both end in the tail."""
    if (not anchors or ratio < .85 or anchors[0].a > 2 or anchors[0].b > 2
            or anchors[-1].size < 10 or lang != sess.staff_lang
            or not proof.short or not proof.whole or len(proof.short) != 1 or len(proof.whole) != 1
            or not proof.prefix.endswith((".", "。", "!", "！", "?", "？"))
            or not full.rstrip().endswith((".", "。", "!", "！", "?", "？"))
            or not text.startswith(proof.prefix) or re.search(r"\d", text+full)):
        return False
    base, target = _norm_cmp(proof.prefix), _norm_cmp(full)
    extra = _norm_cmp(text[len(proof.prefix):])
    last = anchors[-1]
    if (not 3 <= len(extra) <= 6 or not base.endswith(extra) or base.endswith(extra*2)
            or last.a+last.size != len(base) or last.b+last.size != len(target)
            or (len(anchors) < 2 and base != target)
            or _hybrid_negations(text) != _hybrid_negations(full)
            or not _hybrid_preserves(text, full) or not _hybrid_preserves(full, text)
            or _lost_sentence(text, full, anchors) or not _staff_source_ok(text, lang)):
        return False
    try:
        if not _audio_rs.hybrid_overlap(extra, full, samples*1000//SR, proof.tail_ms, proof.shared_ms,
                                        _hybrid_packet(proof.short), _hybrid_packet(proof.whole)):
            return False
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError, RuntimeError):
        return False
    end = ch.rec_blocks*32
    return _hybrid_gap_clear(ch, (end-proof.shared_ms, end))

def _hybrid_gap(streamed, reread, live_tokens, full_tokens, samples, channel=None):
    """Restore an evidenced omission only on the exact same PCM."""
    detect = getattr(_audio_rs, "hybrid_gap", None)
    text, lang, p = streamed
    full, other, score = reread
    if (not detect or lang != other or not text or not full or text == full
            or not PIN_TEXT_TRUST <= (p or 0) <= 1. or not .90 <= (score or 0) <= 1.
            or not live_tokens or not full_tokens or len(live_tokens) != 1 or len(full_tokens) != 1):
        return None
    edit = _hybrid_negative_edit(text, full, lang)
    if edit is None and len(_norm_cmp(text)) < len(_norm_cmp(full)) + 6:
        return None

    try:
        _, stable = live_tokens[0]
        args = (text, full, stable, int(samples * 1000 // SR),
                _hybrid_packet(live_tokens), _hybrid_packet(full_tokens))
        if edit is not None:
            # The normal gap rule refuses any disagreement on negation.
            # Only retain an existing stable stream on independent time evidence.
            proof = getattr(_audio_rs, "hybrid_protected", None)
            interval = proof(*args, edit) if proof else None
            if interval and (channel is None or _hybrid_gap_clear(channel, interval)):
                return streamed
            return None
        gap = detect(*args)
        if not gap:
            return None
        start, end, reading = gap
        if channel is not None and not _hybrid_gap_clear(channel, (start, end)):
            return None
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError, RuntimeError):
        return None
    # Neither an earlier correction nor an agreed fact may be lost.
    if (not reading or re.findall(r"\d+", full) != re.findall(r"\d+", text)
            or _hybrid_negations(full) != _hybrid_negations(text)
            or not _hybrid_preserves(full, text)):
        return None
    if reading == text:
        return streamed
    if (not text_lang_proof(reading, lang) or text_garbage(reading)
            or re.findall(r"\d+", full) != re.findall(r"\d+", reading)
            or _hybrid_negations(full) != _hybrid_negations(reading)
            or not _hybrid_preserves(full, reading) or not _hybrid_preserves(text, reading)):
        return None
    return reading, lang, min(p, score)

def _hybrid_word_conflict(streamed, reread, opening=""):
    """Keep a stronger full stream on a narrow, anchored substitution.

    Scores are utterance averages, not word probabilities. A small score
    difference alone is not evidence. Require either a clear confidence
    drop or a matching earlier decode through the disputed word.
    """
    text, lang, score = streamed
    full, other, confidence = reread
    if (lang != other or not text or not full or text == full
            or not (0 < (confidence or 0) < (score or 0) <= 1.)
            or score < PIN_TEXT_TRUST):
        return False
    weak = confidence < PIN_TEXT_TRUST and score - confidence >= .03
    if not weak and not opening:
        return False

    def words(line):
        return re.findall(r"\w+", line.casefold())

    old, new = words(text), words(full)
    left = 0
    while left < min(len(old), len(new)) and old[left] == new[left]:
        left += 1
    right = 0
    while (right < min(len(old), len(new)) - left
           and old[-1-right] == new[-1-right]):
        right += 1
    if not left or not right or left + right < 3:
        return False
    a, b = old[left:-right], new[left:-right]
    # No veto on an insertion, a recovered ending, numbers or a rewrite.
    if (len(a) != 1 or not 1 <= len(b) <= 3 or len(a[0]) < 4
            or not all(w.isalpha() for w in a+b)):
        return False
    if weak:
        return True
    # Require the following word as well: the last partial may be cut
    # inside a word, and a truncated hypothesis is not a second vote.
    return words(opening)[:left+2] == old[:left+2]

class _HybridTurn:
    """Speculative suffix. Only the regular path owns the recovery cursor."""
    IN_FLIGHT = object()

    def __init__(self, ch, engine, lo):
        self.engine = engine
        self.key = self.identity(ch)
        self.lang = ch.rec_lang
        self.base = ch.rec_text
        self.pause = None
        self.lo = self.cursor = lo
        self.blocks = ()  # identity snapshot for legacy list buffers
        self._stamped = None
        self.result = ("", 0., "")
        self.last_draft = ""
        self.handoff = None
        self.rechecked = False
        self.fact_conflict = False
        self.cost = self.seconds = 0.
        self.pool = self.pending = None
        self.background = (getattr(engine, "_preview_session", None) is not None
                           or getattr(engine, "preview_shared", False))

    @staticmethod
    def identity(ch, *, prefix=None):
        return (ch.utt_id, ch.rec_lang, ch.rec_blocks, ch.rec_text if prefix is None else prefix,
                getattr(ch, "_turn_blk_src", None), sess.staff_lang, sess.cust_lang,
                sess.epoch, sess.lang_rev)

    def _same_prefix(self, buf):
        if self._stamped is not None:
            source, mark = self._stamped
            return source is buf and source.stamp(self.cursor) == mark
        return not self.blocks or all(a is b for a, b in zip(self.blocks, buf))

    def _same_input(self, ch):
        return (self.engine is asr and self.key == self.identity(ch)
                and self.cursor <= len(ch.buf) <= ASR_WHOLE_S * SR / 512
                and not ch.vis_dead and ch.vis and not getattr(ch, "_skip_spans", None)
                and not ch.stop_evt.is_set() and self._same_prefix(ch.buf))

    def continuous(self, ch):
        return getattr(ch, "_own", True) and self._same_input(ch)

    def unread_before(self, ch, cut, detected):
        # A confirmed language change has already stopped the ownership
        # clock. Decode only the old audio before the split. Never admit the
        # preview here: its snapshot can include both languages.
        return (self.background and not self.lo and self.pause is None
                and getattr(sess, "mic_profile", None) == "dual_omni"
                and not sess.cust_lang and sess.lang_mode == "auto"
                and detected == sess.staff_lang and self.lang in SUPPORTED
                and ch.resolved == "client" and Channel._turn_language_matches(ch, self.lang)
                and 0 < ch.rec_blocks < cut <= self.cursor
                and (cut-ch.rec_blocks)*512 >= THIRD_TRUST_S*SR
                and not getattr(ch, "_aux_owned", False) and not getattr(ch, "_diar_gap", False)
                and not getattr(ch, "_cpu_restored", 0) and not overloaded()
                and self._same_input(ch))

    def hold_pause(self, ch):
        # Keep only the prefix already submitted. No new audio or drafts
        # cross the cut until the existing voice comparison confirms it.
        owner = getattr(ch, "resolved", None)
        if (not self.background or self.engine.device not in ("cuda", "vulkan")
                or getattr(ch, "brk_src", None) != "pause" or owner not in sess.voice
                or speaker is None or any(sess.voice[r]["emb"] is None for r in ("staff", "client"))
                or not self.cursor or ch.brk_i < self.cursor
                or len(ch.buf) - self.cursor > 50 or not self.continuous(ch)
                or getattr(ch, "diar_ov", 0.) >= DIAR_OVER_SHARE):
            return False
        point = (ch.brk_i, owner)
        if self.pause is not None and self.pause != point:
            return False
        self.pause = point
        return True

    def _take_pending(self, final=False):
        """Collect once on the channel thread. Only the final may wait."""
        update = self.pending
        if update is None or (not final and not update.done()):
            return True
        self.pending = None
        try:
            self.result, elapsed = update.result()
        except Exception as exc:
            dlg_log(f"hybrid worker fallback: {type(exc).__name__}")
            return False
        self.cost += elapsed
        if self.result is None:
            return False
        if not final and self.seconds >= 2 and self.cost > .75 * self.seconds:
            self.engine.preview_cooldown = time.monotonic() + 20.
            dlg_log("hybrid: slow preview, pausing for 20s")
            return False
        return True

    def advance(self, ch, final=False):
        n = len(ch.buf)
        if (self.pause is not None or getattr(ch, "brk_i", None) is not None
                or not self.continuous(ch)):
            return False
        if not self._take_pending(final):
            return False
        if self.pending is not None:
            return True  # collect the next batch from ch.buf, never queue futures
        count = n - self.cursor
        if not final and count < 10:
            return True
        start = self._stamped is None and not self.blocks
        initial_gpu = start and self.background
        if count > (250 if initial_gpu else 40 if self.engine.device == "cpu" else 100):
            return False   # never ask the stream to catch up a long queue
        pcm = _turn_pcm(ch.buf, self.cursor, n) if count else np.empty(0, "f")
        if pcm.size != count * 512:
            return False
        self.seconds += pcm.size / SR
        if hasattr(ch.buf, "stamp"):
            self._stamped = (ch.buf, ch.buf.stamp(n))
        else:
            self.blocks = tuple(ch.buf)
        self.cursor = n
        if not final and self.background:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(1, thread_name_prefix="asr-preview")
            self.pending = self.pool.submit(self.decode, pcm, start, False)
            return True
        self.result, elapsed = self.decode(pcm, start, final)
        self.cost += elapsed
        if self.result is None:
            return False
        if not final and self.engine.device == "cpu":
            # Account for bursty encoder updates over seconds, not one packet.
            if self.seconds >= 2. and self.cost > .75 * self.seconds:
                return False
        return True

    def decode(self, pcm, start, final):
        t = time.monotonic()
        result = self.engine.preview(self, pcm, self.lang, start=start, final=final)
        return result, time.monotonic() - t

    def candidate(self, ch, aud, final=False):
        text, score, stable = self.result
        if (not text or text_garbage(text) or not text_lang_proof(text, self.lang)
                or self.lang not in SUPPORTED
                or not ch._pin_agrees(aud, self.lang, score)):
            return None
        if final and self.engine.device == "cpu":
            # Native streaming ignores vocabulary. Use the normal tail reader
            # on uncertain results and amounts, never schedule a third pass.
            if (score < .93 or re.search(
                    r"\d|[〇零一二三四五六七八九十百千万億円]|рубл|йен|иен|тысяч|доллар|евро|[$¥€₽]",
                    text, re.I) or len(_norm_cmp(text)) < self.seconds):
                return None
        if self.lo == 0:
            # Full-turn replay already includes the initial pinned hypothesis.
            # Never concatenate it twice or silently drop the opening words.
            head, full = _norm_cmp(self.base), _norm_cmp(text)
            if not full.startswith(head[:min(4, len(head))]):
                return None
            if len(full) < len(head) * .8:
                # This snapshot passed script, language and opening checks,
                # but its successor is still decoding. Once per turn leave
                # the live tick due. No timer, queue, cursor change or wait.
                if (not final and not self.rechecked and self.pending is not None
                        and self.background and score >= PIN_TEXT_TRUST):
                    self.rechecked = True
                    return self.IN_FLIGHT
                return None
            if _hybrid_prefix_score(head, full[:len(head)]) < .65:
                return None
            if final and not _hybrid_preserves(self.base, text, prefix=True):
                self.fact_conflict = True
                return None
            return text, self.lang, score
        return _merge_chunk(self.base, text), self.lang, score

def _cpu_probe_owner(ch):
    """A successful alternate-language read can follow a split in this channel only."""
    if (isinstance(asr, NemotronASR) and cpu_product_mode() and asr.device == "cpu"
            and getattr(ch, "shared", False) and getattr(ch, "aux", None) is not None
            and ch._own and not ch._aux_owned and not ch.hidden and not ch.vis_dead
            and sess.lang_mode == "manual" and sess.staff_lang and sess.cust_lang
            and sess.staff_lang != sess.cust_lang and ch._owner_live()
            and ch.utt_id not in sess.dropped):
        return (sess.epoch, sess.lang_rev, sess.staff_lang, sess.cust_lang, sess.mic_profile)
    return None

def _cpu_stream_ok(ch):
    return (cpu_product_mode() and getattr(asr, "cpu_hybrid", False)
            and ch.shared and ch.aux is not None and ch.diar is None
            and ch._own and not ch._aux_owned and not ch.hidden and not ch.vis_dead
            and not ch._cpu_restored and not ch._skip_spans and ch.brk_i is None
            and sess.lang_mode == "manual" and sess.staff_lang and sess.cust_lang
            and sess.staff_lang != sess.cust_lang and ch._owner_live()
            and ch.utt_id not in sess.dropped)

def _cpu_close(ch, *, retry=False):
    turn = getattr(ch, "_cpu_stream", None)
    if turn is None:
        return
    ch._cpu_stream = None
    try:
        turn.close()
    except Exception as exc:
        dlg_log(f"cpu stream release: {type(exc).__name__}")
        retry = True
    if retry:
        turn.engine.cpu_preview_after = time.monotonic() + CM_OVERLOAD_COOL

def _cpu_stream_display(ch, turn, obs):
    # Open or extend a caption gated for this side. No draft MT,
    # speaker state, language votes, live_text or recovery cursor changes.
    if not obs or not PIN_TEXT_TRUST <= obs.score <= 1.:
        return
    if not turn.shown:
        if len(_norm_cmp(obs.stable)) < 3:
            return
        key = (ch.utt_id, sess.staff_lang, sess.cust_lang)
        Channel._cpu_publish_caption(ch, key, turn.side, obs.stable, obs.lang, obs.score)
        if ch._cpu_caption_role == turn.side:
            turn.shown = ch._cpu_caption_text
        return
    text = _merge_chunk(ch.rec_text, obs.stable) if turn.start else obs.stable
    text = strip_latin_intruders(text, (sess.staff_lang, sess.cust_lang))
    prev = _norm_cmp(turn.shown)
    line = _norm_cmp(text)
    if (not prev or len(line) < len(prev) + 2 or not line.startswith(prev)
            or not _hybrid_preserves(turn.shown, text, prefix=True)
            or text_garbage(text) or not text_lang_proof(text, turn.lang)
            or ch._text_authority(turn.side, text) != turn.side
            or (turn.side == "staff" and (sess.dialog_state != "open"
                                           or not _staff_source_ok(text, turn.lang)))):
        return
    turn.shown = text
    hub.broadcast(dict(type="partial", chan=turn.side, id=ch.utt_id, session=ch.epoch,
                       text=text, lang=turn.lang, lang_prob=obs.score))

def _cpu_stream_tick(ch, now):
    """Use only slack between ordinary reads. Never accumulate decoder jobs."""
    turn = getattr(ch, "_cpu_stream", None)
    pressure = getattr(asr, "cpu_pressure", None)
    busy = pressure is not None and (pressure.busy(now) or pressure.limit)
    if busy and turn is None:
        return
    # The ordinary cadence can be several seconds on a CPU. Start just
    # the first encoder step off that cadence, without publishing early.
    if (turn is None and sess.dialog_state == "wait_client"
            and not getattr(ch, "_cpu_warm_checked", False)
            and not getattr(ch, "_cpu_caption_attempt", False)
            and not getattr(ch, "_cpu_stream_attempt", False)
            and getattr(asr, "threads", 0) >= 5 and getattr(asr, "cpu_hybrid", False)
            and getattr(asr, "cpu_opening_stream", True)
            and now >= getattr(asr, "cpu_preview_after", 0.)
            and 1.08 * SR <= ch.voiced_n * 512 < max(MIN_FIRST_S, 1.65) * SR
            and 1.28 * SR <= ch.buf_n <= 2.24 * SR
            and not getattr(mt, "_cpu_requests", None) and not asr.lock.locked()
            and Channel._cpu_caption(ch, "client", warm=True)):
        turn = getattr(ch, "_cpu_stream", None)
    if turn is None and (getattr(ch, "_cpu_stream_attempt", False)
                         or now < getattr(asr, "cpu_preview_after", 0.)
                         or not (ch._cpu_caption_role or ch.vis and ch.rec_text
                                 or getattr(ch, "_cpu_deferred_side", None))):
        return
    if (not _cpu_stream_ok(ch)
            or turn and (turn.engine is not asr or turn.key != _HybridTurn.identity(ch))):
        _cpu_close(ch)
        return
    if turn:
        obs = turn.collect()
        if turn.slow or turn.failed:
            _cpu_close(ch, retry=True)
            # An unsupported stream may fail on its very first packet.
            # Reuse the existing bounded caption once if no speech was
            # published. A slow decoder gets no extra work.
            if (turn.failed and not turn.shown and turn.spent < .10
                    and turn.cursor - turn.start <= 4 * CpuStream.PACKET
                    and not ch._cpu_caption_role and not ch.rec_lang
                    and not mt_busy.is_set() and mtq.empty()):
                ch._cpu_caption_attempt = False
                ch._cpu_caption_after = 0.
                if not turn.warming:
                    Channel._cpu_caption(ch, turn.side)
            return
        if turn.warming:
            # Compute during pre-roll, but keep the original minimum
            # speech and fresh side checks before any UI event.
            if ch.voiced_n * 512 < max(MIN_FIRST_S, 1.65) * SR:
                obs = None
            elif ch._pair_side_witness()[0] == "staff":
                _cpu_close(ch)
                return
            else:
                turn.warming = False
                obs = turn.observation
        if obs:
            if not turn.continuous(ch.buf, _turn_pcm):
                _cpu_close(ch)
                return
            _cpu_stream_display(ch, turn, obs)
        if turn.pending is not None:
            return
        if turn.cursor - turn.start >= turn.limit:
            turn.close()  # retain only the bounded observation for the normal read
            return
    if (busy or mt_busy.is_set() or not mtq.empty() or getattr(mt, "_cpu_requests", None)
            or asr.lock.locked() or ch.q.qsize() > 1 or now - ch._tref > .20 or now - ch.last_voice > .15
            or ch._part_itv >= CPU_PARTIAL_MAX):
        return
    peer = None
    if turn is None:
        deferred = False
        if ch.rec_blocks:
            if not ch.vis or not ch.rec_text or not ch.rec_lang:
                return
            side = ch._col_of_lang(ch.rec_lang)
            shown = ch.rec_text
        elif ch._cpu_caption_role:
            side = ch._cpu_caption_role
            shown = getattr(ch, "_cpu_caption_text", "")
        else:
            # The MT worker may have finished since the one caption slot.
            # An old peak in queue age is not live load. Recheck both
            # physical evidence and live pressure before one short attempt.
            if (not ch._cpu_caption_ready() or ch.buf_n > 4.16 * SR
                    or now - _sat_t < .7 or now - ch._tref > .10 or ch.q.qsize()):
                return
            side = ch._cpu_deferred_side
            ch._cpu_deferred_side = None
            current, source = ch._cpu_side_evidence(turn=ch.turn, witness_only=True)
            if current != side or source not in ("pair", "stereo"):
                return
            # With only a customer reference the pair may still vote
            # customer during an unambiguous new arrival. Do not spend
            # a speculative pass on that disputed language. The ordinary
            # read will reassess the longer interval independently.
            if (side == "client" and source == "pair" and Channel._client_departure(
                    ch, getattr(ch, "turn_cap", None), ch._tref) in ("brief", "rise")):
                return
            shown, deferred = "", True
        if (not (shown or deferred) or side not in ("staff", "client")
                or side == "staff" and sess.dialog_state != "open"):
            return
        lang = sess.staff_lang if side == "staff" else sess.cust_lang
        if ch.rec_lang and lang != ch.rec_lang:
            return
        lo = max(0, ch.rec_blocks - int(ASR_CHUNK_OVERLAP_S * SR / 512))
        n = len(ch.buf)
        if not 1.28 * SR <= (n-lo) * 512 <= (4.16 if deferred else 3.84) * SR:
            return
        ch._cpu_stream_attempt = True
        raw = _turn_pcm(ch.buf, lo, n)
        if ch._is_quiet(raw):
            return
        selected = ch._asr_input(raw, n)
        if selected is not raw:
            peer = selected
        turn = ch._cpu_stream = CpuStream(asr, _HybridTurn.identity(ch), lang, side, lo, shown,
                                         deferred=deferred)
    if turn.submit(ch.buf, _turn_pcm, ch._asr_input, peer=peer) is False:
        _cpu_close(ch)

def _cpu_evidence(ch, pcm, start):
    turn = getattr(ch, "_cpu_stream", None)
    if turn is None:
        return None
    try:
        if (not turn.warming and turn.engine is asr and turn.key == _HybridTurn.identity(ch)
                and _cpu_stream_ok(ch)):
            turn.collect()
            return turn.matching(pcm, start)
    except Exception as exc:
        turn.failed = True
        dlg_log(f"cpu stream discarded: {type(exc).__name__}")
    finally:
        _cpu_close(ch, retry=turn.slow or turn.failed)
    return None

def _cpu_hybrid_choice(obs, ordinary, tokens, samples):
    # A draft never gets a vote on language, silence or speaker identity.
    text, lang, score = ordinary
    if (not obs or not text or lang != obs.lang or not tokens or len(tokens) != 1
            or not obs.tokens or len(obs.tokens) != 1 or not PIN_TEXT_TRUST <= obs.score <= 1.
            or not .90 <= (score or 0.) <= 1. or samples < obs.samples):
        return None
    try:
        detect = getattr(_audio_rs, "hybrid_prefix_gap", None)
        negative = _HYBRID_NEGATIVE.get(lang)
        if (not detect or not negative or text.startswith(obs.stable)
                or obs.tokens[0][1] != obs.stable):
            return None
        reading = detect(obs.text, obs.stable, text, obs.samples * 1000 // SR,
                         samples * 1000 // SR, _hybrid_packet(obs.tokens), _hybrid_packet(tokens))
        if (reading and negative.findall(text) == negative.findall(reading)
                and same_quantities(text, reading, lang)
                and _fact_classify(text) == _fact_classify(reading)
                and _hybrid_negations(text) == _hybrid_negations(reading)
                and _rt_rel_offsets(text) == _rt_rel_offsets(reading)
                and _hybrid_preserves(text, reading) and text_lang_proof(reading, lang)
                and not text_garbage(reading)
                and (lang != sess.staff_lang or _staff_source_ok(reading, lang))):
            return reading, lang, score
    except Exception as exc:
        dlg_log(f"cpu stream validation: {type(exc).__name__}")
    return None

def _end_preview(ch):
    _end_tiny(ch)
    _cpu_close(ch)
    turn = getattr(ch, "_hybrid", None)
    if turn is not None:
        ch._hybrid = None
        if turn.pool is not None:
            turn.pool.shutdown(wait=True, cancel_futures=True)
        turn.engine.cancel_preview(turn)

def _end_tiny(ch):
    turn = getattr(ch, "_tiny_preview", None)
    if turn is not None:
        ch._tiny_preview = None
        turn.close()

def _tiny_tick(ch):
    """Corrections are display-only. The final pass receives the original turn."""
    if getattr(ch, "_tiny_failed", False) or not ch._cpu_caption_ready():
        _end_tiny(ch)
        return
    key = _HybridTurn.identity(ch)
    turn = getattr(ch, "_tiny_preview", None)
    if turn and (turn.engine is not asr or turn.key != key or not turn.matches(ch.buf)):
        _end_tiny(ch)
        turn = None
    if not turn:
        turn = ch._tiny_preview = asr_tiny.TinyPreview(asr, key, (sess.staff_lang, sess.cust_lang))
    if turn.pair[1] and ch.buf_n >= 5 * SR and ch._tiny_handoff(turn):
        return
    result = turn.tick(ch.buf, _turn_pcm)
    if not result or not result[0] or not asr_tiny.WORD_MIN <= result[1] <= 1.:
        return
    if turn.key != _HybridTurn.identity(ch) or turn.engine is not asr:
        return
    side = "staff" if turn.code == sess.staff_lang else "client"
    if side == "staff" and sess.dialog_state != "open":
        return
    observed, source = ch._cpu_side_evidence(turn=ch.turn, witness_only=True)
    if observed and observed != side and source in ("pair", "stereo"):
        return
    ch._cpu_publish_caption((ch.utt_id, *turn.pair), side, result[0], turn.code, turn.language_score)

_ClockSample = namedtuple("_ClockSample", "uid turn start end key proof secs vector")

class Channel:
    ""

    diar = None
    aux = None

    _tw_open = None
    _tw = ()
    _tw_ref = ()
    _tw_lock = None
    _tw_floor = "ok"
    stereo = None
    ac = None
    dgate = None
    brk_src = "pause"
    brk_b0 = -1
    dsp_t = 0.0

    brk_i = None

    _hold_t0 = 0.0
    _stable_t = 0.0
    _partial_txt = ""
    _stage_t = None
    last_split = 0.0
    _aud_blocks = 0
    _draft_len = 0
    vis_chan = None
    buf_pre = 0
    dsp_rej = -1
    dsp_rej_t = 0.0
    hidden = False
    closed_id = None
    hidden_t = 0.0
    q = None
    dsp_cool_t = 0.0
    dsp_rej = -1

    diar_prev = None
    diar_ov = 0.0

    _own = True
    last_own = 0.0
    _tref = 0.0

    _asr_src = "a"
    _src_dir = None
    _src_dir_t = 0.0
    _src_sw_t = 0.0
    _src_t = 0.0
    _src_pend = None
    _src_pend_t = 0.0
    _src_pend_c = 0.0
    _turn_src = None
    _turn_coord = False
    _qp_n = 0
    _qa_n = 0
    _qp_s = 0
    _qa_s = 0

    def __init__(self, role: str, device, aux_device=None):
        self.role = role
        self.shared = (role == "shared")
        self.device = device
        vad_file = model_trust.models().verify("silero", ROOT / CFG["models"]["vad"])
        self.vad = SileroVAD(str(vad_file))

        self.q: queue.Queue = _SideQueue()

        self._qlock = threading.Lock()
        self.stop_evt = threading.Event()

        # (audit: «Warm engines before capture, initialize metadata before

        self.aux = None

        self.aux_device = None
        self.acap = self.akey = None
        self.astats = ChannelStats()
        self._pq: deque = deque(maxlen=int(LEVEL_WIN_S * SR / 512))
        self._aq: deque = deque(maxlen=int(LEVEL_WIN_S * SR / 512))
        self._alock = threading.Lock()
        self._bal = 0.0
        self._bal_n = 0

        self._apcm: deque = deque(maxlen=int(AUX_WIN_S * SR / 512))
        self._aseq = 0

        self._ppcm: deque = deque(maxlen=int(AUX_WIN_S * SR / 512))
        self._capture_gaps = {s: deque(maxlen=32) for s in ("a", "b")}
        self._live_clock = False
        self._pseq = 0
        self._src_a_floor = -1
        self._asr_src = "a"
        self._src_dir = None
        self._src_dir_t = 0.0
        self._src_sw_t = 0.0
        self._src_t = 0.0
        self._src_pend = None
        self._src_pend_t = 0.0
        self._src_pend_c = 0.0
        self._src_rec: deque = deque(maxlen=16)
        self._turn_src = None
        self._turn_coord = False

        self._blk_src = "a"
        self._blk_gen = 0
        self._src_gen = 0
        self._turn_blk_src = "a"
        self._turn_gen = 0

        self._src_n = 0
        self._src_act_s = 0.0
        self._src_blocks = {"a": 0, "b": 0}

        self._qp_n = 0
        self._qa_n = 0
        self._qp_s = 0
        self._qa_s = 0
        self._aux_scan_seq = -1
        self._aux_asr_done: set = set()

        self._aux_cur = 0

        self._aux_seen = 0
        self._aux_runq = 0
        self._aux_floor = AUX_FLOOR_DB
        self._aux_ctx: list = []
        self._aux_part = 0
        self._aux_owned = False
        self._aux_turn = 0
        self._claims: deque = deque(maxlen=32)
        self._side_last = (None, 0.0, None)
        self._side_prov = "none"

        self._side_obs: dict = {}

        self.thread = threading.Thread(target=self.run, daemon=True,
                                       name=f"chan-{role}")

        self.speaking = False
        self.buf = _turn_buffer()
        self.buf_n = 0

        self._buf_t: list = []
        self._buf_v = bytearray()  # VAD decisions, same indices as buf and _buf_t

        # QWEN_TASK_03 P1.2)
        self._cap_put_n = 0
        self._gap_n = 0
        self._gap_dropped_n = 0
        self._q_age_max = 0.0
        self._cap_gap = None

        self.hist: deque = deque(maxlen=LEADIN_BLOCKS + 8)
        self.voiced_n = 0
        self.turn = 0
        self.turn_start = 0.0

        self._cap_seq = 0
        self._cap_t0 = 0.0
        self.turn_cap = 0.0
        self.last_voice = 0.0
        self.last_own = 0.0
        self._own = True
        self._tref = 0.0

        self._tw_open = {}
        self._tw = deque(maxlen=TW_KEEP)
        self._tw_ref = deque(maxlen=TW_REF_MAX)
        self._tw_lock = threading.Lock()
        self._tw_floor = "ok"

        self.spans = []
        self._sp_open = None
        self._sp_paused = False
        self._sp_same_ev = False
        self._own_b = -1
        self._pend_b = -1
        self._sil_n = 0
        self._sp_snap = None
        self._sp_last_info = None
        self._split_hold = None
        self._bind_cand = None
        self.last_partial = 0.0
        self._part_itv = CPU_PART_BASE
        self.last_draft = 0.0
        self._draft_len = 0

        self.done_text = ""
        self.done_blocks = 0
        self.seg_items: list = []
        self._quiet = 0.0

        self.last_split = 0.0
        self._aud_blocks = 0

        self.live_probe = False

        self.probed = False
        self.probe_t = 0.0

        self.rec_blocks = 0
        self.rec_text = ""
        self.rec_lang = None

        self._lang_hyp = False
        self._lang_recheck_done = False
        self.sent_chain = 0

        self.split_prev: tuple | None = None
        self._last_entry: dict | None = None
        self.utt_id = None
        self.last_role = "client"

        self.vis = False
        self.vis_dead = False
        self.shown = False
        self.pend = None
        self.gate_t = 0.0
        self.vis_sims = None
        self.vis_sims_max = {}
        self.vis_e_n = -1

        self.vc_key = None
        self.vc_emb = None
        self.vc_state = "none"       # none | ready | empty | error
        self.vc_sims = None
        self.vc_gen = None
        self.vc_t = 0.0
        self.vc_cost = 0.0
        self.vc_slots: dict = {}
        self.vc_epoch = 0
        self.vc_noref = None
        self.vc_model = None

        self.vis_max_gen = None
        self.vis_max_utt = None
        self.vis_max_t = 0.0

        self.trust_d = 0.0
        self.trust_n = 0
        self.trust_t = 0.0
        self.trust_stall_t = 0.0
        self.trust_last = 0.0
        self.trust_last_raw = 0.0

        self.owner_t = 0.0
        self.orphan_n = 0
        self.orphan_i = -1
        self.orphan_best = 0.0

        self.cand_role = None
        self.cand_t = 0.0

        self.brk_i = None

        self._own_done = deque(maxlen=6)
        self._hold_t0 = 0.0
        self._stage_t = {}
        self._partial_txt = ""
        self._stable_t = 0.0
        self.brk_v = 0
        self.brk_src = "pause"
        self._src_rows = []
        self._src_wait_q = -1.0
        self._src_wait_t = 0.0
        self.ssp_cool_t = 0.0
        self._aux_res = []
        self._aux_release_ok = False
        self.brk_b0 = -1

        self.dsp_t = 0.0
        self.dsp_cool_t = 0.0
        self.dsp_rej = -1
        self.dsp_rej_t = 0.0
        self.buf_pre = 0
        self.vis_chan = None

        self.diar = None

        self._diar_cool = 0.0
        self._gov_strikes = 0
        self._gov_log_t = 0.0
        self._cost_sum = 0.0
        self._cost_n = 0
        self._cost_t = time.monotonic()
        self._diar_cost = 0.0

        self._w = {"diar": 0.0, "lock": 0.0, "asr": 0.0, "warm": 0.0}
        self._wn = {"diar": 0, "lock": 0}
        self._asr_mark = _ASR_COST
        self._lock_stretch = 1.0
        self._lock_cool = 0.0
        self._lock_cost = 0.0
        self._lock_calls = 0
        self._step_cost = 0.0
        self.bus = v2core.SpeakerBus()
        self.stats = ChannelStats()

        self.dgate = None
        self._dbuf = np.zeros(0, dtype=np.float32)
        den = str(CFG.get("mics", {}).get("denoise", "off")).lower()
        if den in ("light", "strong"):
            self.dgate = SpectralGate(SR, 0.7 if den == "light" else 1.4)
            dlg_log(f"преп-фильтр шума: {den} (вход канала {role})")

        want, why = _diar_plan()

        # all — the mode, not NO_DIAR (a shared global must not be mutated
        # for the sake of a live session)
        if DIAR_DIR.is_dir() and not NO_DIAR and not cpu_product_mode():
            try:
                mode = _diar_mode(want == "cpu")
                model_trust.models().verify("diar", DIAR_DIR, directory=True)
                d = DiarEngine(str(DIAR_DIR), threads=DIAR_THREADS,
                               streaming_mode=mode, log_fn=dlg_log,
                               prefer_gpu=want == "gpu", keep_history=False)
                if d.available:
                    self.diar = d
                    if mode != DIAR_MODE:

                        dlg_log(f"diar: на ядрах режим {mode} вместо "
                                f"{DIAR_MODE} — дешевле процессору")
                    if want == "cpu" and diar_gpu:
                        dlg_log(f"diar: карту просили, а считаем на ядрах — "
                                f"{why or 'движок сам выбрал ядра'} (на карте "
                                "блок стоит вдвое дороже)")
                    elif want == "gpu" and d.device != "gpu":
                        dlg_log("diar: карту просили, но вероятности диара на "
                                "карте не совпали с процессорными — движок "
                                "остался на процессоре")
            except Exception as e:
                global diar_note
                diar_note = str(e)
                dlg_log(f"diar engine failed on {role}-mic: {e}")
        self.drows: list[np.ndarray] = []
        self.turn_d0 = 0           # first row of current speech, possibly pending
        self._diar_n = None        # bound the head after a split
        self._diar_gap = False
        self.last_sc_t = 0.0
        self.last_sc = (0.0, 0.0)
        self.last_lang: str | None = None
        self.last_prob = 0.0
        self.enroll_shown = {"staff": -1, "client": -1}

        self._pend_voice = None

        # (audit: «start both subscriptions against a shared

        same = (aux_device is not None
                and resolve_index(aux_device) == resolve_index(device))
        gate = None
        if aux_device is not None and not same:
            gate = CaptureGate(2)

        self.reg_key = "shared" if self.shared else (role or "staff")
        self.epoch = sess.epoch
        sess.channels[self.reg_key] = self
        self.cap, self.key = subscribe(device, self.on_audio,
                                       "staff" if self.shared else role,
                                       gate=gate)
        if self.cap.error:
            notice("mic_busy", e=self.cap.error)
        if aux_device is not None:
            try:
                self._open_aux(aux_device, gate)
                if gate is not None:
                    gate.open()
                    deadline = time.monotonic() + 4.
                    for cap in (self.cap, self.acap):
                        ready = getattr(cap, "started_audio", None)
                        if ready is not None and not hasattr(cap, "eof"):
                            if not ready.wait(max(0., deadline - time.monotonic())):
                                raise RuntimeError(f"No audio from input {cap.device}")
                            if cap.error:
                                raise RuntimeError(str(cap.error))
            except Exception as e:
                release(getattr(self, "acap", None), getattr(self, "akey", None))

                # «Channel construction tolerates missing auxiliary input»).

                dlg_log(f"второй микрофон не открылся — dual-сессия не "
                        f"начинается: {e}")
                try:
                    release(self.cap, self.key)
                except Exception:               # noqa: BLE001
                    pass
                self.cap = None

                if sess.channels.get(self.reg_key) is self:
                    sess.channels.pop(self.reg_key, None)
                raise
        self._stereo_set(sess.mic_profile)
        self.thread.start()

    def _open_aux(self, aux_device, gate):
        ""
        self.acap, self.akey = subscribe(aux_device, self._on_aux,
                                         "client", gate=gate)
        if self.acap.error:
            raise RuntimeError(str(self.acap.error))
        self.aux_device = aux_device
        self.aux = self.acap

    def _ac_t(self, side: str, t_cap: float, n: int) -> float:
        ""
        key = "_ac_t_" + str(side)
        st = getattr(self, key, None)
        step = float(n) / SR
        if st is None:
            st = (float(t_cap), 0.0)
        anchor, cnt = st
        implied = anchor + cnt / SR
        arrive = float(t_cap)
        if (arrive - implied) > 3.0 * step:
            cnt = (arrive - anchor) * SR
        elif (implied - arrive) > AC_LEAD_CAP_S:
            cnt = (arrive + AC_LEAD_CAP_S - anchor) * SR
        t = anchor + cnt / SR
        setattr(self, key, (anchor, cnt + float(n)))
        return t

    def _capture_time(self, side, block, timing):
        self._live_clock = True
        t = timing.end
        if timing.gap:
            with self._alock:
                (self._ppcm if side == "a" else self._apcm).clear()
                (self._pq if side == "a" else self._aq).clear()
            if side == getattr(self, "_asr_src", "a"):
                self._capture_gaps[side].append((t, timing.gap, self._src_gen))
        ac = getattr(self, "ac", None)
        if ac is not None:
            hw = round((t - len(block) / SR) * 1e9) if timing.adc else None
            try:
                if ac.add_live(side, t, block, t_hw=hw, discontinuity=bool(timing.gap)):
                    return ac.aligned_end(side, t)
            except Exception:
                # Failure of the optional pair estimator must not stop ASR.
                self.ac = None
        return t

    @timed_input
    def on_audio(self, block: np.ndarray, t_cap: float = None, *, timing=None):

        t_cap = time.monotonic() if t_cap is None else float(t_cap)
        if timing is not None:
            t_cap = self._capture_time("a", block, timing)
        dual = getattr(self, "aux", None) is not None
        db = _rms_db(block)

        self.stats.feed(block)
        self._pq.append((t_cap, db))
        if getattr(self, "stereo", None) is not None:
            self.stereo.feed_main(t_cap, block)

        if dual and getattr(self, "_asr_src", "a") != "a":
            ring = getattr(self, "_ppcm", None)
            if ring is None:

                self._cap_put(t_cap, block, "a",
                              gen=int(getattr(self, "_src_gen", 0)))
                self._qp_n = int(getattr(self, "_qp_n", 0)) + 1
                self._qp_s = int(getattr(self, "_qp_s", 0)) + len(block)
            else:
                with self._alock:
                    self._pseq = int(getattr(self, "_pseq", 0)) + 1
                    ring.append((self._pseq, t_cap, block, db))

        else:
            if dual and timing is not None:
                with self._alock:
                    self._pseq += 1
                    self._ppcm.append((self._pseq, t_cap, block, db))

            self._cap_put(t_cap, block, "a",
                          gen=int(getattr(self, "_src_gen", 0)))
            self._qp_n = int(getattr(self, "_qp_n", 0)) + 1
            self._qp_s = int(getattr(self, "_qp_s", 0)) + len(block)

        if getattr(self, "aux", None) is not None:
            self._tw_add("p", t_cap, db)

        ac = getattr(self, "ac", None)
        if ac is not None:
            try:

                if timing is None:
                    ac.add("a", self._ac_t("a", t_cap, len(block)), block)
            except Exception:

                self.ac = None

    @timed_input
    def _on_aux(self, block: np.ndarray, *, timing=None):
        ""
        try:
            t_cap = (time.monotonic() if timing is None else
                     self._capture_time("b", block, timing))
            with self._alock:

                db = _rms_db(block)
                self._aq.append((t_cap, db))
                self._tw_add("a", t_cap, db)
                self.astats.feed(block)

                self._aseq += 1
                self._apcm.append((self._aseq, t_cap, block, db))

                if getattr(self, "_asr_src", "a") == "b":

                    self._cap_put(t_cap, block, "b",
                                  gen=int(getattr(self, "_src_gen", 0)))
                    self._qa_n = int(getattr(self, "_qa_n", 0)) + 1
                    self._qa_s = int(getattr(self, "_qa_s", 0)) + len(block)

                    if int(getattr(self, "_aux_seen", 0)) < self._aseq:
                        self._aux_seen = self._aseq
                    if int(getattr(self, "_aux_cur", 0)) < self._aseq + 1:
                        self._aux_cur = self._aseq + 1
            if self.stereo is not None:

                self.stereo.feed_aux(t_cap, block)

            ac = getattr(self, "ac", None)
            if ac is not None:
                try:
                    if timing is None:
                        ac.add("b", self._ac_t("b", t_cap, len(block)), block)
                except Exception:

                    self.ac = None

        except Exception:
            if timing is not None:
                raise
            pass

    @staticmethod
    def _aux_noise_end(run, gate):
        """A weak, steady floor or isolated pulses after sustained louder speech.
        Keep all blocks through the decision, including quiet final consonants.
        This is an endpoint only, never a new threshold for the next utterance.
        """
        # 20 x 32 ms. Check once per four blocks, not on every capture.
        if len(run) < 20 + max(8, AUX_SEG_MIN) or len(run) % 4:
            return False
        tail = [r[3] for r in run[-20:]]
        peak = max(tail)
        if peak > -32.:
            return False
        # Do not bridge missing audio or split modulated low-level speech.
        if run[-1][0] - run[-20][0] != 19:
            return False
        if peak - min(tail) > 3.:
            if sum(db >= gate for db in tail) > 6:
                return False
            if any(a >= gate and b >= gate for a,b in zip(tail,tail[1:])):
                return False
        # A click or a single loud syllable cannot establish the reference.
        floor = max(gate, peak + 14.)
        return sum(r[3] >= floor for r in run[-68:-20]) >= max(8, AUX_SEG_MIN)

    @staticmethod
    def _aux_noise_only(run, gate):
        """One second of weak isolated pulses on an otherwise steady floor.
        Never discard a run containing consecutive speech or a stronger onset.
        """
        if len(run) != 32 or run[-1][0] - run[0][0] != 31:
            return False
        dbs = [r[3] for r in run]
        if max(dbs) > -32. or any(a >= gate and b >= gate
                                   for a,b in zip(dbs,dbs[1:])):
            return False
        peaks = [db for db in dbs if db >= gate]
        lows = [db for db in dbs if db < gate]
        return (5 <= len(peaks) <= 10 and max(peaks)-min(peaks) < 3.
                and max(lows)-min(lows) < 3. and min(peaks)-max(lows) >= 8.)

    def _aux_scan(self, ring):
        ""
        items = list(ring)
        if not items:
            return None
        floor = float(getattr(self, "_aux_floor", AUX_FLOOR_DB))
        if abs(floor - AUX_FLOOR_DB) < 1e-9:

            nd = getattr(getattr(self, "astats", None), "noise_db", None)
            if nd is not None and nd > -100.0:
                floor = max(AUX_FLOOR_MIN_DB, min(-40.0, float(nd)))
        isolated = (getattr(sess, "mic_profile", None) == "dual_cardioid"
                    and (not getattr(self, "speaking", False)
                         or getattr(self, "_aux_owned", False)))

        cap = max(1, int(AUX_SEG_MAX_S * SR / 512))
        seen = int(getattr(self, "_aux_seen", 0))
        cur = int(getattr(self, "_aux_cur", 0))
        run_q = int(getattr(self, "_aux_runq", 0))
        ctx = getattr(self, "_aux_ctx", None)
        native = getattr(_audio_rs, "AuxRun", None)
        if (native is not None and (not ctx or isinstance(ctx, native))
                and type(items[-1]) is tuple and len(items[-1]) == 4
                and 0 <= AUX_CTX_OVER < cap and AUX_SEG_MIN > 0 and AUX_PART_MIN > 0):
            # Only inspect unseen rows. The run itself holds the original tuples,
            # so replacing _aux_ctx on stop, consume or source switch resets it.
            run = ctx if isinstance(ctx, native) else native()
            state = (cur, seen, floor, run_q, int(getattr(self, "_aux_part", 0)))
            limits = (AUX_SEG_MIN, cap, AUX_BRIDGE_Q, AUX_HANG_Q, round(.45*SR/512),
                      AUX_CTX_OVER, AUX_PART_MIN, AUX_GAP_S, AUX_FLOOR_MIN_DB,
                      AUX_SEG_REL_DB, AUX_NOISE_CEIL_DB)
            try:
                result = run.scan(items, state, limits, isolated)
            except (TypeError, ValueError, OverflowError):
                # Legacy or mixed capture rows. Native validation precedes mutation.
                result = None
            if result is not None:
                (ncur, nseen, nf, nq, npart), segment = result
                self._aux_cur = max(ncur, getattr(self, "_aux_cur", 0))
                self._aux_seen = max(nseen, getattr(self, "_aux_seen", 0))
                if items[-1][0] > seen and items[-1][0] >= cur:
                    self._aux_floor = nf
                self._aux_ctx, self._aux_runq, self._aux_part = run, nq, npart
                return segment

        nrm = []
        for it in items:
            if len(it) == 4:
                nrm.append(it)
            else:

                _s, _b = it
                nrm.append((_s, time.monotonic(), _b, _rms_db(_b)))

        if seen <= 0 and nrm:
            seen = nrm[0][0] - 1
        new = [x for x in nrm if x[0] > seen]
        gate = max(AUX_FLOOR_MIN_DB, floor + AUX_SEG_REL_DB)
        if cur <= 0 and nrm:
            cur = nrm[0][0]

        run = list(ctx or ())

        def _voiced(rlist):
            return sum(1 for r in rlist if r[3] >= gate)

        for seq, t, blk, db in new:
            if seq < cur:
                continue
            if run and (t - run[-1][1]) > AUX_GAP_S:

                if _voiced(run) >= AUX_SEG_MIN:
                    _last = run[-1]
                    self._aux_cur = max(getattr(self, "_aux_cur", 0), _last[0] + 1)
                    self._aux_seen = max(getattr(self, "_aux_seen", 0), _last[0])
                    self._aux_ctx = []
                    self._aux_runq = 0
                    self._aux_part = 0
                    return {"kind": "final", "seq0": run[0][0],
                            "seq1": _last[0], "t0": run[0][1],
                            "t1": _last[1], "blocks": [r[2] for r in run]}
                run = []
                run_q = 0
            # Update the noise estimate only as far as we actually read.
            # A batch may contain more speech beyond the first endpoint.
            # A quiet close microphone can stay below the old noise ceiling
            # for the entire utterance. Do not train the floor on syllables.
            varying = False
            if isolated and len(run) >= max(8, AUX_SEG_MIN):
                recent = [r[3] for r in run[-24:]]
                varying = max(recent) - min(recent) >= 6.
            if db < floor + 1.0:
                floor += 0.02 * (db - floor)
            elif not varying and floor + AUX_SEG_REL_DB < db < AUX_NOISE_CEIL_DB:
                floor += 0.005 * (db - floor)
            floor = max(AUX_FLOOR_MIN_DB, floor)
            self._aux_floor = floor
            gate = max(AUX_FLOOR_MIN_DB, floor + AUX_SEG_REL_DB)
            hold = False
            if isolated and len(run) >= 20 and gate <= -43.:
                onset = [r[3] for r in run[:20]]
                hold = max(onset) - min(onset) >= 8.
            if db >= (gate - 2. if hold else gate):
                run.append((seq, t, blk, db))
                run_q = 0
                if len(run) >= cap:

                    tail = run[cap - AUX_CTX_OVER:cap] if AUX_CTX_OVER > 0 \
                        else []
                    self._aux_cur = max(getattr(self, "_aux_cur", 0), run[cap - 1][0] + 1)
                    self._aux_seen = max(getattr(self, "_aux_seen", 0), run[cap - 1][0])
                    self._aux_ctx = tail
                    self._aux_runq = 0
                    self._aux_part = 0
                    return {"kind": "final", "seq0": run[0][0],
                            "seq1": run[cap - 1][0],
                            "t0": run[0][1], "t1": run[cap - 1][1],
                            "blocks": [r[2] for r in run[:cap]]}
            else:
                if not run:
                    cur = seq + 1
                    continue
                run_q += 1
                end_q = max(AUX_HANG_Q, round(.45*SR/512)) if hold else AUX_HANG_Q
                if run_q <= AUX_BRIDGE_Q or (hold and run_q < end_q):
                    run.append((seq, t, blk, db))
                elif run_q >= end_q:
                    if hold and end_q > AUX_BRIDGE_Q + 1:
                        # Keep the full internal dip but exclude the extra
                        # wait for the next syllable from the published end.
                        run = run[:-(end_q - 1 - AUX_BRIDGE_Q)]
                    if _voiced(run) >= AUX_SEG_MIN:
                        self._aux_cur = max(getattr(self, "_aux_cur", 0), run[-1][0] + 1)
                        self._aux_seen = max(getattr(self, "_aux_seen", 0), run[-1][0])
                        self._aux_ctx = []
                        self._aux_runq = 0
                        self._aux_part = 0
                        return {"kind": "final", "seq0": run[0][0],
                                "seq1": run[-1][0], "t0": run[0][1],
                                "t1": run[-1][1], "blocks": [r[2] for r in run]}
                    run = []
                    run_q = 0
                    cur = seq + 1
            if Channel._aux_noise_only(run, gate):
                # Retain a quarter second of lead-in for a real quiet answer.
                run = run[-8:]
                cur = run[0][0]
                self._aux_part = 0
            if run and run[-1][0] == seq and Channel._aux_noise_end(run, gate):
                self._aux_cur = max(cur, seq + 1)
                self._aux_seen = seq
                self._aux_ctx = []
                self._aux_runq = self._aux_part = 0
                return {"kind": "final", "seq0": run[0][0], "seq1": seq,
                        "t0": run[0][1], "t1": t, "blocks": [r[2] for r in run]}

        self._aux_cur = max(getattr(self, "_aux_cur", 0), cur)
        self._aux_seen = max(getattr(self, "_aux_seen", 0), seen, new[-1][0] if new else 0)
        self._aux_ctx = run
        self._aux_runq = run_q
        vo = _voiced(run)
        prev = int(getattr(self, "_aux_part", 0))
        if vo >= AUX_SEG_MIN and vo - prev >= AUX_PART_MIN:
            self._aux_part = vo
            return {"kind": "partial", "seq0": run[0][0],
                    "seq1": run[-1][0], "t0": run[0][1], "t1": run[-1][1],
                    "blocks": [r[2] for r in run]}
        return None

    def _aux_rings_clear(self) -> None:
        for _dq in (getattr(self, "_apcm", None),
                    getattr(self, "_ppcm", None),
                    getattr(self, "_pq", None),
                    getattr(self, "_aq", None)):
            if _dq is not None:
                _dq.clear()

        self._aux_cur = 0
        self._aux_ctx = []
        self._aux_part = 0
        self._aux_preview_key = None

        self._aux_seen = 0
        self._aux_runq = 0
        self._aux_owned = False
        self._aux_turn = 0
        self._aux_partial_seq0 = None

    def _claim(self, t0: float, t1: float, src: str) -> int:
        ""
        if not (float(t1) > float(t0)):
            return 0
        cl = getattr(self, "_claims", None)
        if cl is None:
            cl = self._claims = deque(maxlen=32)
        self._claim_rid_n = int(getattr(self, "_claim_rid_n", 0)) + 1
        rid = self._claim_rid_n
        cl.append((float(t0), float(t1), src, rid))
        return rid

    def _claims_release(self, t0: float, t1: float, src: str) -> bool:
        ""
        return self._claims_release_where(
            lambda c: c[2] == src and abs(c[0] - float(t0)) < 1e-6
            and abs(c[1] - float(t1)) < 1e-6)

    def _claims_release_rid(self, rid: int) -> bool:
        ""
        if not rid:
            return False
        return self._claims_release_where(lambda c: c[3] == int(rid))

    @staticmethod
    def _claim_row(c):
        ""
        return (float(c[0]), float(c[1]), str(c[2]),
                int(c[3]) if len(c) > 3 else 0)

    def _claims_release_where(self, pred) -> bool:
        cl = getattr(self, "_claims", None)
        if not cl:
            return False
        for i in range(len(cl) - 1, -1, -1):
            if pred(self._claim_row(cl[i])):
                del cl[i]
                return True
        return False

    def _covered(self, t0: float, t1: float, leak: bool = False) -> bool:
        ""
        cl = getattr(self, "_claims", None)
        if not cl:
            return False
        span = max(0.05, float(t1) - float(t0))
        for c0, c1, _src, _rid in (self._claim_row(c) for c in cl):
            real = min(float(t1), c1) - max(float(t0), c0)
            if real >= AUX_CLAIM_FRAC * span:
                return True
            pad = min(float(t1), c1 + AUX_CLAIM_PAD_S) \
                - max(float(t0), c0 - AUX_CLAIM_PAD_S)
            if pad >= AUX_CLAIM_FRAC * span and leak:
                return True
        return False

    def _free_parts(self, t0: float, t1: float, pad: float | None = None):
        ""
        pad = AUX_CLAIM_PAD_S if pad is None else float(pad)
        lo, hi = float(t0), float(t1)
        if not (hi > lo):
            return []
        busy = []
        for c0, c1, _src, _rid in (self._claim_row(c)
                                   for c in (getattr(self, "_claims", None) or [])):
            a, b = c0 - pad, c1 + pad
            if b > lo and a < hi:
                busy.append((max(lo, a), min(hi, b)))
        if not busy:
            return [(lo, hi)]
        busy.sort()
        free, cur = [], lo
        for a, b in busy:
            if a > cur:
                free.append((cur, a))
            cur = max(cur, b)
        if cur < hi:
            free.append((cur, hi))
        return [(a, b) for a, b in free if b - a >= 0.05]

    def _aux_tail_after_claims(self, seg):
        ""
        ring = getattr(self, "_apcm", None)
        cl = [c for c in (self._claim_row(x)
                          for x in (getattr(self, "_claims", None) or []))
              if c[2] != "aux"
              and float(c[1]) > float(seg["t0"])
              and float(c[0]) < float(seg["t1"])]
        if not cl or not ring:
            return None
        parts = self._free_parts(float(seg["t0"]), float(seg["t1"]))
        runs = []
        for a, b in parts:
            keep = [r for r in ring
                    if len(r) >= 4 and int(seg["seq0"]) <= int(r[0]) <= int(seg["seq1"])
                    and float(r[1]) >= a and float(r[1]) < b]
            if len(keep) >= AUX_SEG_MIN:
                runs.append(keep)
        if not runs:
            return None
        keep = max(runs, key=lambda r: (r[-1][1] - r[0][1], len(r)))
        return {"kind": seg["kind"], "seq0": int(keep[0][0]),
                "seq1": int(keep[-1][0]), "t0": float(keep[0][1]),
                "t1": float(keep[-1][1]), "blocks": [r[2] for r in keep]}

    def _arbiter_aux(self, iv0: float, iv1: float):
        ""
        lo, hi = float(iv0), float(iv1)
        if not (hi > lo):
            return None, []
        try:
            with sess.lock:
                src = list(sess.entries)
        except Exception:                       # noqa: BLE001
            return None, []

        for e in reversed(src):
            if e.get("src") != "aux":
                continue
            if e.get("rev_dead") or str(e.get("id")) in sess.dropped:
                continue
            iv = e.get("interval")
            if not (isinstance(iv, (tuple, list)) and len(iv) == 2):
                continue
            a, b = float(iv[0]), float(iv[1])
            if not (b > a) or b <= lo or a >= hi:
                continue

            if (min(hi, b) - max(lo, a)) < AUX_CLAIM_FRAC * (b - a) - 1e-9:
                continue
            free = []
            if a < lo - AUX_KEEP_FREE_S:
                free.append((a, lo))
            if b > hi + AUX_KEEP_FREE_S:
                free.append((hi, b))
            return e, free
        return None, []

    def _arbiter_union(self, a: float, b: float, skip_id) -> list:
        ""
        try:
            with sess.lock:
                src = list(sess.entries)
        except Exception:                       # noqa: BLE001
            return []
        seg = []
        for e in src:
            if e.get("src") == "aux" or str(e.get("id")) == str(skip_id):
                continue
            if e.get("rev_dead") or str(e.get("id")) in sess.dropped:
                continue
            iv = e.get("interval")
            if not (isinstance(iv, (tuple, list)) and len(iv) == 2):
                continue
            try:
                x, y = float(iv[0]), float(iv[1])
            except (TypeError, ValueError):
                continue
            lo, hi = max(a, x), min(b, y)
            if hi > lo:
                seg.append((lo, hi))
        seg.sort()
        out = []
        for lo, hi in seg:
            if out and lo <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], hi))
            else:
                out.append((lo, hi))
        return out

    def _arbiter_free(self, a: float, b: float, busy: list) -> list:
        ""
        free = []
        cur = a
        for lo, hi in busy:
            if lo > cur + AUX_KEEP_FREE_S:
                free.append((cur, lo))
            cur = max(cur, hi)
        if b > cur + AUX_KEEP_FREE_S:
            free.append((cur, b))
        return free

    def _replayed_tail(self, role, lang, text):
        """A switch can replay just the end of a longer turn on the main path."""
        iv = getattr(self, "_claim_iv", None)
        if (not iv or getattr(self, "_aux_iv", None) or not lang
                or role not in ("client", "staff") or iv[1] <= iv[0]):
            return False
        tail = _norm_cmp(text)
        if len(tail) < 12:
            return False
        for e in reversed(sess.entries[-4:]):
            old = e.get("interval")
            if (not old or e.get("src") != "asr" or e.get("role") != role
                    or e.get("lang") != lang or e.get("rev_dead") or e.get("no_xlate")):
                continue
            overlap = min(old[1], iv[1]) - iv[0]
            if iv[0] <= old[0] or overlap < max(.65, .5 * (iv[1] - iv[0])):
                continue
            raw = _norm_cmp(e.get("orig_raw") or e.get("orig") or "")
            if len(raw) <= len(tail) or not raw.endswith(tail):
                continue
            # Do not swallow corrections that are suffixes of a longer number.
            if tail[0].isdigit() and raw[-len(tail)-1].isdigit():
                continue
            return True
        return False

    def _aux_repeat(self, role, lang):
        """A second voice may overlap, but cannot claim the same dialogue role twice."""
        return Channel._aux_published(getattr(self, "_aux_iv", None), role, lang)

    @staticmethod
    def _aux_published(iv, role, lang, *, before_decode=False):
        """Caller holds sess.lock. Never extend coverage by a silence margin."""
        if not iv or not lang or role not in ("staff", "client") or iv[0] >= iv[1]:
            return False
        for e in reversed(sess.entries):
            if (e.get("src") != "asr" or e.get("role") != role or e.get("lang") != lang
                    or e.get("no_xlate") or e.get("rev_dead") or str(e.get("id")) in sess.dropped):
                continue
            main = e.get("interval")
            if main and main[0] <= iv[0] and iv[1] <= main[1]:
                if before_decode and (not e.get("orig") or any(e.get(k) for k in (
                        "prov", "ctx_excl", "unverified", "forced", "joined_from"))):
                    continue
                return True
        return False

    def _cpu_redundant_aux(self, seg, side, prov):
        # Manual CPU decoding has one pinned language and no voice rerouting.
        # Only preempt a final that would already fail the publication check.
        # Keep independent interruptions, live partials and free edges.
        if (not cpu_product_mode() or speaker is not None
                or getattr(self, "_aux_owned", False) or seg.get("kind") != "final"
                or side not in ("staff", "client")
                or (prov or "").split("+", 1)[0] not in ("pair", "stereo")):
            return False
        with sess.lock:
            if (not sess.active or sess.dialog_state != "open" or sess.lang_mode != "manual"
                    or not sess.cust_lang or not sess.staff_lang or sess.cust_lang == sess.staff_lang):
                return False
            pin = sess.staff_lang if side == "staff" else sess.cust_lang
            return Channel._aux_published((seg["t0"], seg["t1"]), side, pin, before_decode=True)

    def _aux_extension(self, role, lang, text):
        """Fold a late, wider reading into its original turn under sess.lock."""
        iv = getattr(self, "_aux_iv", None)
        if not iv or not lang or role not in ("client", "staff") or not sess.active:
            return False
        # The second input may recover the last words after the opposite
        # speaker's turn has already been published. Preserve dialogue order.
        for i in range(len(sess.entries)-1, max(-1, len(sess.entries)-9), -1):
            e = sess.entries[i]
            main = e.get("interval")
            if (not main or e.get("src") != "asr" or e.get("role") != role
                    or e.get("lang") != lang or str(e.get("id")) in sess.dropped
                    or any(e.get(k) for k in ("rev_dead","no_xlate","prov","joined_from",
                                              "forced","unverified","ctx_excl","fact_doubt"))
                    or abs(main[0]-iv[0]) > .35 or iv[1] < main[1]-.25):
                continue
            shared = min(iv[1],main[1])-max(iv[0],main[0])
            if shared <= 0. or shared < .85*(main[1]-main[0]):
                continue
            raw = e.get("orig_raw") or e.get("orig") or ""
            a,b = _norm_cmp(raw),_norm_cmp(text)
            # Normalization strips punctuation. A matching character prefix
            # must not turn 15 into 1500 or 15.50.
            number = r"\d+(?:[.,]\d+)*"
            old_numbers, new_numbers = re.findall(number, raw), re.findall(number, text)
            if old_numbers != new_numbers[:len(old_numbers)]:
                continue
            if shared < .65*(iv[1]-iv[0]):
                # A noisy second mic can keep the same capture open past the
                # six-second text cache. Only suppress a verbatim reread of
                # an accepted turn. Extra words may be a real continuation.
                if (a == b and len(a) >= 12 and old_numbers == new_numbers
                        and e.get("state") == "accepted" and e.get("trans")):
                    return True
                continue
            if a == b and a:
                return True
            if (len(a) < 12 or len(b) <= len(a) or max(len(a),len(b)) > 512
                    or not e.get("trans") or e.get("state") != "accepted"):
                continue
            prefix = b[:len(a)]
            if not _hybrid_preserves(raw, text, prefix=b.startswith(a)):
                continue
            if not b.startswith(a):
                # Never overwrite a different utterance on timing alone.
                if (not b.startswith(a[:24]) or _text_sim(a,prefix) < .65
                        or old_numbers != new_numbers):
                    continue
                neg = r"\b(?:not|no|never|не|нет|без|нельзя)\b"
                if re.findall(neg, raw.casefold()) != re.findall(neg, text.casefold()):
                    continue
            dst = sess.cust_lang if role == "staff" else sess.staff_lang
            if not dst or lang == dst or dst != e.get("trans_lang"):
                continue
            uid = e["id"]
            # Invalidate pending round trips and reuse the ID, not the old
            # mutable entry or its translation cache. A normal final includes RT.
            updated = {k:e[k] for k in ("id","seq","role","lang","prob","src","rt_rev") if k in e}
            updated.update(orig=text, orig_raw=text, mt_src=text, draft=False,
                           trans=None, trans_lang=None, state="pending",
                           interval=(min(main[0],iv[0]), max(main[1],iv[1])),
                           mt_rev=int(e.get("mt_rev") or 0)+1)
            job = _mt_job(updated,text,lang,dst,"final")
            e["rev_dead"] = True
            sess.entries[i] = updated
            MT_CH.pop(uid,None)
            sess.recent.append((time.monotonic(),b,updated["interval"]))
            hub.broadcast({"type":"retext","id":uid,"orig":text,"rt":False,"session":sess.epoch})
            mtq.put(job)
            return True
        return False

    def _arbiter_publish(self, entry: dict) -> str:
        ""
        iv = entry.get("interval")
        if not (isinstance(iv, (tuple, list)) and len(iv) == 2):
            return ""
        if entry.get("src") == "aux":
            return ""  # never arbitrate a newly published fallback against itself
        ae, free = self._arbiter_aux(iv[0], iv[1])
        if ae is None:
            return ""
        aid, iv_a = ae.get("id"), tuple(ae.get("interval") or (0.0, 0.0))

        busy = self._arbiter_union(iv_a[0], iv_a[1], None)
        free_all = self._arbiter_free(iv_a[0], iv_a[1], busy)
        ev = ae.get("side_evidence") or {}
        verdict = str(ev.get("verdict") or "")
        if not verdict:

            verdict = self._pair_voice_verdict(iv_a[0], iv_a[1])
        if len(free_all) > 1:

            dlg_log(f"arbiter ({entry.get('id')}): [aux] {iv_a[0]:.1f}-"
                    f"{iv_a[1]:.1f}: свободных края {len(free_all)}, текст без "
                    f"временной разметки не делится — оставлен больший край "
                    f"{free_all[0][0]:.1f}-{free_all[0][1]:.1f}")
        if verdict == "two":
            self._arbiter_narrow(ae, free_all)
            dlg_log(f"arbiter ({entry.get('id')}): [aux] {iv_a[0]:.1f}-"
                    f"{iv_a[1]:.1f} оставлен — пара видит два независимых "
                    f"голоса")
            return "kept"
        if free_all:
            self._arbiter_narrow(ae, free_all)
            dlg_log(f"arbiter ({entry.get('id')}): [aux] {iv_a[0]:.1f}-"
                    f"{iv_a[1]:.1f} сужен до свободного края "
                    f"{free_all[0][0]:.1f}-{free_all[0][1]:.1f} "
                    f"(свободных кусков {len(free_all)})")
            return "trimmed"

        if not self._arbiter_supersede(ae, entry):
            dlg_log(f"arbiter ({entry.get('id')}): [aux] {iv_a[0]:.1f}-"
                    f"{iv_a[1]:.1f} снятие отменено — запись уже мертва, "
                    f"эпоха сменилась или боевой пузырь снят")
            return "kept"
        hub.broadcast({"type": "dropped", "id": aid, "session": sess.epoch})

        dlg_log(f"arbiter ({entry.get('id')}): [aux] {iv_a[0]:.1f}-"
                f"{iv_a[1]:.1f} снят — тот же ход у боевого пузыря "
                f"(verdict={verdict or 'нет меры'})")
        return "superseded"

    def _arbiter_supersede(self, ae: dict, prim: dict) -> bool:
        ""
        aid = ae.get("id")
        key = str(aid)
        pid = (prim or {}).get("id")
        try:
            with sess.lock:
                if getattr(self, "_sess_epoch", sess.epoch) != sess.epoch:
                    return False
                live = [e for e in sess.entries
                        if str(e.get("id")) == key]
                if not live or live[0].get("rev_dead"):
                    return False
                if pid is not None and not any(
                        str(e.get("id")) == str(pid) for e in sess.entries):

                    return False
                live[0]["rev_dead"] = True
                live[0]["arbiter"] = "superseded"
                sess.entries[:] = [e for e in sess.entries
                                   if str(e.get("id")) != key]
                sess.final_ids.discard(aid)
                MT_CH.pop(key, None)
                sess.dropped.add(key)
                return True
        except Exception:                       # noqa: BLE001
            return False

    def _arbiter_narrow(self, ae: dict, free: list) -> None:
        ""
        if not free:
            return
        a, b = max(free, key=lambda p: p[1] - p[0])
        try:
            with sess.lock:
                ae["interval"] = (a, b)
                ae["arbiter"] = "trimmed"
        except Exception:                       # noqa: BLE001
            pass

    def _aux_two_voices(self, seg) -> bool:
        ""
        try:
            t0 = float(seg["t0"])
            t1 = float(seg["t1"])
        except (KeyError, TypeError, ValueError):
            return False
        if not self._iso_two_voices(t0, t1):
            return False
        dlg_log(f"aux fallback ({self.role}): пара видит два независимых голоса "
                f"на {t1 - t0:.1f} с — заявка первичного пути эту реплику "
                f"не накрывает")
        return True
    def _leak_by_energy(self, seg) -> bool:
        ""
        try:
            role, w = self._balance(seg["t0"], seg["t1"])
        except Exception:                       # noqa: BLE001
            return False

        own = "client" if self.role == "client" else "staff"
        return role is not None and role == own \
            and (w or 0.0) >= BAL_WITNESS_W

    def _aux_consume(self, seg) -> None:
        ""
        end = int(seg["seq1"]) + 1

        if end > int(getattr(self, "_aux_cur", 0)):
            self._aux_cur = end

        seen = int(seg["seq1"])
        if seen > int(getattr(self, "_aux_seen", 0)):
            self._aux_seen = seen
        self._aux_ctx = []
        self._aux_runq = 0
        self._aux_part = 0

    def _cpu_side_coldstart(self, t0=None, t1=None):
        ""
        if self.aux is None:
            return None
        if t0 is None:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        if t1 is None:
            t1 = time.monotonic()
        def floor(db):
            return -55.0 if db is not None and db <= -100 else db
        try:
            p = Channel._speech_med(self._pq, floor(self.stats.noise_db),
                                    t0, t1, VOICED_FLOOR_DB)
            with self._alock:
                aq = list(self._aq)
            a = Channel._speech_med(aq, floor(self.astats.noise_db),
                                    t0, t1, VOICED_FLOOR_DB)
        except Exception:                       # noqa: BLE001
            return None

        if p is not None and a is None:
            return self._role_for_input("a")
        if a is not None and p is None:
            return self._role_for_input("b")
        return None

    def _cpu_side_calib(self, t0=None, t1=None):
        ""
        if self.aux is None:
            return None, 0.0
        if t0 is None:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        if t1 is None:
            t1 = time.monotonic()

        def floor(db):
            return -55.0 if db is not None and db <= -100 else db
        try:
            p = Channel._speech_med(self._pq, floor(self.stats.noise_db),
                                    t0, t1, VOICED_FLOOR_DB)
            with self._alock:
                aq = list(self._aq)
            a = Channel._speech_med(aq, floor(self.astats.noise_db),
                                    t0, t1, VOICED_FLOOR_DB)
        except Exception:                       # noqa: BLE001
            return None, 0.0
        if p is None or a is None:
            return None, 0.0
        np_ = floor(self.stats.noise_db)
        na = floor(self.astats.noise_db)
        d = (p - np_) - (a - na)
        if abs(d) < SIDE_CAL_DB:
            return None, 0.0

        own = self._role_for_input("a")

        side = own if d > 0 else self._role_for_input("b")
        return side, min(1.0, 0.5 + (abs(d) - SIDE_CAL_DB) / 8.0)

    def _pair_side_witness(self, t0=None, t1=None):
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return None, 0.0
        if t0 is None:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        if t1 is None:
            t1 = getattr(self, "_tref", 0.0) or time.monotonic()
        try:
            if not ac.sync_reliable(t0, t1):
                return None, 0.0
            side, conf, _why = ac.evidence(t0, t1)
            if side and isinstance(ac, PairEngine) and ac.uncalibrated_shift(t0, t1):
                return None, 0.0
        except Exception:                   # noqa: BLE001
            return None, 0.0
        if side is None or (conf or 0.0) < SIDE_TRANSLATE_CONF:
            return None, 0.0
        try:
            role = ac.role_for_side(side)
        except Exception:                   # noqa: BLE001
            role = None
        if role not in ("staff", "client"):
            role = self._role_for_input(side)
        return role, float(conf)

    _SIDE_RANK = {"stereo": 4, "pair": 4, "level": 3, "calib": 2,
                  "cold": 1, "turn": 1, "none": 0}

    def _side_evidence(self, turn=None):
        ""
        obs = getattr(self, "_side_obs", None) or {}
        try:
            turn = getattr(self, "turn", 0) if turn is None else turn
            rec = obs.get(turn)
        except Exception:                       # noqa: BLE001
            rec = None
        if not rec:
            return {"side": None, "prov": "", "conf": 0.0, "turn": turn}
        side, prov, conf, _t = rec
        base = (prov or "none").split("+")[0]
        return {"side": side,
                "prov": "" if base == "none" else str(prov or ""),
                "conf": float(conf or 0.0), "turn": turn}

    def _iso_two_voices(self, t0, t1) -> bool:
        ""
        return self._pair_voice_verdict(t0, t1) == "two"

    def _pair_voice_verdict(self, t0, t1) -> str:
        ""
        return self._pair_verdict(self._pair_iso(t0, t1))

    def _pair_iso(self, t0, t1):
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return None
        try:
            t0 = float(t0)
            t1 = float(t1)
        except (TypeError, ValueError):
            return None
        if not (t1 > t0):
            return None
        try:
            if not ac.sync_reliable(t0, t1):
                return None
            return ac.isolation(t0, t1)
        except Exception:                       # noqa: BLE001
            return None

    def _pair_verdict(self, iso) -> str:
        ""
        if not isinstance(iso, dict):
            return ""
        side = self._pair_side(getattr(self, "role", ""))
        pen = (iso.get("penetration") or {}).get(side) or {}
        code = pen.get("code")
        if code in ("penetration", "clipped"):
            return "same"
        if code == "not-measured":

            return ""
        return "two" if iso.get("two_voices") else ""

    def _side_record(self, side, prov, conf, turn):
        ""
        if side is None:
            return
        obs = getattr(self, "_side_obs", None)
        if obs is None:
            obs = self._side_obs = {}
        base = (prov or "none").split("+")[0]
        prev = obs.get(turn)
        if prev is None:
            obs[turn] = (side, prov, float(conf), time.monotonic())
        else:
            rk = self._SIDE_RANK.get(base, 0)
            if (rk, float(conf)) >= (self._SIDE_RANK.get(
                    (prev[1] or "none").split("+")[0], 0), prev[2]):
                obs[turn] = (side, prov, float(conf), time.monotonic())
        self._side_last = (side, time.monotonic(), turn)
        self._side_obs_prune()

    def _side_obs_prune(self, keep_turn=None):
        ""
        obs = getattr(self, "_side_obs", None)
        if not obs:
            return
        if len(obs) > SIDE_OBS_MAX:
            for k in sorted(obs)[:-SIDE_OBS_MAX]:
                obs.pop(k, None)

    def _side_best(self, turn=None):
        ""
        obs = getattr(self, "_side_obs", None) or {}
        rec = obs.get(turn)
        if rec is not None:
            side, prov, conf, t0 = rec
            if conf >= SIDE_STRONG_CONF \
                    or time.monotonic() - t0 <= SIDE_CACHE_S:
                fresh = (prov or "none").split("+")[0]
                return side, fresh + "+cache", conf
        return None, "none", 0.0

    def _cpu_side_evidence(self, t0=None, t1=None, turn=None, center=None,
                           center_n=None, *, witness_only=False):
        ""
        # Backlog can put the live devices several seconds ahead of the
        # worker. Use one capture interval for the pair AND simple levels.
        if t0 is None and t1 is None:
            iv = getattr(self, "_aux_iv", None)
            start, end = iv or (getattr(self, "turn_cap", 0.), getattr(self, "_tref", 0.))
            if start and end and end > start:
                t0, t1 = start, end
        st = getattr(self, "stereo", None)
        if st is not None:
            try:
                r2, w2 = st.witness()
            except Exception:                   # noqa: BLE001
                r2, w2 = None, 0.0
            if r2 and (w2 or 0.0) >= BAL_WITNESS_W:

                if not witness_only:
                    self._side_record(r2, "stereo", w2 or 0.0, turn)
                return r2, "stereo"

        ps, pc = self._pair_side_witness(t0, t1)
        if ps is not None:
            if not witness_only:
                self._side_record(ps, "pair", pc, turn)
            return ps, "pair"
        if witness_only:
            return None, "none"

        ac2 = getattr(self, "ac", None)
        if ac2 is not None:
            try:
                ia = ac2.input_state("a")
                ib = ac2.input_state("b")
            except Exception:                   # noqa: BLE001
                ia = ib = None
            if ia is not None and ib is not None:
                sa, sb = bool(ia.get("speech")), bool(ib.get("speech"))
                aligned = (t1 is None or all(
                    x.get("t_last") is None or abs(x["t_last"] - t1) <= SILENCE_END
                    for x in (ia, ib)))
                if sa != sb and aligned:
                    oth = ib if sa else ia
                    snr = oth.get("snr_db")
                    if (bool(oth.get("healthy")) and snr is not None
                            and float(snr) < AC_INP_QUIET_DB):
                        sd = "a" if sa else "b"
                        try:
                            role = ac2.role_for_side(sd)
                        except Exception:       # noqa: BLE001
                            role = None
                        if role not in ("staff", "client"):
                            role = self._role_for_input(sd)
                        self._side_record(role, "inpspk", 0.6, turn)
                        return role, "inpspk"
        try:
            side, w = self._balance(t0, t1, center=center,
                                    center_n=center_n)
        except Exception:                       # noqa: BLE001
            side, w = None, 0.0
        if side and (w or 0.0) >= BAL_WITNESS_W:
            self._side_record(side, "level", w or 0.0, turn)
            return side, "level"

        cs, cc = self._cpu_side_calib(t0, t1)
        if cs is not None:
            self._side_record(cs, "calib", cc, turn)
            return cs, "calib"

        if side is None:
            cs = self._cpu_side_coldstart(t0, t1)
            if cs is not None:

                self._side_record(cs, "cold", 0.6, turn)
                return cs, "cold"

        s_b, p_b, c_b = self._side_best(turn)
        if s_b is not None:
            return s_b, p_b
        sl = getattr(self, "_side_last", (None, 0.0, None))
        side0 = sl[0]
        t_last = sl[1]
        turn0 = sl[2] if len(sl) > 2 else None
        if side0 and (turn is None or turn0 == turn) \
                and time.monotonic() - t_last <= SIDE_CACHE_S:
            return side0, "cache"
        return None, "none"

    def _client_departure(self, t0, t1):
        """With just a client reference, a strong new arrival is not a client vote."""
        ac = getattr(self, "ac", None)
        if (isinstance(ac, PairEngine) and ac.profile == "dual_omni"
                and t0 is not None and t1 is not None and t1 > t0
                and not sess.staff_confirmed and sess.voice["staff"]["emb"] is None):
            return ac.client_motion(t0, t1)[1]
        return None

    def _side_snapshot(self, t0: float, t1: float, turn, bal=None,
                       bal_n=None) -> dict:
        ""

        t0 = float(t0)
        t1 = float(t1)
        if not (t1 > t0) or (t1 - t0) > 2.0 * float(MAX_TURN):

            dlg_log(f"side snap ({self.role}): интервал снимка исправлен "
                    f"t0={t0:.2f} t1={t1:.2f} -> окно поворота")
            t0 = float(getattr(self, "turn_cap", 0.0) or 0.0)
            end = float(getattr(self, "_tref", 0.0) or 0.0)
            t1 = end if 0 < end-t0 <= 2*MAX_TURN else time.monotonic()
        key = (int(turn or 0), round(t0, 3), round(t1, 3))
        st = getattr(self, "stereo", None)
        w_role, w_wt = None, 0.0
        if st is not None:
            try:
                w_role, w_wt = st.witness()
            except Exception:                   # noqa: BLE001
                w_role, w_wt = None, 0.0
        w_wt = float(w_wt or 0.0)
        side, prov = self._cpu_side_evidence(t0=float(t0), t1=float(t1),
                                             turn=turn, center=bal,
                                             center_n=bal_n)
        ps, pc = self._pair_side_witness(float(t0), float(t1))
        pc = float(pc or 0.0)
        # _side_best may return pair+cache or stereo+cache. Normalize
        # before checking that the full interval still supports this hint.
        tier = (prov or "none").split("+")[0]
        if tier == "pair" and ps is None:
            tier = "cache"
        if tier == "stereo" and (w_role != side or w_wt < BAL_WITNESS_W):
            tier = "cache"

        lv_last = getattr(self, "last_voice", None)
        stale = bool(prov == "inpspk" and lv_last is not None
                     and (float(t1) - float(lv_last)) > SILENCE_END)
        try:
            conf = float(self._side_best(turn)[2] or 0.0)
        except Exception:                       # noqa: BLE001
            conf = 0.0

        # SIDE_TRANSLATE_CONF.
        _bw = float(BAL_WITNESS_W)
        _bc = float(SIDE_TRANSLATE_CONF)
        # With only a client reference, "b" can mean a move *away* from
        # that reference towards a more sensitive microphone. Keep the
        # client hint (no identity/voice commit) but do not count this one
        # displacement twice as proof of the client's identity.
        ac = getattr(self, "ac", None)
        shift = None
        focused = (side == "client" and prov == "calib" and conf >= _bc
                   and isinstance(ac, PairEngine) and ac.stronger_client_position(
                       t0, t1, allow_quiet_dip=cpu_product_mode()))
        if (ps == side == "client" and tier == "pair"
                and not (w_role and w_wt >= _bw)):
            shift = Channel._client_departure(self, t0, t1)
            if shift in ("quiet", "brief") and (speaker is None or not asr_on_card()
                    or getattr(self, "resolved", None) != "staff"
                    or getattr(self, "rec_lang", None) != sess.staff_lang):
                shift = None
        if shift:
            ps, pc, tier = None, 0., "shift"
        vfor: list = []
        vgainst: list = []
        if w_role == "client" and w_wt >= _bw:

            vgainst.append({"tier": "stereo", "conf": w_wt,
                            "code": "contrast-against"})
        if w_role == "staff" and w_wt >= _bw:
            vfor.append({"tier": "stereo", "conf": w_wt})
        if ps == "client" and pc >= _bc:
            vgainst.append({"tier": "pair", "conf": pc, "code": "side-client"})
        if ps == "staff" and pc >= _bc:
            vfor.append({"tier": "pair", "conf": pc})
        if side == "client" and (tier in ("stereo", "pair") or focused) and not stale:
            vgainst.append({"tier": tier, "conf": conf, "code": "side-client"})
        if side == "staff" and tier in ("stereo", "pair") and not stale:
            vfor.append({"tier": tier, "conf": conf})
        veto = hint = None
        disputed = False
        if vgainst and vfor:

            disputed = True
            hint = {"tier": "disputed",
                    "conf": max([float(x.get("conf") or 0.0)
                                 for x in (vgainst + vfor)] or [0.0]),
                    "code": "side-disputed"}
        elif vgainst:
            veto = vgainst[0]
        elif side == "client":
            hint = {"tier": "inpspk" if stale else tier, "conf": conf,
                    "code": "side-client-hint"}
        out = {"turn": int(turn or 0), "t0": float(t0), "t1": float(t1),
               "t_built": time.monotonic(), "dur_s": float(t1) - float(t0),
               "side": side, "tier": tier, "conf": conf,
               "pair_side": ps, "pair_conf": pc,
               "stereo_role": w_role, "stereo_w": w_wt,
               "stereo_bar": float(BAL_WITNESS_W),
               "inpspk_stale": stale,
               "bal": (None if bal is None else float(bal)),
               "bal_n": (-1 if bal_n is None else int(bal_n)),
               "for": vfor, "against": vgainst, "disputed": disputed,
               "verdict": ("disputed" if disputed
                           else ("veto" if veto is not None else "clear")),
               "veto": veto, "hint": hint}
        # Keep the spatial verdict on the same interval as the speaker sample.
        # Position can be clear even while a second voice contaminates the clip.
        # Freeze the capture interval's clock verdict with the level evidence.
        # By the time a voice sample is ready the devices may be aligned again.
        if (speaker is not None and isinstance(ac, PairEngine)
                and ac.profile in ("dual_omni", "dual_cardioid")):
            out["pair_clock"] = ac.sync_code(t0, t1)
            if (out["pair_clock"] == "unsync" and ac.profile == "dual_omni"
                    and side == "staff" and not sess.staff_confirmed
                    and not cpu_product_mode()):
                out["clock_voice"] = ac.clock_voice_evidence(t0, t1)
        if isinstance(ac, PairEngine) and ac.profile == "dual_cardioid" and speaker is not None:
            ok, reason = ac.teach_ok(t0, t1)
            out["mixed_voice"] = not ok and reason == "two-voices"
        if isinstance(ac, PairEngine) and ac.profile == "dual_omni":
            out["two_positions"] = len(ac._centers()) == 2
            if ps is None and not vgainst and not out["two_positions"]:
                out["position_change"] = bool(shift) or ac.position_change(t0, t1)
                if shift in ("quiet", "brief"):
                    out["shift_only"] = True
            elif (ps is None and not side and out["two_positions"]
                  and sess.voice["staff"]["emb"] is None and not cpu_product_mode()):
                out["distant_staff"] = ac.distant_from_staff(t0, t1)
        self._side_snap = out
        self._side_snap_key = key
        dlg_log(f"side snap ({self.role}): t{out['turn']} "
                f"t0={out['t0']:.2f} t1={out['t1']:.2f} dur={out['dur_s']:.2f} "
                f"tier={tier} side={side} conf={conf:.2f} "
                f"pair={ps}/{pc:.2f} stereo_w={w_wt:.3f} "
                f"bal={out['bal']}/n{out['bal_n']} inpspk_stale={stale} "
                f"veto={'нет' if veto is None else veto['tier']} "
                f"hint={'нет' if hint is None else hint['tier']} "
                f"verdict={out['verdict']} for={len(vfor)} "
                f"against={len(vgainst)}")
        return out

    def _tw_add(self, side, t: float, db: float):
        ""
        try:
            if self.aux is None:
                return
            st_ = self.stats if side == "p" else self.astats
            ndb = getattr(st_, "noise_db", None)
            if ndb is None or ndb <= -100.0:
                ndb = -55.0
                self._tw_floor = "no-floor"
            lk = getattr(self, "_tw_lock", None)
            if lk is None:
                lk = self._tw_lock = threading.Lock()
            with lk:
                open_w = getattr(self, "_tw_open", None)
                if open_w is None:
                    open_w = self._tw_open = {}
                key = int(t // TW_WIN_S)
                for k in sorted(x for x in open_w if x < key):
                    w = open_w.pop(k, None)
                    if w is not None:
                        self._tw_close(k, w)
                w = open_w.get(key)
                if w is None:
                    w = open_w[key] = {"p": [], "a": [], "clip": False}
                if db >= TW_CLIP_DB:
                    w["clip"] = True
                if db > ndb + VOICED_FLOOR_DB:
                    w[side].append(db)
        except Exception:                       # noqa: BLE001
            self._tw_floor = "exception"

    def _tw_close(self, key, w):
        ""
        ws = getattr(self, "_tw", None)
        if ws is None:
            ws = self._tw = deque(maxlen=TW_KEEP)
        p, a = sorted(w["p"]), sorted(w["a"])
        n_p, n_a = len(p), len(a)
        p_med = p[n_p // 2] if n_p >= TW_MIN_FR else None
        a_med = a[n_a // 2] if n_a >= TW_MIN_FR else None
        d = (p_med - a_med) if p_med is not None and a_med is not None else None

        ws.append(((key + 0.5) * TW_WIN_S, d, n_p, n_a, bool(w["clip"]),
                   p_med, a_med))

    def _tw_ref_add(self):
        ""
        try:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
            t1 = getattr(self, "_tref", 0.0) or time.monotonic()
            ws = [w for w in (getattr(self, "_tw", ()) or ())
                  if w[1] is not None and w[5] is not None and not w[4]
                  and t0 <= w[0] <= t1]
            if len(ws) < TW_MIN_WIN:
                return
            ds = sorted(w[1] for w in ws)
            ps = sorted(w[5] for w in ws)
            ref = getattr(self, "_tw_ref", None)
            if ref is None:
                ref = self._tw_ref = deque(maxlen=TW_REF_MAX)

            ref.append((ds[len(ds) // 2], ps[len(ps) // 2]))
        except Exception:                       # noqa: BLE001
            pass

    def _cpu_turn_evidence(self, turn=None, t0=None, t1=None):
        ""

        if self.aux is None:
            return None, 0.0, "no-aux"
        if t0 is None:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        if t1 is None:
            t1 = getattr(self, "_tref", 0.0) or time.monotonic()
        ws = tuple(getattr(self, "_tw", ()) or ())
        in_span = [w for w in ws if t0 <= w[0] <= t1]
        if not in_span:
            return None, 0.0, ("expired" if ws else "windows:0")
        meas = [w for w in in_span if w[1] is not None and not w[4]]
        if not meas:
            if any(w[4] for w in in_span):
                return None, 0.0, "clipped"
            return None, 0.0, f"unmeasured:{len(in_span)}"
        if len(meas) < TW_MIN_WIN:
            return None, 0.0, f"windows:{len(meas)}"
        ref = sorted(tuple(r) for r in (getattr(self, "_tw_ref", ()) or ()))
        if not ref:
            return None, 0.0, "no-reference"
        r_d = ref[len(ref) // 2][0]
        r_p = ref[len(ref) // 2][1]

        rel = [w[1] - r_d for w in meas]
        vp = sum(1 for x in rel if x > TW_DIR_DB)
        va = sum(1 for x in rel if x < -TW_DIR_DB)
        n = len(meas)
        if vp == va:
            return None, 0.0, f"tie:{n}"

        own = self._role_for_input("a")
        votes = max(vp, va)
        if votes / n < TW_STAB:
            return None, 0.0, f"votes:{vp}/{va}"
        rs = sorted(rel)
        delta = rs[n // 2]

        side = own if vp > va else self._role_for_input("b")
        if abs(delta) < TW_REL_DB:
            return None, 0.0, f"weak:{delta:+.1f}"
        if (delta > 0) != (vp > va):
            return None, 0.0, f"conflict:{delta:+.1f}"
        ps = sorted(w[5] for w in meas if w[5] is not None)
        if len(ps) < TW_MIN_WIN:
            return None, 0.0, f"unmeasured:{len(meas)}"
        own_gain = ps[len(ps) // 2] - r_p
        ac = getattr(self, "ac", None)
        if isinstance(ac, PairEngine) and ac.profile == "dual_omni":
            # These windows are referenced only to the client's position.
            if not ac.sync_reliable(t0, t1):
                return None, 0.0, "unsynced"
            if side == "client" and abs(delta) < ac.iso_good_db:
                return None, 0.0, "uncalibrated-shift"
        if own_gain < TW_PRIM_DB:

            return None, 0.0, f"own-quiet:{own_gain:+.1f}"
        conf = min(0.75, 0.40 + (votes / n - 0.5)
                   + (abs(delta) - TW_REL_DB) / 16.0)
        return side, conf, f"win:{n}/{votes}/d{delta:+.1f}"

    def _cpu_turn_can_translate(self, sp_info, lang, prob):
        ""
        if not (lang is not None and prob is not None
                and norm_lang(lang) == norm_lang(sess.staff_lang)
                and float(prob or 0.0) >= LANG_GATE):
            return False
        sp = sp_info or {}
        if "spans" in sp and "secs" not in sp:
            sp = Channel._span_info(sp)
        if sp.get("src") == "spans" and not (
                sp.get("ok")
                and float(sp.get("secs") or 0.0) >= SPEAKER_MIN_UTT):
            return False
        return True

    def side_trace(self, turn=None):
        ""
        t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        t1 = getattr(self, "_tref", 0.0) or time.monotonic()
        ws = [w for w in (getattr(self, "_tw", ()) or ()) if t0 <= w[0] <= t1]
        side, conf, reason = self._cpu_turn_evidence(turn, t0, t1)
        return {"turn": turn, "t0": t0, "t1": t1, "windows": len(ws),
                "measured": sum(1 for w in ws if w[1] is not None),
                "clipped": sum(1 for w in ws if w[4]),
                "frames_p": sum(w[2] for w in ws),
                "frames_a": sum(w[3] for w in ws),
                "noise_p": getattr(self.stats, "noise_db", None),
                "noise_a": getattr(self.astats, "noise_db", None),
                "bal_n": getattr(self, "_bal_n", 0),
                "bal": getattr(self, "_bal", None),
                "ref": list(getattr(self, "_tw_ref", ()) or ()),
                "side": side, "conf": conf, "reason": reason,
                "floor": getattr(self, "_tw_floor", "ok"),
                "skew_ms": getattr(self.stereo, "offset_ms", None),

                "asr_src": getattr(self, "_asr_src", "a"),
                "turn_src": getattr(self, "_turn_src", None),
                "coord": bool(getattr(self, "_turn_coord", False)),
                "src_sw": list(getattr(self, "_src_rec", ()) or ())[-3:],
                "q_p": int(getattr(self, "_qp_n", 0)),
                "q_a": int(getattr(self, "_qa_n", 0)),

                "lvl": self._pair_level(),
                "q_reason": getattr(self, "_src_reason", None),
                "lang_mode": getattr(sess, "lang_mode", "auto")}

    def _aux_decode(self, seg, side=None, prov=None):
        ""
        audio = np.concatenate(seg["blocks"]).astype(np.float32)
        hint = (sess.cust_lang
                if getattr(sess, "lang_mode", "auto") == "manual"
                and sess.cust_lang else None)
        if side is None:
            side, _prov = self._cpu_side_evidence(seg["t0"], seg["t1"])
        pin = hint
        if side == "staff" and sess.staff_lang:
            pin = sess.staff_lang
        elif side == "client" and sess.cust_lang:
            pin = sess.cust_lang
        try:
            return _asr_tr(audio, pin, cap=self.acap), audio
        except Exception as e:                  # noqa: BLE001
            dlg_log(f"aux decode failed ({e})")
            return ("", None, 0.0), audio

    def _aux_partial_pub(self, seg) -> None:
        ""
        if not cpu_product_mode():
            return

        side, prov = self._cpu_side_evidence(seg["t0"], seg["t1"],
                                             turn=getattr(self, "turn", 0))
        (text, lang, prob), _aud = self._aux_decode(seg, side, prov)
        if not (text or "").strip():
            return
        if not self._owner_live():
            return

        if not getattr(self, "_aux_owned", False):
            self._aux_owned = True
            self._begin_turn(time.monotonic(), tref=seg["t0"], blk="b")
            self._aux_turn = getattr(self, "turn", 0)
            # Without diarization _begin_turn only starts a meter. Open
            # the pending UI once before publishing this auxiliary text.
            if getattr(self, "diar", None) is None:
                hub.broadcast(dict(type="listen", chan="pending", id=self.utt_id,
                                   session=self.epoch, on=True))
        elif self._aux_turn != getattr(self, "turn", 0):

            return
        if self.utt_id in sess.dropped or getattr(self, "closed_id", None) == self.utt_id:
            return
        self._aux_partial_epoch = self.epoch
        self._aux_partial_seq0 = int(seg["seq0"])
        self.rec_text = text
        self.live_text = text
        self.rec_lang = norm_lang(lang)
        self.last_lang = norm_lang(lang)
        self.last_prob = float(prob or 0.0)
        disp = strip_latin_intruders(text, (sess.staff_lang, sess.cust_lang))
        hub.broadcast({"type": "partial", "chan": "pending", "session": self.epoch,
                       "id": self.utt_id, "text": disp,
                       "lang": self.rec_lang, "lang_prob": self.last_prob})
        self.shown = True

    def _aux_preview_done(self, *, drop=False):
        """End a published CPU preview only while this very turn owns it."""
        if (not getattr(self, "_aux_owned", False)
                or getattr(self, "_aux_partial_seq0", None) is None
                or getattr(self, "_aux_turn", None) != self.turn
                or getattr(self, "_aux_partial_epoch", None) != self.epoch
                or not self._owner_live()):
            return
        self._aux_partial_seq0 = None
        if drop:
            hub.broadcast(dict(type="dropped", id=self.utt_id, session=self.epoch))
        hub.broadcast(dict(type="listen", chan="pending", id=self.utt_id,
                           session=self.epoch, on=False))

    def _aux_cancel(self, why: str) -> None:
        ""

        self._aux_res = []
        self._aux_release_ok = False
        if getattr(self, "_aux_turn", 0) != getattr(self, "turn", 0):
            return
        self._aux_owned = False
        self._aux_turn = 0
        self.speaking = False
        try:
            hub.broadcast({"type": "dropped", "id": self.utt_id})
            hub.broadcast({"type": "listen", "chan": self.role,
                           "id": self.utt_id, "on": False})
        except Exception:                       # noqa: BLE001
            pass
        self.buf.clear()
        self.buf_n = 0
        self.rec_text = ""
        self.live_text = ""
        self._aux_partial_seq0 = None
        self.spans = []
        self._sp_open = None
        dlg_log(f"aux cancel ({self.role}): {why}")

    def _owner_live(self) -> bool:
        ""
        if self.stop_evt.is_set() or not sess.active:
            return False
        reg = getattr(self, "reg_key", None)
        if reg is None:
            return False
        chans = getattr(sess, "channels", None) or {}

        return chans.get(reg) is self and self.epoch == sess.epoch

    def _aux_observe(self, ring) -> None:
        ""
        if getattr(self, "_aux_owned", False):
            return
        if not ring:
            return
        # A late VAD trigger can cover only the end of an older quiet turn.
        # Let that turn finish via the regular fallback after the short trigger
        # has either claimed its audio or returned empty. Nothing is consumed
        # here, and no additional queue or copy of the speech is needed.
        pending = getattr(self, "_aux_ctx", None)
        if (getattr(sess, "mic_profile", None) == "dual_cardioid"
                and pending and len(pending) >= 20 and not self.rec_text
                and getattr(self, "_turn_blk_src", None) == "a"
                and self.turn_cap - pending[0][1] >= 1.5
                and ring[-1][1] - self.turn_cap <= 4.
                and ring[0][0] <= pending[-1][0] + 1
                and getattr(self, "_aux_floor", 0.) + AUX_SEG_REL_DB <= -43.):
            return
        try:
            if self.q is not None and self.q.qsize() > AUX_BARGE_MAX_Q:
                return
        except Exception:               # noqa: BLE001
            return
        if self._aseq == getattr(self, "_aux_scan_seq", -1):
            return
        self._aux_scan_seq = self._aseq
        seg = self._aux_scan(ring)
        if seg is None:
            return
        if self._covered(seg["t0"], seg["t1"],
                         leak=self._leak_by_energy(seg)):
            tail = self._aux_tail_after_claims(seg)
            if tail is None or self._covered(
                    tail["t0"], tail["t1"],
                    leak=self._leak_by_energy(tail)):
                return
            seg = tail
        iso = self._pair_iso(seg["t0"], seg["t1"])
        if self._pair_verdict(iso) != "two":
            self._aux_cand = None
            return
        try:
            widx = int(iso.get("windows") or 0)
        except (TypeError, ValueError):
            widx = 0
        epoch = getattr(self, "_sess_epoch", None)
        old = getattr(self, "_aux_cand", None)
        hits = 1

        if (old is not None
                and abs(old["seg"]["t0"] - seg["t0"]) < 0.5
                and old["epoch"] == epoch
                and old.get("turn") == self.turn
                and widx > int(old.get("widx", 0))
                and float(seg["t1"]) > float(old["seg"]["t1"])):
            hits = int(old["hits"]) + 1
        self._aux_cand = {"seg": seg, "hits": hits, "epoch": epoch,
                          "turn": self.turn, "widx": widx,
                          "seen": time.monotonic()}
        if hits == AUX_BARGE_HITS:
            self._aux_reserve(seg)
            dlg_log(f"aux observe ({self.role}): перебивание — кандидат "
                    f"{seg['t0']:.1f}-{seg['t1']:.1f} подтверждён двумя "
                    f"свежими окнами меры пары; резерв до конца реплики "
                    f"владельца")

    def _aux_stamp_at(self, seq):
        # The capture thread can append while the coordinator is looking up
        # the last available block. Work with one bounded ring snapshot.
        ring = tuple(getattr(self, "_apcm", ()))
        return next((row[1] for row in reversed(ring) if row[0] == seq), None)

    def _aux_reserve(self, seg) -> None:
        ""
        res = getattr(self, "_aux_res", None)
        if res is None:
            res = self._aux_res = []
        cap = max(1, int(AUX_RESERVE_MAX_S * SR / 512))
        blocks = seg.get("blocks") or []
        held = {k: seg.get(k) for k in ("seq0", "seq1", "t0", "t1")}
        held.update(kind=seg.get("kind", "final"), blocks=list(blocks[:cap]))
        if len(blocks) > cap and held["seq0"] is not None:
            # Keep a bounded prefix. Its claim must end at the last *stored*
            # block, even if a later release can no longer recover the suffix.
            last = held["seq0"] + cap - 1
            stamp = Channel._aux_stamp_at(self, last)
            if stamp is None:
                stamp = min(held["t1"], held["t0"] + (cap-1)*512/SR)
            if (held["seq1"] == held["seq0"] + len(blocks) - 1
                    and len(blocks) <= int(AUX_SEG_MAX_S * SR / 512)):
                held["_reserve_tail"] = (held["seq1"], held["t1"])
            held.update(seq1=last, t1=stamp)

        for i, it in enumerate(res):
            if abs(float(it["seg"]["t0"]) - float(seg["t0"])) < 0.5:
                keep_seen = float(it.get("seen") or 0.0)
                res[i] = {"seg": held,
                          "epoch": getattr(self, "_sess_epoch", None),
                          "turn": self.turn, "seen": keep_seen}
                return None
        res.append({"seg": held,
                    "epoch": getattr(self, "_sess_epoch", None),
                    "turn": self.turn, "seen": time.monotonic()})

        self._aux_cand = None
        self._aux_release_ok = False
        while len(res) > AUX_RESERVE_MAX:
            old = res.pop(0)
            dlg_log(f"aux reserve ({self.role}): третий резерв за ход — "
                    f"старейший {old['seg']['t0']:.1f}-{old['seg']['t1']:.1f}"
                    f" снят (память ограничена)")
        return None

    def _reserved_audio(self, held):
        """Reattach a contiguous suffix from the same capture, or release the exact prefix."""
        seg = dict(held)
        rest = seg.pop("_reserve_tail", None)
        if not rest:
            return seg
        end, stamp = rest
        start = seg["seq1"]
        rows = [r for r in tuple(getattr(self, "_apcm", ())) if start <= r[0] <= end]
        if (rows and len(rows) == end - start + 1
                and rows[0][1] == seg["t1"] and rows[-1][1] == stamp
                and all(b[0] == a[0] + 1 and 0 < b[1] - a[1] < .07
                        for a, b in zip(rows, rows[1:]))):
            seg.update(seq1=end, t1=stamp, blocks=seg["blocks"] + [r[2] for r in rows[1:]])
        return seg

    def _aux_take_candidate(self):
        ""
        res = getattr(self, "_aux_res", None)
        if res:
            epoch = getattr(self, "_sess_epoch", None)
            item = res.pop(0)
            if item["epoch"] != epoch:
                return None
            if not getattr(self, "_aux_release_ok", False):
                res.insert(0, item)
                return None
            self._aux_turn = item["turn"]
            dlg_log(f"aux publish ({self.role}): резерв перебивания выдан "
                    f"{item['seg']['t0']:.1f}-{item['seg']['t1']:.1f} "
                    f"(поворот {item['turn']}, выдача одна)")
            return Channel._reserved_audio(self, item["seg"])
        cand = getattr(self, "_aux_cand", None)
        if cand is None:
            return None
        self._aux_cand = None
        if cand["epoch"] != getattr(self, "_sess_epoch", cand["epoch"]):
            return None
        if (time.monotonic() - float(cand["seen"]) > AUX_BARGE_FRESH_S):
            return None
        if int(cand["hits"]) < AUX_BARGE_HITS:
            return None
        self._aux_turn = cand["turn"]
        dlg_log(f"aux publish ({self.role}): перебивание — кандидат "
                f"{cand['seg']['t0']:.1f}-{cand['seg']['t1']:.1f} опубликован "
                f"вне фразы владельца (поворот {cand['turn']}, "
                f"окна меры {cand['hits']})")
        return dict(cand["seg"])

    def _aux_fallback(self) -> None:
        ""
        if self.aux is None or asr is None:
            return
        # While a synchronous final was decoding, the opposite ring advanced
        # ahead of the main timeline. Drain queued blocks before claiming
        # those intervals as independent speech. Leave the scan cursor intact.
        if (cpu_product_mode() and getattr(self, "q", None) is not None
                and self.q.qsize() > 10):
            return

        if self.speaking and not getattr(self, "_aux_owned", False):

            self._aux_observe(getattr(self, "_apcm", None))
            return
        if not self._owner_live():

            self._aux_rings_clear()
            return
        ring = getattr(self, "_apcm", None)
        if not ring:
            return
        seg = self._aux_take_candidate()
        interruption = seg is not None
        if seg is None:
            if self._aseq == getattr(self, "_aux_scan_seq", -1):
                return
            self._aux_scan_seq = self._aseq
            seg = self._aux_scan(ring)
        if seg is None:
            return
        dur = max(0.05, seg["t1"] - seg["t0"])

        leak = self._leak_by_energy(seg)

        if self._covered(seg["t0"], seg["t1"], leak=leak) \
                and not self._aux_two_voices(seg):

            tail = None if leak else self._aux_tail_after_claims(seg)
            if tail is not None and not self._covered(tail["t0"],
                                                      tail["t1"], leak=leak):
                dlg_log(f"aux fallback ({self.role}): отрезок {dur:.1f} с "
                        f"начат под заявкой первичного пути — читаем хвост "
                        f"{max(0.05, tail['t1'] - tail['t0']):.1f} с после "
                        f"неё")
                seg = tail
                dur = max(0.05, seg["t1"] - seg["t0"])
                leak = self._leak_by_energy(seg)
            if self._covered(seg["t0"], seg["t1"], leak=leak):
                self._aux_consume(seg)

                self._aux_cancel("первичный накрыл вторичный пузырь")
                dlg_log(f"aux fallback ({self.role}): отрезок {dur:.1f} с накрыт "
                        f"заявкой первичного пути — синхронная утечка погашена")
                return
        if seg["kind"] == "partial":
            # One opening attempt plus one update for a visible preview.
            # Busy translation must never block the eventual complete final.
            if cpu_product_mode() and CM_ON and not CM_LIVE:
                key = (self.epoch, seg["seq0"], bool(getattr(self, "_aux_owned", False)))
                if mt_busy.is_set() or getattr(self, "_aux_preview_key", None) == key:
                    return
                self._aux_preview_key = key
            self._aux_partial_pub(seg)
            return

        if leak:
            self._aux_consume(seg)

            self._aux_cancel("речь громче на первичном микрофоне")
            dlg_log(f"aux fallback ({self.role}): отрезок {dur:.1f} с — речь "
                    f"громче на первичном микрофоне, гасим как утечку")
            return

        seq0, seq1 = seg["seq0"], seg["seq1"]
        key = (seq0, seq1)
        done = self._aux_asr_done
        if key in done:
            # The same final can also arrive from the barge-in reserve.
            # Do not consume a newer open segment or cancel its preview.
            return
        done.add(key)
        if len(done) > 64:

            for k in sorted(done)[:len(done) - 64]:
                done.discard(k)
        self._aux_consume(seg)

        side, prov = self._cpu_side_evidence(seg["t0"], seg["t1"],
                                             turn=getattr(self, "turn", 0))
        if not interruption and Channel._cpu_redundant_aux(self, seg, side, prov):
            dlg_log(f"aux repeat: covered {dur:.2f}s ({side}), skipped before CPU decode")
            return
        (text, lang, prob), audio = self._aux_decode(seg, side, prov)
        dur = len(audio) / SR
        dlg_log(f"aux fallback ({self.role}): client-only отрезок {dur:.1f} с "
                f"— один вызов ASR на интервал {key}, сторона {side}/{prov} "
                f"(приватность .166)")
        if not self._owner_live():

            self._aux_rings_clear()
            return

        if not (text or "").strip():

            if (getattr(self, "_aux_owned", False)
                    and getattr(self, "_aux_turn", 0) == getattr(self, "turn", 0)
                    and getattr(self, "_aux_partial_epoch", None) == self.epoch
                    and getattr(self, "_aux_partial_seq0", None)
                    == int(seg["seq0"])):
                text = (self.rec_text or "").strip()
                lang = getattr(self, "rec_lang", None)
                prob = getattr(self, "last_prob", 0.0)
        if not (text or "").strip():
            Channel._aux_preview_done(self, drop=True)

            self.speaking = False
            self._aux_owned = False
            self._aux_turn = 0
            self.rec_text = ""
            self.live_text = ""
            self._aux_partial_seq0 = None
            return
        if text_garbage(text):
            Channel._aux_preview_done(self, drop=True)

            self.speaking = False
            self._aux_owned = False
            self._aux_turn = 0
            self.rec_text = ""
            self.live_text = ""
            self._aux_partial_seq0 = None
            dlg_log(f"aux garbage final ({self.role}): {len(str(text))} знаков "
                    f"— сбой декодера, пузырей нет, время не заявлено "
                    f"(приватность .166)")
            return
        if not self._owner_live():

            dlg_log(f"aux fallback ({self.role}): результат сброшен — "
                    f"владение кончилось")
            self.speaking = False
            self._aux_owned = False
            self._aux_turn = 0
            self.rec_text = ""
            self.live_text = ""
            self._aux_partial_seq0 = None
            return
        try:

            self._claim(seg["t0"], seg["t1"], "aux")

            if not getattr(self, "_aux_owned", False):
                self._begin_turn(time.monotonic(), tref=seg["t0"], blk="b")
                self._aux_owned = True
                self._aux_turn = getattr(self, "turn", 0)
            # A queued fallback may finish after later packets have arrived.
            # Use its own capture bounds through routing, teaching and publication.
            self._aux_iv = (float(seg["t0"]), float(seg["t1"]))
            try:
                self.finish_utt(text, lang, prob, role="client",
                                audio=audio, dur=dur)
                Channel._aux_preview_done(self)
            finally:
                self._aux_iv = None

            self._aux_tag_entry(
                seg, prov, self._pair_voice_verdict(seg["t0"], seg["t1"]))
        except Exception as e:
            Channel._aux_preview_done(self, drop=True)

            self._claims_release(seg["t0"], seg["t1"], "aux")
            self._aux_asr_done.discard(key)
            dlg_log(f"aux fallback: коммит не удался ({e}) — заявка "
                    f"{max(0.05, seg['t1'] - seg['t0']):.1f} с снята, "
                    f"время свободно")
        finally:

            self.speaking = False
            self._aux_owned = False
            self._aux_turn = 0

            self.rec_text = ""
            self.live_text = ""
            self._aux_partial_seq0 = None

    def _stereo_set(self, prof: str):
        ""
        want = (prof == "dual_omni" and self.aux is not None and STC_ON)

        want_ac = (prof in AC_DUAL_PROFS and self.aux is not None
                   and AC_ON)
        strat = prof if AC_PROFILE_FOLLOW else AC_PROFILE
        if want_ac and self.ac is None:
            self.ac = PairEngine(PAIR_CFG, history_s=MAX_TURN + Q_AGE_LAG if cpu_product_mode() else 0.)
            try:
                self.ac.set_profile(strat)
            except Exception:               # noqa: BLE001
                pass
            dlg_log("acengine: пара входов включена — общая шкала, "
                    f"смещение и дрейф (ppm), стратегия {strat}")
        elif want_ac and self.ac is not None:
            try:
                if str(getattr(self.ac, "profile", "")) != strat:
                    self.ac.set_profile(strat)
                    dlg_log(f"acengine: стратегия пары — {strat} "
                            f"(раскладка {prof}): накопления стратегии "
                            f"сброшены, часы сохранены")
            except Exception:               # noqa: BLE001
                pass
        elif not want_ac and self.ac is not None:
            self.ac = None
        if want and self.stereo is None:
            self.stereo = StereoTracker(
                ring_s=float(STC.get("ring_s", 3.0)),
                win_s=float(STC.get("win_s", 0.6)),
                band_lo=float(STC.get("band_lo_hz", 120.0)),
                band_hi=float(STC.get("band_hi_hz", 3600.0)),
                max_lag=int(STC.get("max_lag_samp", 48)),
                noise_ema=float(STC.get("noise_ema", 0.04)),
                learn_ema=float(STC.get("learn_ema", 0.30)),
                min_learn_n=int(STC.get("min_learn_n", 3)),
                align_s=float(STC.get("align_search_s", 0.15)),
                align_min_peak=float(STC.get("align_min_peak", 6.0)),
                align_on=bool(STC.get("align_enable", True)))
            dlg_log("stereo: псевдо-стерео включено — фон и направления "
                    "учатся сами, калибровки нет")
        elif not want and self.stereo is not None:
            self.stereo = None

    def pair_evidence(self, t0: float, t1: float):
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return None, 0.0, "no-engine"
        try:
            return ac.evidence(t0, t1)
        except Exception:
            return None, 0.0, "engine-error"

    @staticmethod
    def _pair_side(role: str) -> str:
        ""
        return "b" if role == "client" else "a"

    def pair_ref(self, role: str, t0: float, t1: float) -> bool:
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return False
        try:
            return bool(ac.add_reference(role, t0, t1))
        except Exception:
            return False

    def pair_learn(self, role: str, t0, t1) -> bool:
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return False
        try:
            return bool(ac.learn_offset(role, t0, t1))
        except Exception:
            return False

    def pair_trace(self, t0: float, t1: float) -> dict:
        ""
        ac = getattr(self, "ac", None)
        if ac is not None:
            try:
                s = ac.summary(t0, t1)
                s["state"] = ac.state()
                s["resample"] = ac.resample_state()
                return s
            except Exception:
                pass
        return {}

    def _coord_ready(self, t1=None) -> bool:
        ""
        if not AC_COORD:
            return False
        ac = getattr(self, "ac", None)
        if ac is None:
            return False
        if getattr(self, "aux", None) is None:
            return False
        if getattr(sess, "mic_profile", None) not in AC_DUAL_PROFS:
            return False
        t1 = float(t1) if t1 is not None else (
            float(getattr(self, "_tref", 0.0)) or time.monotonic())
        try:
            return bool(ac.sync_reliable(t1 - AC_SRC_SPAN, t1))
        except Exception:                   # noqa: BLE001
            return False

    def _src_phrase_open(self) -> bool:
        ""
        if not getattr(self, "speaking", False):
            return False
        return getattr(self, "utt_id", None) is not None

    def _src_trace(self, side: str, conf: float, why: str) -> None:
        ""
        rec = getattr(self, "_src_rec", None)
        if rec is None:
            rec = self._src_rec = deque(maxlen=16)
        rec.append((int(getattr(self, "turn", 0)), str(side), float(conf),
                    str(why), float(getattr(self, "_tref", 0.0))))
        dlg_log(f"src coord ({self.role}): распознаватель кормит вход "
                f"{side}, перевес/уверенность {float(conf):.2f}, {why}")

    def _src_reset(self) -> None:
        ""
        keep_pair = (getattr(self, "_live_clock", False)
                     and getattr(self, "_asr_src", None) == "b"
                     and getattr(self, "_src_head", None) is not None)
        self._src_a_floor = self._pseq if keep_pair else -1
        for name in (("hist", "_buf_t") if keep_pair else ("hist", "_buf_t", "_ppcm")):
            col = getattr(self, name, None)
            if col is not None:
                try:
                    col.clear()
                except Exception:               # noqa: BLE001
                    pass

    def _early_cardioid_input(self, side):
        return (getattr(self, "speaking", False) and getattr(self, "_src_pend", None) == side
                and sess.active and sess.dialog_state == "open" and sess.cust_lang
                and not self._aux_owned and not self.hidden and not self.vis_dead
                and not self.vis and not self.rec_blocks and not self.live_text
                and not self.rec_text and not self.resolved and asr_on_card())

    def _cardioid_lead(self, side, start, direction):
        """A directional input can already contain clear speech before the
        coordinator accumulates enough evidence to select it. Restore only
        inside the normal ring horizon. The claim fence still applies."""
        ac = getattr(self, "ac", None)
        if (not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or (getattr(self, "speaking", False)
                    and not Channel._early_cardioid_input(self, side))
                or direction-start < 2*ac.win_s or not ac.sync_reliable(start, direction)):
            return False
        quality = ac.quality(start, direction)
        here, peer = quality[side], quality["b" if side == "a" else "a"]
        return (quality["windows"] >= ac.min_win and quality["best"] == side
                and here["ok"] and peer["ok"] and not here["clipped"] and not peer["clipped"]
                and here["voiced"] * 512 >= .5 * SR * (direction-start)
                and here["snr_db"] - here["penalty_db"] - peer["snr_db"] >= AC_SRC_GAIN_DB)

    def _src_head_look(self, side: str, t_sw: float,
                       t_hi: float | None = None) -> tuple | None:
        ""
        ring = (getattr(self, "_ppcm", None) if side == "a"
                else getattr(self, "_apcm", None))
        if not ring:
            return None
        t_lo = float(t_sw) - AC_SRC_HEAD_S

        t_up = float(t_sw)
        if t_hi is not None:

            try:

                t_up = float(t_hi)
            except (TypeError, ValueError):
                pass
        d = float(getattr(self, "_src_dir_t", 0.0))
        if d > 0.0:

            if not Channel._cardioid_lead(self, side, t_lo, d):
                t_lo = max(t_lo, d - LEADIN_S)
            elif (Channel._early_cardioid_input(self, side)
                  or (sess.staff_confirmed and sess.voice["staff"]["emb"] is not None
                      and asr_on_card())):
                # A short answer can start before the quality vote has
                # enough measurements. Include up to two extra windows
                # on the same clean lead. Never move the ownership fence.
                earlier = t_lo - min(AC_SRC_HOLD, 2 * self.ac.win_s)
                if Channel._cardioid_lead(self, side, earlier, d):
                    t_lo = earlier
        # The other mic has the same conversation in its ring. On a quick
        # switch even a *fresh* head may start inside the previous bubble.
        # Only carry the contiguous unclaimed suffix. Capture stamps are
        # block ends, so retain the first block strictly after the claim.
        through = float("-inf")
        for claim in tuple(getattr(self, "_claims", ()) or ()):
            start, end, _, _ = Channel._claim_row(claim)
            if start < t_up and end >= t_lo:
                through = max(through, end)
        bl = []
        ts = []
        seqs = []
        floor = getattr(self, "_src_a_floor", -1) if side == "a" else -1
        for it in list(ring):

            if (len(it) >= 4 and int(it[0]) > floor
                    and t_lo <= float(it[1]) < t_up and float(it[1]) > through):
                bl.append(it[2])
                ts.append(float(it[1]))
                seqs.append(int(it[0]))
        if not bl:
            return None

        seq_ok = len(seqs) < 2 or all(
            int(seqs[i + 1]) == int(seqs[i]) + 1
            for i in range(len(seqs) - 1))
        mono_ok = len(ts) < 2 or all(
            float(ts[i + 1]) >= float(ts[i]) for i in range(len(ts) - 1))
        return (bl, float(t_sw), side, ts[0], ts[-1], "switch",
                (max(seqs) if seqs else -1), seq_ok, mono_ok, tuple(ts))

    def _src_head_commit(self, side: str, last_seq: int) -> None:
        ""
        if side != "b" or int(last_seq) < 0:
            return
        if int(getattr(self, "_aux_seen", 0)) < int(last_seq):
            self._aux_seen = int(last_seq)
        if int(getattr(self, "_aux_cur", 0)) < int(last_seq) + 1:
            self._aux_cur = int(last_seq) + 1

    def _retire_b_head(self, sh):
        """Retire only B reservations that the accepted pre-roll already owns."""
        if sh[2] != "b" or not sh[0] or int(sh[6]) < 0:
            return
        hi = int(sh[6])
        lo = hi - len(sh[0]) + 1
        def overlaps(item):
            seg = item["seg"]
            a, b = seg.get("seq0"), seg.get("seq1")
            if "_reserve_tail" in seg:
                b = seg["_reserve_tail"][0]
            return a is not None and b is not None and a <= hi and b >= lo

        def remaining(item):
            if not overlaps(item):
                return item
            # Keep independent speech preceding the switch. The following
            # B blocks already go to the live queue via _on_aux.
            seg = item["seg"]
            end = lo - 1
            if "_reserve_tail" in seg and end >= seg["seq1"]:
                # Only the recoverable part intersects the new head. Retire
                # its overlap without expanding the in-memory reservation.
                prefix = dict(seg)
                prefix.pop("_reserve_tail")
                if end > seg["seq1"]:
                    stamp = Channel._aux_stamp_at(self, end)
                    if stamp is not None:
                        prefix["_reserve_tail"] = end, stamp
                return dict(item, seg=prefix)
            n = lo - seg["seq0"]
            blocks = seg.get("blocks") or []
            if n >= AUX_SEG_MIN and len(blocks) >= n:
                stamp = Channel._aux_stamp_at(self, end)
                if stamp is None:
                    stamp = seg["t0"] + (n - 1) * 512 / SR
                prefix = dict(seg, blocks=blocks[:n], seq1=end, t1=min(seg["t1"], stamp))
                prefix.pop("_reserve_tail", None)
                return dict(item, seg=prefix)
            return None

        self._aux_res = [part for x in getattr(self, "_aux_res", [])
                         if (part := remaining(x)) is not None]
        cand = getattr(self, "_aux_cand", None)
        if cand:
            self._aux_cand = remaining(cand)
        ctx = getattr(self, "_aux_ctx", None)
        if ctx and any(lo <= r[0] <= hi for r in ctx):
            self._aux_ctx = [r for r in ctx if r[0] > hi]
            self._aux_runq = self._aux_part = 0

    def _src_head_take(self, side: str, t_sw: float,
                       t_hi: float | None = None) -> tuple | None:
        ""
        sh = self._src_head_look(side, t_sw, t_hi)
        if sh is not None:
            self._src_head_commit(side, sh[6])
        return sh

    def _cap_put(self, t_cap: float, block, side: str, gen=None) -> int:
        ""
        lk = getattr(self, "_qlock", None)

        def _one():
            self._cap_put_n = int(getattr(self, "_cap_put_n", 0)) + 1
            n = self._cap_put_n
            cur = int(getattr(self, "_src_gen", 0))

            g = cur if gen is None else int(gen)
            if (str(side) != str(getattr(self, "_asr_src", "a"))
                    or g != cur):

                self._cap_late_n = int(getattr(self, "_cap_late_n", 0)) + 1
            self.q.put_nowait((t_cap, n, str(side), block, g))
            return n

        if lk is None:
            return _one()
        with lk:
            return _one()

    def _q_route_keep(self, it, gen, t_sw) -> bool:
        ""
        try:
            L = len(it)
        except TypeError:

            return False
        if not (L >= 4 and str(it[2]) == str(gen[0])):
            return False
        g = None
        if L >= 5:
            try:
                g = int(it[4])
            except (TypeError, ValueError):
                g = None
        if g is None:
            return True
        if g == int(gen[1]):
            return True
        try:
            t0 = float(it[0])
        except (TypeError, ValueError):
            return False
        try:
            return t0 >= float(t_sw)
        except (TypeError, ValueError):
            return True

    def _src_q_hi(self, side: str, gen=None, t_sw=None) -> float:
        ""
        _q = getattr(self, "q", None)
        if _q is None:
            return time.monotonic()

        route = getattr(_q, "route_prefix", None)
        if route is not None and gen is not None and t_sw is not None:
            hit = route(side, gen, t_sw, False)
            if hit is not None:
                return hit[0] if hit[0] is not None else time.monotonic()
        lk = getattr(_q, "mutex", None)
        if lk is None:
            items = list(_q.queue)
        else:
            with lk:
                items = list(_q.queue)
        for it in items:
            if it is None:  # Stop is a barrier for both peek and drain.
                break

            try:
                L = len(it)
            except TypeError:
                continue
            if gen is None:
                if L >= 4 and str(it[2]) == side:
                    try:
                        return float(it[0])
                    except (TypeError, ValueError):
                        pass
                continue
            if self._q_route_keep(it, (side, gen), t_sw):
                try:
                    return float(it[0])
                except (TypeError, ValueError):
                    pass
        return time.monotonic()

    def _src_seam_ok(self, sh, tref: float):
        ""
        # After a held switch the ring can contain the previous speaker.
        # A full pause plus an already claimed head is not a continuation.
        if len(sh) >= 6 and sh[5] == "switch" and float(tref) - sh[4] >= SILENCE_END:
            for claim in list(getattr(self, "_claims", ()) or ()):
                start, end, owner, _ = Channel._claim_row(claim)
                if (owner == "primary" and start <= sh[3] and end >= sh[4] - max(.25, SILENCE_END)
                        and end > sh[3]):
                    return False, "previous utterance already covered"
        ed = getattr(self, "_src_edge", None)
        if not ed:
            return True, ""
        try:
            e_side = str(ed[0])
            e_gen = int(ed[2])
        except (TypeError, ValueError, IndexError):
            return True, ""
        try:
            h_side = str(sh[2])
        except (TypeError, ValueError, IndexError):
            return True, ""
        if e_side != h_side:
            return False, f"голова {h_side}, метка перехода {e_side}"
        try:
            tgen = int(getattr(self, "_turn_gen", 0) or 0)
        except (TypeError, ValueError):
            return True, ""
        if tgen < e_gen:
            return False, (f"пузырь из блока поколения {tgen}, переход "
                           f"поколения {e_gen}")
        return True, ""

    def _src_early_ok(self, side: str, tref: float) -> bool:
        ""
        return self._src_early_prep(side, tref) is not None

    def _last_delivered_t(self):
        ""
        bt = getattr(self, "_buf_t", None)
        try:
            if bt:
                for x in reversed(list(bt)):
                    if x is not None:
                        return float(x)
        except (TypeError, ValueError):
            pass
        t = getattr(self, "_tref", None)
        try:
            return None if t is None else float(t)
        except (TypeError, ValueError):
            return None

    def _src_early_prep(self, side: str, tref: float):
        ""
        if getattr(self, "aux", None) is None:
            return None
        pend = getattr(self, "_src_pend", None)

        def _no(why):

            dlg_log(f"src early ({self.role}): пузырь не снимается — {why}")
            return None
        if pend is None or pend != side:
            return _no("нет запроса на этот вход")
        if int(getattr(self, "_src_aborted", -1)) == int(getattr(self, "turn", 0)):
            return _no("этот пузырь уже снимали")
        if not self._src_pend_ok(float(tref), side):
            return _no("перевес не подтверждён сейчас")
        d = float(getattr(self, "_src_dir_t", 0.0))
        cap = float(getattr(self, "turn_cap", 0.0) or 0.0)
        if d <= 0.0 or cap <= 0.0:
            return _no(f"часов нет: dir {d:.2f} пузырь {cap:.2f}")
        if cap < d - LEADIN_S:
            return _no(f"пузырь начался до перевеса: {cap:.2f} < {d:.2f}")

        # The consumer increments the generation before draining. A late
        # callback may already have tagged an older packet with the current
        # generation. Preview exactly the route that the drain will keep.
        next_gen = int(getattr(self, "_src_gen", 0)) + 1
        hi = self._src_q_hi(side, next_gen, float(tref))
        head = self._src_head_look(side, float(tref), hi)
        if not head or not head[0]:
            return _no(f"головы нет: tref {float(tref):.2f} dir {d:.2f}")
        if len(head) >= 8 and not head[7]:
            return _no("голова лоскутная: seq идут не подряд (дыра, "
                       "повтор или перестановка)")
        if len(head) >= 9 and not head[8]:
            return _no("часы головы не монотонны: метки захвата убывают")
        if float(head[3]) > cap + 0.25:
            return _no(f"голова позже пузыря: {float(head[3]):.2f} > "
                       f"{cap + 0.25:.2f}")
        if float(head[4]) < cap - 0.5:

            return _no(f"голова не дотягивается до начала пузыря: кончается "
                       f"{float(head[4]):.2f}, пузырь с {cap:.2f}")

        _last = self._last_delivered_t()
        if _last is not None and float(head[4]) < _last - SRC_HEAD_END_TOL_S:
            return _no(f"голова не доходит до конца переданного звука: "
                       f"кончается {float(head[4]):.2f}, последний переданный "
                       f"блок {_last:.2f}")

        return (head, hi)

    def _src_abort_turn(self, side: str, tref: float) -> None:
        ""
        uid = getattr(self, "utt_id", None)
        _end_preview(self)
        self._src_aborted = int(getattr(self, "turn", 0))
        # A source switch can replace an auxiliary preview before VAD
        # cancels it. Retire just that owner, not a queued independent
        # reply. A stale auxiliary ID would otherwise block every later
        # block of the primary turn, including its final silence.
        if getattr(self, "_aux_owned", False) and getattr(self, "_aux_turn", None) == self._src_aborted:
            self._aux_owned = False
            self._aux_turn = 0
            self._aux_partial_seq0 = None

        fin = uid is not None and uid in sess.final_ids
        if uid and not fin:
            with sess.lock:
                sess.dropped.add(uid)
            hub.broadcast({"type": "dropped", "id": uid})
            hub.broadcast({"type": "listen", "chan": self.role, "id": uid,
                           "on": False})
            MT_CH.pop(uid, None)
        elif fin:
            dlg_log(f"src switch ({self.role}): реплика уже финализирована — "
                    f"с экрана не снимаем, переход исполняем")
        self.speaking = False
        self.buf.clear()
        self.buf_n = 0
        bt = getattr(self, "_buf_t", None)
        if bt is not None:
            try:
                bt.clear()
            except Exception:               # noqa: BLE001
                pass
        self.spans = []
        self._sp_open = None
        self._sp_paused = False
        self._sil_n = 0
        self.rec_text = ""
        self.live_text = ""
        self._drop_tail = None
        dlg_log(f"src switch ({self.role}): пузырь снят — открыт на входе "
                f"{getattr(self, '_asr_src', 'a')}, перевес входа {side}; "
                f"ф{int(getattr(self, 'turn', 0))}, начало речи нового входа "
                f"вернём в новый пузырь")

    def _src_switch(self, side: str, conf: float, why: str,
                    tref: float) -> bool:
        ""
        if side not in ("a", "b"):
            return False
        if side == getattr(self, "_asr_src", "a"):
            return False
        # A switch cannot replay more than the source ring. Above that
        # limit the queue can contain an entire reply and a pause. Drain
        # those through VAD first. Shorter queues still use the seam checks.
        q = getattr(self, "q", None)
        if (why != "capture-stalled" and q is not None and cpu_product_mode()
                and sess.mic_profile == "dual_omni" and q.qsize()*512 > AC_SRC_HEAD_S*SR):
            return False
        prep = None
        if self._src_phrase_open():

            prep = self._src_early_prep(side, float(tref))
            if prep is None:
                return False
            self._src_abort_turn(side, float(tref))

        def _route():
            self._asr_src = side

            self._src_n = int(getattr(self, "_src_n", 0)) + 1
            self._src_sw_t = float(tref)

            self._src_gen = int(getattr(self, "_src_gen", 0)) + 1

        _lk = getattr(self, "_qlock", None)
        if _lk is None:
            _route()
        else:
            with _lk:
                _route()

        self._dbuf = np.zeros(0, dtype=np.float32)
        dg = getattr(self, "dgate", None)
        if dg is not None and callable(getattr(dg, "reset", None)):
            try:
                dg.reset()
            except Exception:               # noqa: BLE001
                pass

        _q = getattr(self, "q", None)
        _hi = None
        _drained = 0
        if prep is not None:
            head_p, _hi = prep
            self._src_head = head_p
        else:
            if _q is not None:

                _hi = self._src_q_hi(side,
                                    int(getattr(self, "_src_gen", 0)),
                                    float(tref))

            self._src_head = self._src_head_look(side, float(tref), _hi)

        _hd = self._src_head
        self._src_edge = (side, int(_hd[6]) if _hd and len(_hd) >= 7 else -1,
                          int(getattr(self, "_src_gen", 0)),
                          float(_hi) if _hi is not None else None)
        if _q is not None:

            dp = getattr(_q, "drain_prefix", None)
            if callable(dp):

                _gnew = int(getattr(self, "_src_gen", 0))
                _tsw = float(getattr(self, "_src_sw_t", tref) or tref)

                def _old(it):

                    return it is not None and not self._q_route_keep(it, (side, _gnew), _tsw)

                route = getattr(_q, "route_prefix", None)
                hit = route(side, _gnew, _tsw, True) if route is not None else None
                _drained = hit[1] if hit is not None else len(dp(_old))
            else:

                dlg_log(f"src drain ({self.role}): очередь без "
                        f"drain_prefix — префикс не трогаем")

        _h = self._src_head
        try:
            _hrs = f"{_h[3]:.2f}..{_h[4]:.2f}" if _h else "нет"
            _hs = f"{_hi:.2f}" if _hi is not None else "нет"
            dlg_log(f"src head ({self.role}): вход {side}, голов "
                    f"{0 if not _h else len(_h[0])} бл · часы {_hrs} · "
                    f"tref {float(tref):.2f} · до {_hs}")
            dlg_log(f"src drain ({self.role}): снято {_drained} блоков "
                    f"прежнего входа из очереди")
        except Exception:                    # noqa: BLE001
            pass
        self._src_dir = None
        self._src_dir_t = 0.0
        self._src_pend = None
        self._src_reset()
        self._src_trace(side, conf, why)
        return True

    def _src_quality(self, ac, t0: float, t1: float) -> dict:
        ""
        q = ac.quality(float(t0), float(t1))
        rs = getattr(self, "_src_q_reason", None)
        if rs is None:
            rs = self._src_q_reason = {}
        out = {}
        for side in ("a", "b"):
            s = q.get(side) or {}
            rs[side] = s.get("reason")
            snr = s.get("snr_db")
            if not s.get("ok") or snr is None:

                out[side] = None
                continue
            penalty = (float(s.get("penalty_db", 0.))
                       if all((q.get(k) or {}).get("ok") for k in ("a", "b")) else 0.)
            out[side] = (float(snr) - penalty, int(s.get("voiced") or 0),
                         int(s.get("clipped") or 0))
        return out

    def _pair_cost(self) -> dict:
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return {}
        try:
            return ac.cost()
        except Exception:                   # noqa: BLE001
            return {}

    def _src_pend_ok(self, tref: float, pend: str) -> bool:
        ""
        ac = getattr(self, "ac", None)
        cur = getattr(self, "_asr_src", "a")

        t_m, _stale = self._src_horizon(ac, float(tref))
        if _stale:
            self._src_reason = "stale"
            return False

        try:
            _tv = ac.last_voiced_t(pend, t_m, AC_SRC_PEND_S + AC_SRC_SPAN)
        except Exception:                   # noqa: BLE001
            _tv = None
        _te = float(_tv) if _tv is not None else t_m
        # A delayed vote for a closer channel often refers to the reply
        # we just finished. Wait for fresh evidence on that side. During
        # a live transfer its old audio can still be the desired lead-in.
        if (_tv is not None and isinstance(ac, PairEngine) and ac.profile == "dual_cardioid"
                and not self._src_phrase_open() and asr_on_card()
                and any(c[2] == "primary" and c[0] <= _te <= c[1]
                        for c in (getattr(self, "_claims", None) or ()))):
            self._src_reason = "covered"
            return False
        try:
            qual = self._src_quality(ac, _te - AC_SRC_SPAN, _te)
        except Exception:                   # noqa: BLE001
            return True
        pq = qual.get(pend)
        if pq is None:
            self._src_reason = (getattr(self, "_src_q_reason", None)
                                or {}).get(pend)
            return False
        if pq[2] > 0:
            return False
        if pq[1] < AC_SRC_MIN_FR:
            return False
        cq = qual.get(cur)
        gain = pq[0] if cq is None else pq[0] - cq[0]
        return gain >= AC_SRC_GAIN_DB

    def _src_tick(self, tref: float = None) -> None:
        ""
        self._src_coord(time.monotonic() if tref is None else float(tref))

    def _src_horizon(self, ac, t_wall: float) -> tuple:
        ""
        try:
            last = ac.last_window_t() if ac is not None else None
        except Exception:                   # noqa: BLE001
            return float(t_wall), False
        if last is None:
            return float(t_wall), False
        t = min(float(t_wall), float(last))
        return t, (float(t_wall) - t) > AC_SRC_STALE_S

    def _src_coord(self, tref: float) -> None:
        ""
        t_wall = float(tref)
        # Never force a return to a stalled primary during recovery.
        failed = getattr(self, "_stalled_inputs", ())
        if failed:
            self._src_dir = self._src_pend = None
            cur = getattr(self, "_asr_src", "a")
            if cur in failed and not self._src_phrase_open():
                alt = "b" if cur == "a" else "a"
                if alt not in failed and self._input_states.get(alt, ("",))[0] == "ok":
                    self._src_switch(alt, 0., "capture-stalled", tref)
            return

        t_m, _stale = self._src_horizon(getattr(self, "ac", None), t_wall)
        if not self._coord_ready(t_m):

            self._src_dir = None
            self._src_dir_t = 0.0
            self._src_pend = None
            if getattr(self, "_asr_src", "a") != "a":
                self._src_switch("a", 0.0, "coord-off", tref)
            return
        if t_wall - float(getattr(self, "_src_t", 0.0)) < AC_WIN_S:
            return
        _prev_t = float(getattr(self, "_src_t", 0.0))
        self._src_t = t_wall

        if _prev_t > 0.0:
            self._src_act_s = float(getattr(self, "_src_act_s", 0.0)) \
                + min(2.0, t_wall - _prev_t)
        if _stale:

            self._src_dir = None
            self._src_dir_t = 0.0
            self._src_pend = None
            self._src_reason = "stale"
            return
        cur = getattr(self, "_asr_src", "a")
        pend = getattr(self, "_src_pend", None)
        if pend is not None:
            if pend == cur:
                self._src_pend = None
            elif tref - float(getattr(self, "_src_pend_t", 0.0)) \
                    > AC_SRC_PEND_S:

                self._src_pend = None
            elif not self._src_phrase_open():

                if not self._src_pend_ok(tref, pend):
                    self._src_pend = None
                    self._src_dir = None
                    self._src_dir_t = 0.0
                    self._src_reason = "pend-stale"
                    return
                self._src_switch(pend, float(getattr(self, "_src_pend_c",
                                                     0.0)), "held", tref)
                return
            else:

                self._src_switch(pend, float(getattr(self, "_src_pend_c",
                                                     0.0)), "held", tref)
                return
        ac = getattr(self, "ac", None)
        try:
            qual = self._src_quality(ac, t_m - AC_SRC_SPAN, t_m)
        except Exception:                   # noqa: BLE001
            return
        cur_q = qual.get(cur)
        cand = "b" if cur == "a" else "a"
        cand_q = qual.get(cand)
        if cand_q is None:

            self._src_reason = (getattr(self, "_src_q_reason", None)
                                or {}).get(cand)
            self._src_dir = None
            self._src_dir_t = 0.0
            return
        if cand_q[2] > 0:

            self._src_dir = None
            self._src_dir_t = 0.0
            return
        if cand_q[1] < AC_SRC_MIN_FR:

            self._src_dir = None
            self._src_dir_t = 0.0
            return
        if cur_q is None:

            gain = cand_q[0]
        else:
            gain = cand_q[0] - cur_q[0]
        if gain < AC_SRC_GAIN_DB:

            self._src_dir = None
            self._src_dir_t = 0.0
            return
        if cand != getattr(self, "_src_dir", None):
            self._src_dir = cand
            self._src_dir_t = tref
        if tref - float(getattr(self, "_src_dir_t", 0.0)) < AC_SRC_HOLD:
            return
        sw = float(getattr(self, "_src_sw_t", 0.0))
        if sw > 0.0 and tref - sw < AC_SRC_HOLD:
            return

        self._src_pend = cand
        self._src_pend_t = tref
        self._src_pend_c = float(gain)
        self._src_switch(cand, float(gain), "gain", tref)

    def _role_for_input(self, inp: str) -> str:
        ""
        ac = getattr(self, "ac", None)
        r = None
        if ac is not None:
            try:
                r = ac.role_for_side(inp)
                if r is None:
                    other = ac.role_for_side("b" if inp == "a" else "a")
                    if other in ("staff", "client"):
                        r = "client" if other == "staff" else "staff"
            except Exception:               # noqa: BLE001
                r = None
        if r in ("staff", "client"):
            return str(r)
        return "staff" if inp == "a" else "client"

    def _pair_role(self):
        ""
        if not getattr(self, "shared", False):
            return None
        ac = getattr(self, "ac", None)
        if ac is None:
            return None
        t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
        t1 = getattr(self, "_tref", 0.0) or time.monotonic()
        try:
            if not ac.sync_reliable(t0, t1):
                return None
            side, conf, _why = ac.evidence(t0, t1)
        except Exception:                   # noqa: BLE001
            return None
        if side is None or (conf or 0.0) < SIDE_TRANSLATE_CONF:
            return None
        try:
            # A single calibrated position on unlike inputs does not
            # identify the speaker. Overriding the language role here used
            # to erase its clean verification span as "lang_conflict".
            if isinstance(ac, PairEngine) and ac.uncalibrated_shift(t0, t1):
                return None
            role = ac.role_for_side(str(side))
        except Exception:                   # noqa: BLE001
            role = None
        return role if role in ("staff", "client") else None

    def _pair_diffuse(self, dump: dict = None) -> bool:
        ""
        ac = getattr(self, "ac", None)
        if ac is None:
            return False
        t0 = getattr(self, "turn_cap", 0.0) or self.turn_start

        t1 = float(getattr(self, "_tref", 0.0) or 0.0)
        if t1 <= float(t0):
            t1 = float(getattr(self, "turn_cap", 0.0) or 0.0)
        if t1 <= float(t0):
            if dump is not None:
                dump["sync"] = False
                dump["code"] = "no-channel-time"
            return False
        try:
            ok_sync = bool(ac.sync_reliable(t0, t1))
            s = ac.summary(t0, t1)
        except Exception:                   # noqa: BLE001
            ok_sync, s = False, None
        if dump is not None:
            dump["sync"] = ok_sync
            if not ok_sync:
                try:

                    dump["code"] = ac.sync_code(t0, t1)
                except Exception:           # noqa: BLE001
                    pass

        if not ok_sync:
            return False
        if not isinstance(s, dict):
            return False
        lv = s.get("level") or {}
        vd = s.get("voiced") or {}
        try:
            la = float(lv.get("a"))
            lb = float(lv.get("b"))
            va = int(vd.get("a") or 0)
            vb = int(vd.get("b") or 0)
        except (TypeError, ValueError):
            return False
        if dump is not None:
            dump.update(la=la, lb=lb, va=va, vb=vb, corr=s.get("corr"),
                        sim=s.get("sim"), direction=s.get("direction"))
        if va < AC_DIFFUSE_VOICED or vb < AC_DIFFUSE_VOICED:
            return False

        snr = s.get("snr") or {}
        if dump is not None:
            dump.update(snr_a=snr.get("a"), snr_b=snr.get("b"))
        if abs(la - lb) > AC_DIFFUSE_DB:
            return False

        if dump is not None:
            dump["sim_used"] = s.get("sim")
        try:
            strong = float(s.get("corr")) >= AC_DIFFUSE_CORR
        except (TypeError, ValueError):
            strong = False
        if not strong:
            return False
        if s.get("direction") in ("a", "b"):
            return False
        return True

    def _pair_level(self) -> int:
        ""
        with sess.lock:
            vp = (sess.voice["staff"]["emb"] is not None
                  or sess.voice["client"]["emb"] is not None)
        if not vp:
            return 0
        ac = getattr(self, "ac", None)
        if ac is None:
            return 1
        try:
            cal = ac.calib()
        except Exception:                   # noqa: BLE001
            return 1
        try:
            mapped = bool(ac.state().get("role_side"))
        except Exception:                   # noqa: BLE001
            mapped = False
        t1 = float(getattr(self, "_tref", 0.0)) or time.monotonic()
        try:
            sync_ok = bool(ac.sync_reliable(t1 - AC_SRC_SPAN, t1))
        except Exception:                   # noqa: BLE001
            sync_ok = False
        if not sync_ok or not cal.get("ready"):

            return 1
        if mapped:
            return 3
        return 2

    def _tx_positive_grounds(self, sp_info, lang, prob) -> bool:
        ""
        if not (lang is not None and prob is not None
                and norm_lang(lang) == norm_lang(sess.staff_lang)
                and float(prob or 0.0) >= LANG_GATE):
            return False
        sp = sp_info or {}
        if "spans" in sp and "secs" not in sp:
            sp = Channel._span_info(sp)
        if sp.get("src") == "spans":
            return bool(sp.get("ok")) \
                and float(sp.get("secs") or 0.0) >= SPEAKER_MIN_UTT
        # A fallback tail without isolated speech cannot turn the staff
        # language alone into positive evidence. Other witnesses still count.
        return not (getattr(self, "_aux_iv", None) and not cpu_product_mode())

    def _teach_positive_grounds(self, role, lang, prob, sp_info) -> bool:
        ""
        want = sess.staff_lang if role == "staff" else sess.cust_lang
        if not (lang is not None and want
                and norm_lang(lang) == norm_lang(want)):
            return False
        if float(prob or 0.0) < LANG_GATE:
            return False
        sp = sp_info or {}
        if "spans" in sp and "secs" not in sp:
            sp = Channel._span_info(sp)
        if sp.get("src") == "spans":
            return bool(sp.get("ok")) \
                and float(sp.get("secs") or 0.0) >= SPEAKER_MIN_UTT
        return not (getattr(self, "_aux_iv", None) and not cpu_product_mode())

    def _soft_pair_teach(self, role, lang, prob, sp_info) -> None:
        ""
        ac = getattr(self, "ac", None)
        if ac is None or getattr(self, "quiet_rescued", False):
            return
        if getattr(self, "_tiny_assisted", False):
            return  # A side-assisted transcript cannot train the same side detector.
        if getattr(self, "_taught_utt", None) == self.utt_id:
            return
        # A tentative translation must not set the second position unless the
        # near speaker supplied a clean, independently verified sample.
        if (role == "staff" and speaker is not None and not sess.staff_confirmed
                and isinstance(ac, PairEngine) and ac.profile == "dual_omni"
                and set(ac._centers()) == {"client"}):
            check = sess._staff_check
            if not check or check[0] != self.utt_id:
                return
        self._taught_utt = self.utt_id
        try:
            r0, r1 = getattr(self, "_aux_iv", None) or (
                getattr(self, "turn_cap", 0.0) or self.turn_start,
                getattr(self, "_tref", 0.0) or time.monotonic())
            ok_t, tcode = ac.teach_ok(r0, r1)
            if isinstance(ac, PairEngine) and tcode in ("sync:unsync", "sync:capture-gap"):
                return  # neither a language nor a voice match repairs missing PCM
            soft = (not ok_t) \
                and str(tcode).startswith(AC_TEACH_SOFT)
            if soft and not self._teach_positive_grounds(
                    role, lang, prob, sp_info):
                key = f"teach-soft:{tcode}"
                with sess.lock:
                    sess.tx_refus[key] = \
                        int(sess.tx_refus.get(key, 0)) + 1
                dlg_log(f"pair teach ({self.utt_id}): мягкий код "
                        f"{tcode} — положительных оснований нет, "
                        f"урок не берём")
            elif ok_t or soft:
                if not ac.add_reference(role, r0, r1):
                    return
                ac.learn_offset(role, r0, r1)
                if soft:
                    key = f"teach-soft:{tcode}"
                    with sess.lock:
                        sess.tx_refus[key] = \
                            int(sess.tx_refus.get(key, 0)) + 1
                    dlg_log(f"pair teach ({self.utt_id}): МЯГКИЙ урок — "
                            f"{tcode} (основания: язык роли + "
                            f"подтверждение декадера + устойчивая речь)")
            else:
                dlg_log(f"pair teach ({self.utt_id}): опора пропущена — "
                        f"{tcode}")
        except Exception:                   # noqa: BLE001
            pass

    def _tx_refuse(self, ev) -> None:
        ""
        r = str(ev[-1]) if ev else "?"
        r = r.split(":")[0].split("/")[0]
        with sess.lock:
            sess.tx_refus[r] = int(sess.tx_refus.get(r, 0)) + 1

    def shutdown(self):

        dn = getattr(self, "_done_n", 0)
        if dn >= 50 and getattr(self, "_t0", 0.0):
            aud_s = dn * 512 / SR
            wall_s = max(1e-3, time.monotonic() - self._t0)
            dlg_log(f"asr путь ({self.role}): прочитано {aud_s:.1f} с звука за "
                    f"{wall_s:.1f} с ({aud_s / wall_s:.2f}× реального времени)")

            dlg_log(f"цена канала ({self.role}): диаризация "
                    f"{getattr(self, '_diar_cost', 0.0):.1f} с на "
                    f"{getattr(self.diar, 'device', 'нет')}, читки "
                    f"распознавателя {_ASR_COST:.1f} с на "
                    f"{getattr(asr, 'device', 'нет')}, сверки голоса "

                    f"{getattr(self, '_lock_cost', 0.0):.1f} с "
                    f"({getattr(self, '_lock_calls', 0)} вызовов замка на "
                    f"{getattr(speaker, 'device', 'нет')}), шаг канала "
                    f"{getattr(self, '_step_cost', 0.0):.1f} с за {wall_s:.1f} с "
                    f"стенда, страйков сторожа "
                    f"{getattr(self, '_gov_strikes', 0)}, режим диара "
                    f"{getattr(self.diar, 'streaming_mode', 'нет')}")
        self.stop_evt.set()
        self._cap_overlap = None
        self._resume_prev = self._resume_plan = None

        self.ac = None

        try:
            self.q.put_nowait(None)
        except Exception:                   # noqa: BLE001
            pass
        release(self.cap, self.key)
        if self.acap is not None:
            release(self.acap, self.akey)

        th = getattr(self, "thread", None)
        if (th is not None and th.is_alive()
                and th is not threading.current_thread()):
            th.join(3.0)
        if th is None or not th.is_alive():
            for name in ("diar", "vad"):
                eng = getattr(self, name, None)
                fn = getattr(eng, "close", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            self.diar = None
            self.vad = None
            self.stereo = None

            for _dq in (getattr(self, "_apcm", None),
                        getattr(self, "_ppcm", None),
                        getattr(self, "_pq", None),
                        getattr(self, "_aq", None)):
                if _dq is not None:
                    _dq.clear()

            for _nm in ("_claims", "_src_rec"):
                _c = getattr(self, _nm, None)
                if _c is not None:
                    _c.clear()
            self._side_obs = {}
            self._side_last = (None, 0.0, None)
            _q = getattr(self, "q", None)
            if hasattr(_q, "trim_to"):
                _q.trim_to(0)
            elif _q is not None:
                try:
                    while True:
                        _q.get_nowait()
                except queue.Empty:
                    pass
            Channel._clear_turn_audio(self)

    # ------------------------------------------------------------------
    def _clear_turn_audio(self):
        # Release even when stop interrupts an in-flight decode and join times out.
        for key in ("buf", "_buf_t", "_buf_v", "hist"):
            frames = getattr(self, key, None)
            if hasattr(frames, "clear"):
                frames.clear()
        self.buf_n = self.voiced_n = 0
        self._drop_tail = self._src_head = self._cap_overlap = None
        Channel._forget_tiny_opening(self)
        self._reply_check_at = self._reply_matched_at = None
        self._cpu_caption_text = ""
        self._cpu_probe = self._cpu_spoken_end = None

    def run(self):
        try:
            self._run_loop()
        except Exception as e:
            import traceback
            traceback.print_exc()
            notice("chan_error", r=("shared" if self.shared else self.role), e=e)
        finally:
            _end_preview(self)
            Channel._clear_turn_audio(self)

    def _watch_inputs(self):
        now = time.monotonic()
        if now < getattr(self, "_input_check", 0.):
            return
        self._input_check = now + .5
        prev = getattr(self, "_resume_prev", None)
        if prev and (self._tref - prev["start"] > 11. or
                     (not self.speaking and (self._tref - prev["end"] > RESUME_GAP or
                                             (now - prev["made"] > 4 and self.q.empty())))):
            self._resume_prev = None
        states = self.__dict__.setdefault("_input_states", {})
        for side, attr in (("a", "cap"), ("b", "acap")):
            cap = getattr(self, attr, None)
            if cap is None or hasattr(cap, "eof") or not hasattr(cap, "health"):
                continue
            h = cap.health()
            if "last_block" not in h:
                continue
            self._live_monitored = True
            last = h["last_block"] or self._t0
            signal = h["last_signal"] or self._t0
            status = ("mic_stalled" if now - last >= MIC_SILENT_S else
                      "mic_zero" if now - signal >= MIC_ZERO_S else "ok")
            state = (status, h["device"], h["reopens"], bool(h["callback_errors"]))
            if states.get(side) == state:
                continue
            states[side] = state
            label = f"{side.upper()} · {h['device']} · {h['path']}"
            dlg_log(f"mic {label} {status} restarts={h['reopens']} errors={h['callback_errors']}")
            if status == "mic_stalled":
                notice(status, s=int(MIC_SILENT_S), d=label)
            elif status == "mic_zero":
                notice(status, d=label)
            elif h["switched"]:
                notice("mic_switched", p=label)
        self._stalled_inputs = {k for k, state in states.items() if state[0] == "mic_stalled"}
        if (getattr(self, "_asr_src", "a") in self._stalled_inputs and
                self.q.empty() and self.speaking and self.buf_n):
            self.do_final()

    def _watch_switch(self):
        ""
        if getattr(self, "_live_monitored", False) or getattr(self, "_sw_told", False):
            return
        h = getattr(self.cap, "health", lambda: {})()
        if not h.get("switched"):
            return
        self._sw_told = True
        notice("mic_switched", p=h.get("path") or "?")
        dlg_log(f"mic ({self.role}): пересел на #{h.get('device')} "
                f"{h.get('path') or '?'} — прежний путь молчал")

    def _watch_silence(self):
        ""
        tm = time.monotonic()
        if getattr(self, "_live_monitored", False):
            return
        got = int(getattr(self, "_got_n", 0))
        last = float(getattr(self, "_t_last_block", 0.0))
        stalled = last > 0.0 and tm - last > MIC_SILENT_S
        if got == 0:
            if tm - getattr(self, "_t0", tm) < MIC_SILENT_S:
                return
        elif stalled:

            pass
        elif got * BLOCK / SR < MIC_ZERO_S:
            return
        if tm - getattr(self, "_silent_t", 0.0) < 10.0:
            return
        self._silent_t = tm
        h = getattr(self.cap, "health", lambda: {})()
        note = mic_access_note()
        mode = h.get("path") or "?"
        tries = "; ".join(str(x) for x in (h.get("attempts") or []))
        extra = f" · перепробовано: {tries}" if tries else ""
        if int(h.get("blocks") or 0) == 0:
            notice("mic_silent", s=int(MIC_SILENT_S), d=note)
            dlg_log(f"mic ({self.role}): блоков нет {MIC_SILENT_S:.0f} с — "
                    f"поток {mode}, {note or 'доступ к микрофону разрешён'}{extra}")
        elif stalled:
            dead = not bool(getattr(self.cap, "is_alive", lambda: True)())
            notice("mic_stalled", s=int(MIC_SILENT_S), d=note)
            dlg_log(f"mic ({self.role}): поток замолчал {MIC_SILENT_S:.0f} с — "
                    f"{'нитка закрылась' if dead else 'блоков нет'}, поток "
                    f"{mode}, {note or 'доступ к микрофону разрешён'}{extra}")
        elif float(h.get("peak") or 0.0) <= 0.0:
            notice("mic_zero", d=note)
            dlg_log(f"mic ({self.role}): блоки есть, пик 0.0 дБ — поток "
                    f"{mode}, {note or 'доступ к микрофону разрешён'}{extra}")

    def _handle_input_gap(self, src, t_cap):
        gaps = getattr(self, "_capture_gaps", {}).get(src)
        lost = 0
        while gaps and gaps[0][0] <= t_cap:
            _, dropped, generation = gaps.popleft()
            if generation == self._src_gen:
                lost += dropped
        if lost and src == getattr(self, "_asr_src", "a"):
            if self.speaking and self.buf_n:
                self.do_final()
            self._reset_after_gap(lost)

    def _run_loop(self):
        self._t0 = time.monotonic()
        while not self.stop_evt.is_set():
            if getattr(sess, "tiny_opening", None) is not None:
                self._retry_tiny_opening()
            Channel._watch_inputs(self)
            try:
                got = self.q.get(timeout=0.2)
                if got is None:

                    break
                bgen = None
                if len(got) == 3:
                    t_cap, pseq, raw = got
                    src = "a"
                elif len(got) >= 5:
                    # Generation distinguishes late A after A→B→A.
                    t_cap, pseq, src, raw, bgen = got[0], got[1], got[2], \
                        got[3], got[4]
                else:
                    t_cap, pseq, src, raw = got
            except queue.Empty:
                if self.stop_evt.is_set():
                    break
                self._watch_switch()
                self._watch_silence()
                self._aux_fallback()
                self._src_tick()
                continue
            Channel._handle_input_gap(self, src, t_cap)
            self._got_n = int(getattr(self, "_got_n", 0)) + 1
            self._t_last_block = time.monotonic()
            qn = self.q.qsize()
            overload = qn > BACKLOG_WARN
            if cpu_product_mode() or getattr(self, "_catchup_after_final", False):
                if qn <= BACKLOG_WARN:
                    self._catchup_after_final = False
                overload = Channel._cpu_must_trim(self, qn, self._t_last_block)
            if overload:
                tm = time.monotonic()
                if tm - getattr(self, "_lag_t", 0.0) > 10.0:
                    self._lag_t = tm
                    note_lag(tm, getattr(self, "epoch", None))
                    dlg_log(f"lag ({self.role}): в очереди {qn} блоков "
                            f"({qn * 512 / SR:.1f} с звука) — "
                            f"распознавание отстаёт; протухший звук "
                            f"сброшен (keep {BACKLOG_TRIM})")
            if len(raw) == 512:

                self._done_n = getattr(self, "_done_n", 0) + 1
                t0 = time.perf_counter()
                if self.dgate is not None:

                    filtered = self.dgate.process(raw)
                    self._dbuf = (np.concatenate((self._dbuf, filtered))
                                  if self._dbuf.size else filtered)
                    while self._dbuf.size >= 512:
                        self._step(np.ascontiguousarray(self._dbuf[:512]),
                                   t_cap, pseq, src, bgen)
                        self._dbuf = self._dbuf[512:]
                else:

                    self._step(raw, t_cap, pseq, src, bgen)
                self._cost_sum += time.perf_counter() - t0   # (.141)
                self._step_cost += time.perf_counter() - t0  # (.160)
                self._govern()

                if (self.aux is not None
                        and self._aseq != getattr(self, "_aux_scan_seq", -1)):
                    self._aux_fallback()
                if _DBG:
                    self._dbg_n = getattr(self, "_dbg_n", 0) + 1
                    self._dbg_t = getattr(self, "_dbg_t", 0.0) \
                        + (time.perf_counter() - t0)
                    if self._dbg_n % 25 == 0:

                        dlg_log(f"dbg step ({self.role}): blocks "
                                f"{self._dbg_n} q={self.q.qsize()} "
                                f"speaking={self.speaking} "
                                f"voiced={self.voiced_n} "
                                f"cost={self._dbg_t:.2f}s")
                        print(f"DBG {self.role}: blocks={self._dbg_n} "
                              f"q={self.q.qsize()} speaking={self.speaking} "
                              f"voiced={self.voiced_n} "
                              f"cost={self._dbg_t:.2f}s",
                              file=sys.stderr, flush=True)
            if overload:

                dropped = self._trim_backlog()
                self._cap_gap = (tm, dropped)
                self._reset_after_gap(dropped)

    def _cpu_must_trim(self, queued, now):
        """Allow a short FIFO catch-up after a blocking CPU final."""
        if queued <= BACKLOG_WARN:
            self._drain_until = None
            return False
        if queued >= min(3 * BACKLOG_WARN, 12 * SR // 512):
            return True
        if getattr(self, "_drain_until", None) is None:
            self._drain_until = now + 1.
            note_lag(now, getattr(self, "epoch", None))
            dlg_log(f"audio catch-up: {queued} blocks")
        return now >= self._drain_until

    def _q_head_t(self):
        ""
        q = self.q
        if q is None or q.empty():
            return None
        try:
            if hasattr(q, "peek"):
                head = q.peek()
            else:
                with q.mutex:
                    head = q.queue[0] if q.queue else None
            return float(head[0]) if head is not None else None
        except Exception:
            return None

    def _trim_backlog(self):
        ""
        if hasattr(self.q, "trim_to"):
            return self.q.trim_to(BACKLOG_TRIM)
        dropped = 0
        while self.q.qsize() > BACKLOG_TRIM:
            try:
                self.q.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        return dropped

    def _reset_after_gap(self, dropped):
        ""
        _end_preview(self)
        Channel._forget_tiny_opening(self)
        self._cap_overlap = None
        self._catchup_after_final = False
        self._drain_until = None
        self._gap_n = int(getattr(self, "_gap_n", 0)) + 1
        with sess.lock:
            if getattr(self, "epoch", None) == sess.epoch:
                sess.voice["staff"].pop("clock_pending", None)
        self._gap_dropped_n = (int(getattr(self, "_gap_dropped_n", 0))
                               + int(dropped))
        try:
            d = self.diar
            if d is not None:
                d.reset()
                Channel._invalidate_diar(self)
            v = self.vad
            if v is not None:
                v.reset()
        except Exception:
            pass

        self._dbuf = np.zeros(0, dtype=np.float32)
        if getattr(self, "dgate", None) is not None:
            self.dgate.reset()
        for attr in ("hist", "_buf_t"):
            if getattr(self, attr, None) is not None:
                getattr(self, attr).clear()

        if getattr(self, "_pq", None) is not None:
            self._pq.clear()

        def reset_pair():
            Channel._aux_rings_clear(self)
            self._aseq = self._pseq = 0
            self._src_a_floor = -1
            self._aux_scan_seq = -1
            self._aux_cand = self._src_head = self._src_edge = None
            self._aux_res = []
            self._aux_release_ok = False
            self._aux_asr_done = set()
        lk = getattr(self, "_alock", None)
        if lk is None:
            reset_pair()
        else:
            with lk:
                reset_pair()
        self.cand_role = None
        self.cand_t = 0.0

        self.spans = []
        self._pend_voice = None

        self._cap_t0 = 0.0
        dlg_log(f"gap ({self.role}): разрыв захвата — потеряно {dropped} "
                f"блоков ({dropped * 512 / SR:.1f} с); всего {self._gap_n} "
                f"разрывов, {self._gap_dropped_n} блоков")
        try:
            hub.broadcast({"type": "gap", "role": self.role,
                           "dropped": int(dropped), "total": self._gap_n})
        except Exception:
            pass

    def _watch_overdue(self) -> None:
        ""
        head = self._q_head_t()
        if head is None:
            self._gov_overdue = False
            return
        age = time.monotonic() - head
        if age > Q_AGE_LAG:
            if not getattr(self, "_gov_overdue", False):
                dlg_log(f"очередь протухла ({self.role}): старейшему блоку "
                        f"{age:.1f} с — воркер застрял вне сторожа")
                note_lag(time.monotonic(), getattr(self, "epoch", None))
            self._gov_overdue = True
        else:
            self._gov_overdue = False

    def _govern(self) -> None:
        ""
        self._cost_n += 1
        if self._cost_n < 25:
            return
        rtf = self._cost_sum / (self._cost_n * 512 / SR)

        head_t = self._q_head_t()
        q_age = time.monotonic() - head_t if head_t is not None else 0.0
        if head_t is not None:
            if q_age > getattr(self, "_q_age_max", 0.0):
                self._q_age_max = q_age
            if q_age > Q_AGE_LAG and \
                    time.monotonic() - getattr(self, "_q_age_log_t", 0.0) > 20.0:
                self._q_age_log_t = time.monotonic()
                dlg_log(f"очередь протухла ({self.role}): старейшему блоку "
                        f"{q_age:.1f} с — захват стоит или ASR держит очередь")

        w = getattr(self, "_w", None)
        if not isinstance(w, dict):
            w = {"diar": 0.0, "lock": 0.0, "asr": 0.0, "warm": 0.0}
        wn = getattr(self, "_wn", None)
        wn = wn if isinstance(wn, dict) else {}
        mark = getattr(self, "_asr_mark", _ASR_COST)
        w["asr"] = max(0.0, _ASR_COST - mark)
        self._asr_mark = _ASR_COST
        rest = max(0.0, self._cost_sum - w["diar"] - w["lock"] - w["asr"]
                   - w.get("warm", 0.0))
        self._w = {"diar": 0.0, "lock": 0.0, "asr": 0.0, "warm": 0.0}
        self._wn = {"diar": 0, "lock": 0}
        self._cost_sum = 0.0
        self._cost_n = 0

        hot = rtf > DIAR_RTF_BUDGET or q_age > Q_AGE_LAG
        if not hot:
            if self._gov_strikes and q_age <= Q_AGE_LAG * 0.5 and \
                    time.monotonic() - self._cost_t > 60.0:
                self._gov_strikes = 0
                self._cost_t = time.monotonic()
            return
        self._gov_strikes = min(self._gov_strikes + 1, 4)
        self._cost_t = time.monotonic()
        note_lag(time.monotonic(), getattr(self, "epoch", None))
        if w["lock"] > w["diar"] and w["lock"] > 0.0 and self._live_text():

            self._lock_stretch = min(4.0, max(1.3, rtf / DIAR_RTF_BUDGET))
            cool = DIAR_COOL_S * self._gov_strikes
            self._lock_cool = time.monotonic() + cool
            if time.monotonic() - self._gov_log_t > 20.0:
                self._gov_log_t = time.monotonic()
                dlg_log(f"канал отстаёт ({self.role}): {rtf:.2f} с стены на "
                        f"секунду звука — дороже всех сверки голоса: "
                        f"замок {w['lock']:.1f} с ({wn.get('lock', 0)} вызовов), "
                        f"диаризация {w['diar']:.1f} с на "
                        f"{getattr(self.diar, 'device', 'нет')}, распознаватель "
                        f"{w['asr']:.1f} с, остальное {rest:.1f} с; интервалы "
                        f"сверки ×{self._lock_stretch:.1f} на {cool:.0f} с, "
                        f"диаризация не паузится, очередь {self.q.qsize()} "
                        f"блоков, возраст "
                        f"{getattr(self, '_q_age_max', 0.0):.1f} с")
            return
        if self._gov_strikes == 1 and self.diar is not None and \
                self.diar.set_mode(DIAR_RELIEF_MODE):
            Channel._invalidate_diar(self)

            if time.monotonic() - self._gov_log_t > 20.0:
                self._gov_log_t = time.monotonic()
                dlg_log(f"канал отстаёт ({self.role}): {rtf:.2f} с стены на "
                        f"секунду звука (замок {w['lock']:.1f} с, диар "
                        f"{w['diar']:.1f} с, распознаватель {w['asr']:.1f} с, "
                        f"остальное {rest:.1f} с) — диаризация переходит на "
                        f"режим {DIAR_RELIEF_MODE} (страйк "
                        f"{self._gov_strikes}), очередь "
                        f"{self.q.qsize()} блоков, возраст "
                        f"{getattr(self, '_q_age_max', 0.0):.1f} с")
            return
        pause = DIAR_COOL_S * self._gov_strikes
        self._diar_cool = time.monotonic() + pause
        if time.monotonic() - self._gov_log_t > 20.0:
            self._gov_log_t = time.monotonic()
            dlg_log(f"канал отстаёт ({self.role}): {rtf:.2f} с стены на "
                    f"секунду звука (замок {w['lock']:.1f} с, диар "
                    f"{w['diar']:.1f} с, распознаватель {w['asr']:.1f} с, "
                    f"остальное {rest:.1f} с) — диаризация пауза {pause:.0f} с "
                    f"(страйк {self._gov_strikes}), очередь "
                    f"{self.q.qsize()} блоков, возраст "
                    f"{getattr(self, '_q_age_max', 0.0):.1f} с")

    def _step(self, block, t_cap=None, pseq=None, src="a", bgen=None):

        tref = time.monotonic() if t_cap is None else t_cap

        self._blk_src = (src or "a")

        self._blk_gen = (int(getattr(self, "_src_gen", 0)) if bgen is None
                         else int(bgen))

        def _stale():
            if (src or "a") != getattr(self, "_asr_src", "a"):
                return True

            try:
                if (int(getattr(self, "_blk_gen", 0) or 0)
                        >= int(getattr(self, "_src_gen", 0) or 0)):
                    return False
                return (float(tref)
                        < float(getattr(self, "_src_sw_t", 0.0) or 0.0))
            except (TypeError, ValueError):
                return False

        if t_cap is not None and _stale():
            self._src_coord(tref)
            if _stale():
                return

        _sb = getattr(self, "_src_blocks", None)
        if _sb is None:
            _sb = self._src_blocks = {"a": 0, "b": 0}
        _sk = str(self._blk_src)
        _sb[_sk] = int(_sb.get(_sk, 0)) + 1
        p = self.vad.prob(block)
        now = time.monotonic()
        pressure = getattr(asr, "cpu_pressure", None)
        if pressure is not None:
            pressure.busy(now, translating=mt_busy.is_set() or bool(getattr(mt, "_cpu_requests", None)))
        self._tref = tref

        if t_cap is not None:
            if getattr(self, "_cap_t0", 0.0) <= 0.0:
                self._cap_t0 = t_cap

            self._cap_seq = pseq if pseq is not None \
                else getattr(self, "_cap_seq", 0) + 1

        if t_cap is None:
            self.stats.feed(block)
            self._pq.append((tref, _rms_db(block)))

        self._src_coord(tref)

        _stale2 = (self._blk_src != getattr(self, "_asr_src", "a"))
        try:
            _stale2 = _stale2 or (
                int(getattr(self, "_blk_gen", 0) or 0)
                < int(getattr(self, "_src_gen", 0) or 0)
                and float(tref) < float(getattr(self, "_src_sw_t", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
        if t_cap is not None and _stale2:
            return
        ac = getattr(self, "ac", None)
        if ac is not None:
            try:
                ac.close_windows(tref)
            except Exception:

                self.ac = None
        if self.aux is not None:
            if self.stereo is not None:

                self._st_n = getattr(self, "_st_n", 0) + 1
                if self._st_n % 35 == 0:
                    try:
                        self.stereo.analyze(self.stats.noise_db,
                                            self.astats.noise_db)
                        if getattr(self.stereo, "calibrated", False) \
                                and not getattr(self, "_st_cal_logged", False):
                            self._st_cal_logged = True
                            dlg_log(f"stereo: второй микрофон выровнен по "
                                    f"контенту — сдвиг "
                                    f"{self.stereo.offset_ms:+.1f} мс")
                    except Exception as e:
                        dlg_log(f"stereo analyze failed: {e!r} — "
                                f"псевдо-стерео отключено, канал жив")
                        self.stereo = None
        if self.diar is not None:
            if self._diar_cool > now:
                self._diar_gap = True
                rows = None
            else:
                _td = time.perf_counter()
                try:
                    rows = self.diar.feed(block)
                    self._diar_cost += time.perf_counter() - _td
                    self._acc("diar", time.perf_counter() - _td)   # (.160)
                except Exception as e:
                    rows = None
                    import traceback
                    traceback.print_exc()
                    dlg_log(f"diar feed failed on {self.role}-mic: {e!r} — "
                            f"channel continues without it")
                    notice("diar_crash")
                    try:
                        self.diar.reset()
                    except Exception:
                        pass
                    self.diar = None
            if rows is not None and len(rows):
                self.drows.append(rows)
                self._trim_drows()

        self._quiet = max(0.0, tref - getattr(self, "last_voice", tref))
        if p >= VAD_ON:
            if not self.speaking:

                self._begin_turn(now, tref, blk=self._blk_src, trigger_n=len(block))
            elif (self.brk_i is None and self.vis and not self.vis_dead
                    and not self.hidden and self.resolved is not None
                    and tref - self.last_voice >= SPLIT_RESUME_S):

                self.brk_i = len(self.buf)
                self.brk_v = self.voiced_n
                self.brk_src = "pause"
                self.brk_b0 = -1
            self.last_voice = tref

            if self._own:
                self.last_own = tref
            self._quiet = 0.0
            self.voiced_n += 1

            self.probed = False
        elif not self.speaking and (head := getattr(self, "_src_head", None)):
            flags = Channel._switch_onset(self, head, tref)
            if flags is not None:
                self._begin_turn(now, tref, blk=self._blk_src, trigger_n=len(block), onset=flags)
                self.last_voice = self.last_own = head[9][flags.rindex(1)]
        if self.speaking and getattr(self, "_aux_owned", False):

            if p >= VAD_ON:
                self._aux_cancel("первичный микрофон заговорил")
            return
        if self.speaking:
            self.buf.append(block)
            if hasattr(self, "_buf_v"):
                self._buf_v.append(int(p >= VAD_ON))
            bt = getattr(self, "_buf_t", None)
            if bt is not None:
                bt.append(t_cap)
            self.buf_n += len(block)
            self._track_span(p >= VAD_ON, tref)
            if getattr(self, "_reply_check_at", None) is not None and self._check_reply_resume():
                return
            if self.brk_i is None:

                self._diar_split_mark(now)
                if self.brk_i is None:

                    self._src_split_mark(now)
            if self.brk_i is not None and \
                    (self.voiced_n - self.brk_v) * 512 / SR >= SPLIT_JUDGE_S:
                self._lock_span(self._split_judge)
            try:

                if isinstance(asr, asr_tiny.TinyASR) and self.speaking:
                    try:
                        _tiny_tick(self)
                    except Exception as exc:
                        _end_tiny(self)
                        self._tiny_failed = True
                        dlg_log(f"TinyASR preview: {type(exc).__name__}")
                elif getattr(asr, "hybrid_enabled", False) and self.speaking:
                    if getattr(asr, "cpu_hybrid", False):
                        try:
                            _cpu_stream_tick(self, now)
                        except Exception as exc:
                            _cpu_close(self, retry=True)
                            self._cpu_stream_attempt = True
                            dlg_log(f"cpu stream skipped: {type(exc).__name__}")
                    else:
                        Channel._feed_preview(self)
                _plim = 0 if relief(show=True) else PARTIAL_MAX_Q
                if p >= VAD_ON and self.q.qsize() <= _plim \
                        and now - self.last_partial > self._cadence():

                    self.do_partial(now)

                elif (SENT_SPLIT and SENT_SPLIT_PAUSE_S > 0 and self.brk_i is None
                      and p < VAD_ON and self._pre_pause_done()
                      and not self.hidden and not self.vis_dead
                      and not self.probed
                      and tref - self.last_voice >= SENT_SPLIT_PAUSE_S
                      and now - self.probe_t > SENT_SPLIT_PROBE_MIN_S):

                    self.probed = True
                    self.probe_t = now
                    self.live_probe = True
                    try:
                        if _DBG:
                            dlg_log(f"dbg probe ({self.utt_id}): пауза "
                                    f"{tref - self.last_voice:.2f}s, буфер "
                                    f"{self.buf_n / SR:.1f}s")
                        self.do_partial(now)
                    finally:
                        self.live_probe = False
                if _DBG and self.speaking \
                        and (p < VAD_ON
                             or (self.q is not None and not self.q.empty())
                             or now - self.last_partial <= self._cadence()) \
                        and now - getattr(self, "_pg_dbg_t", 0.0) > 2.0:

                    self._pg_dbg_t = now
                    dlg_log(f"dbg partial gate ({self.utt_id}): vad {p:.2f}"
                            f"/{VAD_ON:.2f} q={self.q.qsize() if self.q else 0}"
                            f" с прошлого {now - self.last_partial:.1f}s"
                            f" ритм {self._cadence():.1f}s речь "
                            f"{self.voiced_n * 512 / SR:.1f}s буфер "
                            f"{self.buf_n / SR:.1f}s live={int(self._cpu_live())}"

                            f" relief={int(relief(show=True))}"
                            f" stretch={self._stretch():.1f}")
                if self.speaking and not self.vis and not self.vis_dead \
                        and now - self.gate_t > VIS_GATE_EVERY * self._stretch():

                    if self._gate():
                        self._show()

                    self.gate_t = time.monotonic()
                if self.speaking and not self.vis_dead \
                        and (self.vis or self.diar is not None) \
                        and now - self.trust_t >= TRUST_EVERY * self._stretch():

                    self._trust_check()
                    self.trust_t = time.monotonic()
                if self.speaking and not self.vis_dead \
                        and now - self.owner_t >= self._owner_every():

                    self._lock_span(self._owner_check, now)
                    self.owner_t = time.monotonic()
                if self.diar is not None and \
                        now - self.last_sc_t >= SCORES_EVERY:

                    self.last_sc_t = now
                    self._push_scores()

                own_quiet = tref - float(getattr(self, "last_own", tref))

                if (self.speaking and self.q is not None
                        and self._pre_pause_done()
                        and (tref - self.last_voice >= SILENCE_END
                             or (not self._own
                                 and own_quiet >= SILENCE_END))):

                    self._stage_mark("pause_ok", tref)
                    hold, why = self._thought_hold()
                    if self._hold_due(tref, own_quiet,
                                      tref - self.last_voice, hold):
                        if Channel._pause_handoff(self):
                            return
                        self._stage_mark("cap_end", tref)
                        self._pause_end = self.utt_id
                        self.do_final()
                    elif hold > 0.0:

                        self._stage_mark("hold", tref, why)
                        if Channel._early_diar_mark(self):
                            self._reply_check_at = len(self.buf)
                        if self._hold_t0 <= 0.0:
                            self._hold_t0 = tref
                # Check the cap even while holding a dangling clause.
                if self.speaking and (
                        self.buf_n >= MAX_TURN * SR
                        or (getattr(self, "turn_cap", 0.0) > 0.0
                            and tref - self.turn_cap >= MAX_TURN)):
                    self._cap_valve(now)
                elif self.speaking and Channel._long_pause_due(self, tref):
                    dlg_log(f"long turn ({self.utt_id}): {tref-self.turn_cap:.2f}s, "
                            f"pause {tref-self.last_voice:.2f}s")
                    self._stage_mark("pause_ok", tref)
                    self._stage_mark("cap_end", tref)
                    self._pause_end = self.utt_id
                    self.do_final()
            except Exception as exc:

                import traceback
                traceback.print_exc()

                dlg_log(f"ANOMALY: шаг канала {self.utt_id} упал: "
                        f"{type(exc).__name__}: {exc}")
                hub.broadcast({"type": "dropped", "id": self.utt_id})
                hub.broadcast({"type": "listen", "chan": self.role,
                               "id": self.utt_id, "on": False})
                self.speaking = False
                self.buf.clear()
                self.buf_n = 0
                self.spans = []
                self._sp_open = None
                self._sil_n = 0

        elif LEADIN_BLOCKS:

            self._cap_overlap = None
            self.hist.append(block)

    # ------------------------------------------------------------------
    def _drop_tail_ok(self, dt, now, tref):
        ""

        try:
            t_end = float(dt.t_end if hasattr(dt, "t_end") else dt[1])
            src_d = str(dt.src if hasattr(dt, "src") else dt[2])
        except Exception:                       # noqa: BLE001
            return False, "shape"
        ep = getattr(dt, "epoch", None)
        if ep is not None and int(ep or 0) != int(
                getattr(self, "_sess_epoch", sess.epoch) or 0):
            return False, "epoch"
        gn = getattr(dt, "gen", None)
        if gn is not None and int(gn or 0) != int(
                getattr(self, "_turn_gen", 0) or 0):
            return False, "gen"
        if src_d != str(self._turn_blk_src):
            return False, "src"
        if now - t_end > DROP_TAIL_HOLD_S:
            return False, "stale"
        t1 = getattr(dt, "t1", None)
        gap = float(tref) - float(t1 if t1 is not None else t_end)
        cl = getattr(dt, "closed", None)
        if cl and gap > DROP_TAIL_CONT_S:
            return False, "closed pause"
        return True, ""

    def _switch_onset(self, sh, tref):
        """A new input may receive its first live block just after the reply.
        Recover a verified VAD run from that input, once per switch. Never
        assign a role or enroll a voice from a routing decision.
        """
        edge = getattr(self, "_src_edge", None)
        ac = getattr(self, "ac", None)
        if (not edge or not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or not sess.active or sess.dialog_state != "open" or not sess.cust_lang
                or getattr(self, "_aux_owned", False) or getattr(self, "_stalled_inputs", ())
                or getattr(self, "_drop_tail", None) or getattr(self, "_cap_overlap", None)
                or len(sh) < 10 or sh[5] != "switch" or not sh[7] or not sh[8]
                or not (sh[2] == self._asr_src == self._blk_src == edge[0])
                or not (edge[2] == self._src_gen == self._blk_gen) or sh[6] != edge[1]
                or not 0. < tref - sh[4] <= .065
                or (sh[4]-sh[3]) < RESCUE_MIN_VOICED_S or not asr_on_card()
                or getattr(self, "_onset_gen", -1) == edge[2]):
            return None
        self._onset_gen = edge[2]
        if (not ac.sync_reliable(sh[3], sh[4])
                or any(abs(b-a-512/SR) > .004 for a, b in zip(sh[9], sh[9][1:]))
                or any(start <= sh[4] and end >= sh[3] for start, end, *_ in
                       map(Channel._claim_row, tuple(getattr(self, "_claims", ()) or ())))):
            return None
        # A switch vote can take longer than a short reply. Only the
        # silence AFTER the last voiced block may include the voting lag.
        tail = SILENCE_END
        if sess.staff_confirmed and sess.voice["staff"]["emb"] is not None:
            tail = max(tail, min(AC_SRC_HOLD, AC_SRC_HEAD_S / 2))
        activity = Channel._switch_activity(self, sh, tref, tail=tail)
        if sum(activity) and sum(activity)*512 >= RESCUE_MIN_VOICED_S*SR:
            return activity
        return None

    def _switch_activity(self, sh, tref, *, tail=None):
        """Replay VAD only for a continuous, accepted handoff. Never advance live VAD."""
        blocks = sh[0]
        flags = bytearray(len(blocks))
        if len(sh) < 10 or not (sh[7] and sh[8]) or len(sh[9]) != len(blocks):
            return flags
        times = sh[9]
        if not times or not 0 < tref - times[-1] < SILENCE_END:
            return flags
        try:
            scores = self.vad.scan(blocks)
        except Exception:
            return flags
        if len(scores) != len(blocks):
            return flags
        # Only the continuous speech leading up to the new turn counts.
        last = tref
        gap = SILENCE_END if tail is None else tail
        for i in range(len(blocks) - 1, -1, -1):
            if last - times[i] >= gap:
                break
            if scores[i] >= VAD_ON:
                flags[i] = 1
                last = times[i]
                gap = SILENCE_END
        return flags

    def _begin_turn(self, now, tref=None, chain=0, blk=None, trigger_n=0, *, onset=None):

        if tref is None:
            tref = now

        _old_uid = getattr(self, "utt_id", None)
        Channel._forget_tiny_opening(self)
        if _old_uid in MT_CH and _old_uid not in sess.final_ids:
            MT_CH.pop(_old_uid, None)
        self.turn += 1
        self._pause_end = self._resume_plan = None
        # Length belongs to this utterance. Keep last_draft as the channel rate limit.
        self._draft_len = 0

        self._turn_src = getattr(self, "_asr_src", "a")

        self._turn_blk_src = str(blk) if blk else self._turn_src
        self._turn_gen = (int(getattr(self, "_blk_gen", 0)) if blk
                          else int(getattr(self, "_src_gen", 0)))
        self._turn_coord = self._coord_ready(tref)

        self._side_last = (None, 0.0, None)

        self._side_obs_prune()

        self._sess_epoch = sess.epoch
        self.sent_chain = max(0, int(chain))

        self.split_prev = None
        self._last_entry = None
        self.rec_blocks = 0
        self._cardioid_read = None
        self.rec_text = ""
        self._extra_reads = 0

        self._stuck_win = None
        self._stuck_hits = 0
        self._blank_at_cursor = None
        self._hybrid_mixed = None
        self._hybrid_silent_edge = None
        self._hybrid_join = None
        self._pin_fixed = False

        self._skip_spans = []
        self._pair_swapped = False
        self.rec_lang = None
        self._lang_hyp = self._lang_hyp_src = False
        self._lang_recheck_done = False
        self._cpu_opening = self._cpu_rejected_pin = None
        self._cpu_probe = None
        self._cpu_caption_attempt = False
        self._cpu_warm_checked = False
        self._cpu_caption_role = None
        self._tiny_failed = False
        self._tiny_assisted = False
        self._tiny_asked = False
        self._tiny_choices = None
        self._cpu_caption_text = ""
        self._cpu_stream_attempt = False
        self._cpu_deferred_side = None
        self._cpu_return = self._cpu_recovery_at = self._cpu_spoken_end = None
        self._cpu_restored = 0

        self.done_text = ""
        self.done_blocks = 0
        self.seg_items = []
        self._quiet = 0.0

        if getattr(self, "_stage_t", None):
            _stage_done(getattr(self, "utt_id", None), dict(self._stage_t))
        self._stage_t = {}
        STAGE_VIEW.pop(getattr(self, "role", None), None)
        self._hold_t0 = 0.0
        self._reply_check_at = self._reply_matched_at = None
        self._partial_txt = ""
        self._stable_t = 0.0
        self.speaking = True
        self.buf.clear()
        self.buf_n = 0
        bt = getattr(self, "_buf_t", None)
        if bt is not None:
            bt.clear()

        carry = getattr(self, "_cap_overlap", None)
        self._cap_overlap = None
        if (carry and not self.hist and 0 < tref - carry[0] <= .065
                and carry[1:3] == (self._turn_blk_src, self._turn_gen)):
            self.hist.extend(carry[3])
        if LEADIN_BLOCKS and self.hist:
            pre = list(self.hist)[-LEADIN_BLOCKS:]
            self.buf.extend(pre)
            self.buf_n = sum(len(b) for b in pre)

            self._buf_t = [None] * len(pre)
            self.hist.clear()

            self.buf_pre = len(pre)
        else:
            self.buf_pre = 0

        dt = getattr(self, "_drop_tail", None)
        self._drop_tail = None
        _dt_ok = dt is not None and bool(dt[0])
        _dt_why = "empty"
        if _dt_ok:
            _dt_ok, _dt_why = self._drop_tail_ok(
                dt, now, tref if tref is not None else now)
        if dt is not None and not _dt_ok:

            dlg_log(f"pre-roll drop refuse (turn {self.turn}): "
                    f"cause={_dt_why} "
                    f"gap={(float(tref if tref is not None else now) - float(dt[1])):.2f}s "
                    f"hold={DROP_TAIL_HOLD_S:.2f}s cont={DROP_TAIL_CONT_S:.2f}s "
                    f"tail={len(dt[0]) * 512 / SR:.2f}s src={dt[2]}")
        if _dt_ok:
            bl = list(dt[0])
            self.buf = _turn_buffer(bl + list(self.buf))
            self.buf_n += sum(len(b) for b in bl)
            bt = getattr(self, "_buf_t", None)
            if bt is not None:

                ts = list(getattr(dt, "times", None) or [None] * len(bl))
                self._buf_t = ts[:len(bl)] + list(bt)
            self.buf_pre += len(bl)
            self._cpu_restored = len(bl)
            dlg_log(f"pre-roll from drop (turn {self.turn}): "
                    f"{len(bl) * 512 / SR:.1f}s звука возвращено в начало "
                    f"пузыря stamped="
                    f"{sum(1 for x in (getattr(dt, 'times', None) or []))}"
                    f"/{len(bl)}")

        sh = getattr(self, "_src_head", None)
        restored = bytearray()

        _sm_ok, _sm_why = True, ""
        if sh is not None:
            _sm_ok, _sm_why = self._src_seam_ok(sh,
                                                tref if tref is not None
                                                else now)
        if sh is not None:

            _dk = ""
            if str(sh[2]) != str(self._turn_blk_src):
                _dk = f"сторона {sh[2]} != {self._turn_blk_src}"
            elif not sh[0]:
                _dk = "пусто"
            elif not _sm_ok:
                _dk = f"стык перехода: {_sm_why}"
            elif now - float(sh[1]) > DROP_TAIL_HOLD_S and not _head_seam_ok(
                    sh, tref if tref is not None else now):
                _dk = (f"стык: голова кончается {float(sh[4]):.2f}, пузырь "
                       f"начинается {float(tref if tref is not None else now):.2f}")
            if _dk:
                dlg_log(f"pre-roll skip (turn {self.turn}): {_dk}")
        if (sh is not None and sh[0]
                and str(sh[2]) == str(self._turn_blk_src)
                and _sm_ok
                and (now - float(sh[1]) <= DROP_TAIL_HOLD_S
                     or _head_seam_ok(sh,
                                      tref if tref is not None else now))):
            bl2 = list(sh[0])

            if len(sh) >= 7:
                try:
                    self._src_head_commit(str(sh[2]), int(sh[6]))
                    Channel._retire_b_head(self, sh)
                except Exception:               # noqa: BLE001
                    pass
            self._src_head = None
            self.buf = _turn_buffer(bl2 + list(self.buf))
            self.buf_n += sum(len(b) for b in bl2)
            bt2 = getattr(self, "_buf_t", None)
            if bt2 is not None:
                times = list(sh[9]) if len(sh) >= 10 and len(sh[9]) == len(bl2) else [None] * len(bl2)
                self._buf_t = times + list(bt2)
                restored = onset if onset is not None else Channel._switch_activity(self, sh, tref)
            self.buf_pre += len(bl2)
            dlg_log(f"pre-roll from switch (turn {self.turn}): "
                    f"{len(bl2) * 512 / SR:.1f}s речи нового входа "
                    f"возвращено в начало пузыря"
                    + (f", часы {float(sh[3]):.2f}..{float(sh[4]):.2f} "
                       f"(переход {float(sh[1]):.2f}, маршрут "
                       f"{self._turn_gen})" if len(sh) >= 5 else ""))
        self._onset_span = (self.turn, len(restored)) if onset is not None and restored else None
        self._buf_v = restored + bytearray(len(self.buf) - len(restored))
        self.voiced_n = sum(restored)

        self.spans = []
        self._sp_open = None
        self._sp_paused = False
        self._sp_same_ev = False
        self._own_b = -1
        self._pend_b = -1
        self._sil_n = 0
        self._sp_snap = None
        self._diar_ambiguous_at = None
        self._split_hold = None
        self._bind_cand = None
        self.probed = False
        self.turn_start = self.last_partial = now
        # Capture the baseline once, before this turn can dominate the meters.
        self._turn_floors = Channel._cross_floors(self) if getattr(self, "aux", None) is not None else None
        self.turn_cap = tref
        if self.voiced_n:
            self.turn_cap = self._buf_t[restored.index(1)]
        self._stage_mark("cap_begin", self.turn_cap)
        self.last_voice = tref

        self.last_own = tref
        self._own = True
        _end_preview(self)
        self.utt_id = f"{self.role}-{self.turn}-{sess.next_id()}"
        self.resolved = None
        self.auth72_shown = False

        self.vis = False
        self.vis_dead = False
        self.shown = False
        self.quiet_rescued = False
        self.loud_rescued = False

        self.partner_backed = False
        self.partner_hold = False
        self.partner_orphan_held = False
        self.main_hold = False
        self.pend = None
        self.gate_t = now
        self.vis_sims = None
        self.vis_sims_max = {}
        self.vis_best = None

        self.vis_emb = None
        self.vis_rise_t = 0.0
        self.vis_e_n = -1

        self.vc_epoch = getattr(self, "vc_epoch", 0) + 1
        self.vc_key = None
        self.vc_emb = None
        self.vc_state = "none"
        self.vc_sims = None
        self.vc_gen = None
        self.vc_slots = {}
        self.vc_noref = None
        self.vc_model = None
        self.vc_t = 0.0
        self.vc_cost = 0.0
        self.vis_max_gen = None
        self.vis_max_utt = None
        self.vis_max_t = 0.0
        self.trust_d = 0.0
        self.trust_n = 0
        self.trust_stall_t = time.monotonic()
        self.trust_last = 0.0
        self.trust_last_raw = 0.0
        self.trust_best_own = None
        self.trust_rise_t = 0.0
        self.owner_t = now
        self.orphan_n = 0
        self.orphan_i = -1
        self.orphan_best = 0.0
        self.wit_saved = False
        self.cand_role = None
        self.cand_t = 0.0
        self.brk_i = None
        self.brk_v = 0
        self.brk_src = "pause"
        self._src_rows = []
        self._src_wait_q = -1.0
        self._src_wait_t = 0.0
        self.ssp_cool_t = 0.0
        if getattr(self, "_aux_res", None):

            self._aux_release_ok = True
        self.brk_b0 = -1
        self.dsp_rej = -1
        self.dsp_rej_t = 0.0
        self.vis_chan = None

        if trigger_n:
            # feed() precedes VAD opening. Pre-roll is accounted for by buf_pre.
            self._diar_gap = getattr(self, '_diar_cool', 0.) > now
        Channel._mark_diar_start(self, trigger_n)
        self.last_sc = (0.0, 0.0)
        self.last_sims = {}
        self.diar_ch = None
        self.diar_prev = None
        self.diar_ov = 0.0
        self.auth73_shown = False
        self.letters_fast_shown = False
        self.last_lang = None
        self.last_prob = 0.0
        self.hidden = False
        self.hidden_t = 0.0
        self.live_text = ""
        self.turn_role = None
        self.garbage_seen = False
        if self.diar is not None:

            prev_listen = getattr(self, "_listen_id", None)
            if prev_listen is not None and prev_listen != self.utt_id:

                hub.broadcast({"type": "listen", "chan": "pending",
                               "id": prev_listen, "on": False})
            self._listen_id = self.utt_id
            hub.broadcast({"type": "listen", "chan": "pending",
                           "id": self.utt_id, "on": True})
            self._push_scores()
        elif getattr(hub, "loop", None) is not None:
            hub.meter_onset(self.epoch)

    # ------------------------------------------------------------------
    def _mark_own(self, own: bool, why: str = "") -> None:
        ""
        if own:
            self._own = True

            self._sp_same_ev = True
            self._sp_resolve_same()
            tref = float(getattr(self, "_tref", 0.0))
            if tref > float(getattr(self, "last_own", 0.0)):
                self.last_own = tref
            return
        if self._own:
            dlg_log(f"own voice off ({self.utt_id}): {why}")
        self._own = False

        self._sp_break("own off")

    def _show(self):
        ""
        if self.vis_dead:
            return

        self._mark_own(True)
        self.shown = True

        if getattr(self, "t_head", None) is None:
            self.t_head = True
            tft = getattr(self, "t_first_text", None)
            if tft is not None:
                MT_METRICS["head_ms"].append(
                    max(0.0, (time.monotonic() - tft) * 1000.0))
        if self.vis:

            chan = self._live_chan(self.live_text)
            if (self.diar is not None and chan in ("staff", "client")
                    and chan != getattr(self, "vis_chan", None)):
                self._log_column_move(chan)
                self.vis_chan = chan
                hub.broadcast({"type": "rechan", "chan": chan,
                               "id": self.utt_id})
            return
        self.vis = True
        if self.diar is not None:

            chan = self._live_chan(self.live_text)
            if chan in ("staff", "client"):
                self._log_column_move(chan)
                self.vis_chan = chan
                hub.broadcast({"type": "rechan", "chan": chan,
                               "id": self.utt_id})
            return
        chan = self._live_chan(self.live_text) or (
            "client" if self.shared else self.role)
        # An advisory CPU prefix can already have opened this same UI id.
        # The regular partial carries the authoritative channel and text.
        if not getattr(self, "_cpu_caption_role", None):
            hub.broadcast({"type": "listen", "chan": chan, "id": self.utt_id,
                           "on": True})
        if self.pend:
            hub.broadcast({"type": "partial", "chan": chan, "id": self.utt_id,
                           **self.pend})
            self.maybe_draft(self.pend["text"], self.pend["lang"])

    def _log_column_move(self, chan: str) -> None:
        ""
        prev = getattr(self, "vis_chan", None)
        if prev is None:
            self.vis0_chan = chan
            self.vis0_t = time.monotonic()
            return
        if prev == chan:
            return
        ms = (time.monotonic() - getattr(self, "vis0_t",
                              time.monotonic())) * 1000.0
        first = getattr(self, "vis0_chan", prev)
        dlg_log(f"column move: {self.utt_id} {prev} -> {chan} "
                f"через {ms:.0f} мс, "
                f"первой показкой была {first}")

    def _fast_hold(self, cand, darg, sims, lang, prob):
        ""
        if sims.get(cand, 0.0) >= SPEAKER_THR:
            col = (self._col_of_lang(lang)
                   if lang and prob >= LANG_GATE else None)
            if col is None or col == cand:
                return DECIDE_FAST_S
        return None

    @staticmethod
    def _embed_slices(aud, embs, embed, thr, sr=SR, deep=True):
        ""
        if not embs:

            try:
                return embed(aud), {}
            except Exception:
                return None, {}
        try:
            e = embed(aud)
        except Exception:
            return None, {}
        if e is None:
            return None, {}
        sims = {r: float(v @ e) for r, v in embs.items()}
        if max(sims.values()) >= thr:
            return e, sims
        if not deep:

            return e, sims
        win = int(VOICE_SLICE_S * sr)
        if len(aud) < 2 * win:
            return e, sims
        step = max(win - int(win / 3), 1)
        offs = list(range(0, len(aud) - win + 1, step))
        if len(offs) > 6:
            offs = [offs[int(round(k * (len(offs) - 1) / 5))] for k in range(6)]
        got = []
        for off in offs:
            try:
                e2 = embed(aud[off:off + win])
            except Exception:
                continue
            if e2 is not None:
                got.append((off, e2))
        if not got:
            return e, sims

        m = _cluster_mean([v for _off, v in got])
        if m is not None:
            s = {r: float(v @ m) for r, v in embs.items()}
            if max(s.values()) >= thr:
                return m, s
            if max(s.values()) > max(sims.values()):
                e, sims = m, s

        try:
            loudest = max(got, key=lambda t: float(np.mean(
                aud[t[0]:t[0] + win] ** 2)))[0]
        except Exception:
            loudest = got[-1][0]
        for off in sorted({loudest, got[-1][0]}):
            e2 = next((v for o, v in got if o == off), None)
            if e2 is None:
                continue
            s2 = {r: float(v @ e2) for r, v in embs.items()}
            if max(s2.values()) > max(sims.values()):
                e, sims = e2, s2
                if max(sims.values()) >= thr:
                    break
        return e, sims

    def _live_aud(self) -> np.ndarray:
        ""

        nb = int(SPEAKER_WIN_S * SR / 512) + 2
        arr = (np.concatenate(self.buf[-nb:]) if self.buf
               else np.zeros(0, np.float32))
        win = arr[int(-SPEAKER_WIN_S * SR):]
        pre = int(getattr(self, "buf_pre", 0)) * 512

        total = int(getattr(self, "buf_n", 0))
        overlap = max(0, pre - max(0, total - int(SPEAKER_WIN_S * SR)))
        if overlap > 0 and len(win) > overlap + 1024:
            win = win[overlap:]
        return win

    def _rising(self, hold: float) -> bool:
        ""
        return time.monotonic() - getattr(self, "vis_rise_t", 0.0) < hold

    def _vc_init(self) -> dict:
        ""
        slots = getattr(self, "vc_slots", None)
        if slots is None:
            slots = self.vc_slots = {}
        if getattr(self, "vc_state", None) is None:
            self.vc_state = "none"
            self.vc_key = None
            self.vc_emb = None
            self.vc_sims = None
            self.vc_gen = None
            self.vc_t = 0.0
            self.vc_cost = 0.0
            self.vc_epoch = 0
            self.vc_noref = None
            self.vc_model = None
            self.vis_max_gen = None
            self.vis_max_utt = None
            self.vis_max_t = 0.0
            self.vis_emb = None
            self.vis_sims = None

        return slots

    def _vc_sig(self, aud) -> tuple:
        ""
        n = len(aud)
        if n:
            b = np.ascontiguousarray(aud, dtype="<f4").tobytes()
            digest = hashlib.blake2b(b, digest_size=12).digest()
        else:
            digest = b""
        return (sess.epoch, self.role, str(self.utt_id),
                getattr(self, "vc_epoch", 0), n, digest,
                globals().get("speaker_rev", 0))

    def _vc_embed(self, aud, force: bool = False):
        ""
        if speaker is None:
            return None
        slots = self._vc_init()
        key = self._vc_sig(aud)
        if key in slots and not force:
            VP_STATS["cache_hits"] += 1
            return slots[key]
        VP_STATS["embeds"] += 1

        t0 = time.perf_counter()
        sp0 = getattr(speaker, "spawns", 0)
        e = None
        try:
            e = speaker.embed(aud)
        except Exception:
            pass
        finally:
            dt = time.perf_counter() - t0
            VP_STATS["total_s"] += dt
            if dt * 1000.0 > VP_STATS["max_ms"]:
                VP_STATS["max_ms"] = dt * 1000.0
            if getattr(speaker, "spawns", sp0) != sp0:
                VP_STATS["warm_s"] += dt
        if e is None:
            VP_STATS["errors"] += 1
            return None
        while len(slots) >= VC_SLOTS:
            slots.pop(next(iter(slots)))
        slots[key] = e
        return e

    def _vc_refs_gen(self):
        ""
        def dig(a):
            if a is None:
                return None
            b = np.ascontiguousarray(a, dtype="<f4").tobytes()
            return hashlib.blake2b(b, digest_size=8).digest()

        parts = [sess.epoch, voice_client_on(),
                 globals().get("speaker_id"),
                 globals().get("speaker_rev", 0)]
        for r in ("staff", "client"):
            v = sess.voice[r]
            parts.append(dig(v.get("emb")))
            cents = v.get("cent") or []
            parts.append(len(cents))
            if cents:
                parts.append(dig(np.asarray(cents, dtype="<f4")))
        for r in ("staff", "client"):
            now = time.monotonic()
            parts.append(tuple(
                (dig(b), round(float(t), 3))
                for b, t in (sess.voice_ban.get(r) or [])
                if now - float(t) <= VOICE_BAN_TTL))
        return tuple(parts)

    def _stable_pair_voice(self, now):
        """Allow one extra refresh interval only on a verified, stable turn."""
        ac = getattr(self, "ac", None)
        role = getattr(self, "resolved", None)
        if (ac is None or role not in ("staff", "client")
                or getattr(self, "diar", None) is None
                or getattr(self, "brk_i", None) is not None
                or getattr(self, "diar_ov", 1.) >= DIAR_OVER_SHARE
                or getattr(self, "trust_d", 1.) > .1
                or getattr(self, "_staff_misses", None)
                or getattr(self, "quiet_rescued", False)
                or getattr(self, "vc_state", None) != "ready"):
            return False
        raw = getattr(self, "vc_sims", None) or {}
        if raw.get(role, 0.) < SPEAKER_THR + SPEAKER_NOT:
            return False
        if any(v >= SPEAKER_THR for r, v in raw.items() if r != role):
            return False
        channel = getattr(self, "diar_prev", None)
        if channel is None or self.bus.bind.get(channel) != role:
            return False
        obs = (getattr(self, "_side_obs", None) or {}).get(self.turn)
        last = getattr(self, "_side_last", ())
        return bool(obs and obs[0] == role and obs[1] in ("pair", "stereo")
                    and obs[2] >= SIDE_STRONG_CONF and 0 <= now-obs[3] <= VC_REFRESH_S
                    and last and len(last) >= 3 and last[0] == role and last[2] == self.turn
                    and ac.sync_reliable(self.turn_cap, self._tref))

    def _vc_due(self) -> bool:
        ""
        if self.vis_e_n < 0:
            return True
        if abs(self.voiced_n - self.vis_e_n) * 512 / SR < VC_REFRESH_S:
            return False
        gap = max(VC_REFRESH_S * self._stretch(),
                  float(getattr(self, "vc_cost", 0.0)) * VC_DUTY)
        now = time.monotonic()
        elapsed = now - float(getattr(self, "vc_t", 0.0))
        if elapsed < gap:
            return False
        if (elapsed < 2*VC_REFRESH_S and self._stable_pair_voice(now)
                and self.vc_gen == self._vc_refs_gen()
                and self.vc_model == globals().get("speaker_rev", 0)):
            return False
        return True

    def _lock_span(self, fn, *args):
        ""
        n0 = VP_STATS["embeds"]
        sp0 = getattr(speaker, "spawns", 0)
        t0 = time.perf_counter()
        try:
            return fn(*args)
        finally:
            dt = time.perf_counter() - t0
            n = VP_STATS["embeds"] - n0
            if getattr(speaker, "spawns", sp0) != sp0:
                self._acc("warm", dt, n)
            else:
                self._acc("lock", dt, n)

    def _vc_max(self) -> dict:
        ""
        mx = getattr(self, "vis_sims_max", None) or {}
        if not mx:
            return {}
        if getattr(self, "vis_max_utt", None) is None:
            return mx
        if (getattr(self, "vis_max_gen", None) != self._vc_refs_gen()
                or getattr(self, "vis_max_utt", None) != self.utt_id
                or time.monotonic()
                - float(getattr(self, "vis_max_t", 0.0)) > VC_SMOOTH_TTL):
            return {}
        return mx

    def _vc_book(self, sims, gen=None) -> dict:
        ""
        # Keep continuity for the UI separately. A past match must never
        # overwrite a new mismatch or renew its own timestamp on every call.
        self.vc_sims = dict(sims)
        display = dict(sims)
        held = False
        for r, s in self._vc_max().items():
            if r in display and s >= SPEAKER_THR and s > display[r]:
                display[r] = s
                held = True
        best = max(sims.values())
        base = getattr(self, "vis_best", None)
        if base is None:
            self.vis_best = best
        elif best >= base + VIS_RISE_STEP:
            self.vis_best = best
            self.vis_rise_t = time.monotonic()
        self.vis_sims = dict(sims)
        self.vis_sims_max = display
        self.vis_max_gen = gen if gen is not None else self._vc_refs_gen()
        self.vis_max_utt = self.utt_id
        if not held:
            self.vis_max_t = time.monotonic()
        return sims

    def _voice_live(self):
        ""
        if speaker is None:
            return None
        if self.voiced_n * 512 / SR < VIS_EMB_MIN:
            return None
        vp_req(getattr(self, "vc_src", "live"))
        slots = self._vc_init()
        embs = {r: v["emb"] for r, v in sess.voice.items()
                if v["emb"] is not None}
        ban_live = self._ban_live()
        gen = self._vc_refs_gen()
        # Do not assemble, align and hash the same dual-input audio at the
        # UI polling rate. Changes of model, ban or voice invalidate this path.
        if (getattr(self, "aux", None) is not None and self.vis_e_n >= 0
                and self.vc_state == "ready" and self.vc_gen == gen
                and self.vc_model == globals().get("speaker_rev", 0)
                and self.vis_max_utt == self.utt_id and self.vc_sims
                and not ban_live and not self._vc_due()):
            VP_STATS["skipped"] += 1
            return self.vc_sims
        aud = self._live_aud()
        if getattr(self, "aux", None) is not None:
            aud = Channel._asr_input(self, aud, len(self.buf))
        key = self._vc_sig(aud)
        forced = self.vis_e_n < 0
        same = (self.vc_key == key and self.vc_state == "ready")
        if same and not forced:
            VP_STATS["cache_hits"] += 1
            if self.vc_gen != gen:

                VP_STATS["sim_recomputes"] += 1
                sims = {r: float(v @ self.vc_emb) for r, v in embs.items()}
                self.vc_gen = gen
                if not sims:
                    self.vc_state = "empty"
                    self.vc_sims = None
                    self.vis_sims = None
                    return None
                return self._vc_book(sims, gen)
            if self.vis_sims:
                return self.vis_sims
        elif forced or self._vc_due():
            pass
        else:
            if (self.vc_gen == gen
                    and getattr(self, "vc_model", None)
                    == globals().get("speaker_rev", 0)):
                VP_STATS["skipped"] += 1
                return self.vis_sims

            self.vc_gen = None
            self.vc_sims = None
            self.vis_sims = None
            return None
        if not embs and not ban_live:

            fresh_speech = (abs(self.voiced_n - self.vis_e_n) * 512 / SR
                            >= VC_REFRESH_S)
            if (self.vc_noref != self.utt_id
                    or (self.vc_state == "error" and fresh_speech)):

                _tn = time.perf_counter()
                _en = VP_STATS["embeds"]
                _sp0 = getattr(speaker, "spawns", 0)   # (.181, P1.3)
                e = self._vc_embed(aud)
                _acc = getattr(self, "_acc", None)
                if _acc is not None:

                    _acc("warm" if getattr(speaker, "spawns", _sp0) != _sp0
                         else "lock",
                         time.perf_counter() - _tn,
                         VP_STATS["embeds"] - _en)
                self.vc_emb = e
                self.vis_emb = e
                self.vc_noref = self.utt_id
                self.vc_state = "ready" if e is not None else "error"

                self.vc_key = key
                self.vc_gen = gen
                self.vc_model = globals().get("speaker_rev", 0)
            VP_STATS["unneeded"] += 1
            self.vc_sims = None
            self.vis_e_n = self.voiced_n
            self.vc_t = time.monotonic()
            self.vc_cost = 0.0
            return None
        t0 = time.perf_counter()
        n0 = VP_STATS["embeds"]
        e0 = VP_STATS["errors"]
        _sp0 = getattr(speaker, "spawns", 0)

        epoch0 = sess.epoch
        utt0 = str(self.utt_id)
        rev0 = globals().get("speaker_rev", 0)
        _emb = (lambda a: self._vc_embed(a, True)) if forced else self._vc_embed
        e_res, sims = self._embed_slices(aud, embs, _emb,
                                         SPEAKER_THR,
                                         deep=self._gate_needed()
                                              and self._stretch() == 1.0)
        emb_s = time.perf_counter() - t0

        self._acc("warm" if getattr(speaker, "spawns", _sp0) != _sp0 else "lock",
                  emb_s, VP_STATS["embeds"] - n0)

        _se = getattr(self, "stop_evt", None)
        if ((_se is not None and _se.is_set())
                or sess.epoch != epoch0
                or str(self.utt_id) != utt0
                or globals().get("speaker_rev", 0) != rev0):
            VP_STATS["cancelled"] += 1
            return None

        if self._vc_refs_gen() != gen:
            gen = self._vc_refs_gen()
            embs = {r: v["emb"] for r, v in sess.voice.items()
                    if v["emb"] is not None}
        if e_res is not None and embs:
            sims = {r: float(v @ e_res) for r, v in embs.items()}
        self.vis_emb = e_res
        self.vc_key = key
        self.vc_emb = e_res
        self.vc_gen = gen
        self.vc_model = rev0
        self.vc_t = time.monotonic()
        self.vc_cost = emb_s
        self.vis_e_n = self.voiced_n
        if not sims:

            self.vc_state = "error" if VP_STATS["errors"] > e0 else "empty"
            self.vc_sims = None
            self.vis_sims = None
            return None
        self.vc_state = "ready"
        self.vc_sims = sims
        sims = self._vc_book(sims)
        if _DBG:
            dlg_log(f"dbg voice ({self.utt_id}): speech "
                    f"{self.voiced_n * 512 / SR:.1f}s win {len(aud) / SR:.1f}s "
                    f"emb {emb_s:.2f}s calls {VP_STATS['embeds'] - n0} "
                    + " ".join(f"{r}={s:.2f}" for r, s in sims.items()))
        return sims

    @staticmethod
    def _trust_score(role, sims):
        ""
        def thr_of(r):
            t = voice_gate.threshold(r)
            return SPEAKER_THR if t is None else t

        d_own = max(0.0, (thr_of(role) - sims.get(role, 0.0)) / 0.25)
        d_oth = 0.0
        other = "client" if role == "staff" else "staff"

        if sess.voice[other]["emb"] is not None and \
                sims.get(role, 0.0) < thr_of(role):
            d_oth = max(0.0, (sims.get(other, 0.0) - thr_of(other)) / 0.25)
        return min(1.0, max(d_own, d_oth))

    def _staff_mismatch(self, role, guess):
        """Count fresh, strongly negative staff matches independently of the routing peak."""
        key = getattr(self, "vc_key", None)
        gen = getattr(self, "vc_gen", None)
        ref = sess.voice["staff"]["emb"]
        emb = getattr(self, "vc_emb", None)
        if (role != "staff" or guess or cpu_product_mode()
                or not getattr(sess, "staff_confirmed", False)
                or not getattr(self, "vis", False) or ref is None or emb is None
                or key is None or gen is None or self.vc_state != "ready"
                or getattr(self, "brk_i", None) is not None
                or gen != self._vc_refs_gen()):
            self._staff_misses = None
            return 0
        hard = voice_gate.cap if sess.voice["client"]["emb"] is not None else None
        thr = voice_gate.threshold("staff", hard)
        sim = float(ref @ emb)
        # Keep the dual-mic allowance even if the witness flickers. Never demand
        # a stronger live match than the model's normal acceptance threshold.
        if thr is None or not sim < min(SPEAKER_THR, thr - BAL_GATE_SOFTEN):
            self._staff_misses = None
            return 0
        old = getattr(self, "_staff_misses", None)
        if old and old[:2] == (self.utt_id, gen):
            if old[2] == key or (self.vis_e_n - old[3]) * 512 < VC_REFRESH_S * SR:
                return old[4]
            n = old[4] + 1
        else:
            n = 1
        self._staff_misses = (self.utt_id, gen, key, self.vis_e_n, n)
        return n

    def _trust_check(self):
        ""
        if self.vis_dead:
            return
        role = self.resolved if self.resolved in ("staff", "client") \
            else (self.role if self.role in ("staff", "client") else None)

        guess = role is None and self.diar is not None
        if role != "staff":
            self._staff_misses = None
        if role is None and not guess:
            return
        self.vc_src = "trust"
        sims = self._voice_live()
        if not sims:
            self._staff_misses = None
            return
        if guess:
            role = max(sims, key=sims.get)
        if role not in sims or sess.voice[role]["emb"] is None:
            self._staff_misses = None
            return
        raw = Channel._trust_score(role, sims)
        ema = 0.5 * self.trust_d + 0.5 * raw

        if raw > ema:
            ema = max(ema, 0.75 * raw)

        now = time.monotonic()
        ema0 = ema

        own = sims.get(role, 0.0)
        base = getattr(self, "trust_best_own", None)
        if base is None:
            self.trust_best_own = own
        elif own >= base + VIS_RISE_STEP:
            self.trust_best_own = own
            self.trust_rise_t = now
        improved = ema0 < TRUST_STALL_FROM or \
            raw <= self.trust_last_raw - TRUST_SPIKE or \
            ema0 <= self.trust_last - TRUST_SPIKE or \
            now - getattr(self, "trust_rise_t", 0.0) < TRUST_STALL_S
        if improved:
            self.trust_stall_t = now
        elif now - self.trust_stall_t >= TRUST_STALL_S:
            ema = min(1.0, ema + TRUST_ESCALATE)
            dlg_log(f"trust stall ({self.utt_id}): voice stuck low for "
                    f"{now - self.trust_stall_t:.1f}s — doubt -> {ema:.2f}")
        self.trust_last = ema0
        self.trust_last_raw = raw
        self.trust_d = ema
        if self._witness_backs(role) and self.trust_d > BAL_TRUST_CAP:

            self.trust_d = BAL_TRUST_CAP
        # Proximity is not identity. A cached peak may still be useful for routing,
        # but must not mask several fresh mismatches with a confirmed staff voice.
        misses = Channel._staff_mismatch(self, role, guess)
        if misses:
            doubt = min(1., .4 * misses)
            hub.broadcast({"type": "trust", "id": self.utt_id, "d": doubt})
            if misses >= 3 and self.vis_e_n * 512 / SR >= VOICE_JUDGE_S:
                self._early_reject("staff", "mismatch")
            return
        self.trust_n += 1
        hub.broadcast({"type": "trust", "id": self.utt_id,
                       "d": round(self.trust_d, 2)})
        if (self.trust_d >= TRUST_KILL and self.trust_n >= 3
                and self.voiced_n * 512 / SR >= (VOICE_JUDGE_S
                                                 if getattr(self, "shared",
                                                            False) else 2.0)

                and (not guess or len(sims) == 2)

                and not self._witness_backs(role)

                and not self._loud_over_bg_ok(role)):
            self._early_reject(role, "trust", round(sims.get(role, 0.0), 2))

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _acc(self, name: str, dt: float, n: int = 1) -> None:
        ""
        w = getattr(self, "_w", None)
        if not isinstance(w, dict) or name not in w:
            return
        w[name] += dt
        wn = getattr(self, "_wn", None)
        if isinstance(wn, dict):
            wn[name] = wn.get(name, 0) + n
        if name == "lock":
            self._lock_cost = getattr(self, "_lock_cost", 0.0) + dt
            self._lock_calls = getattr(self, "_lock_calls", 0) + n

    def _live_text(self) -> bool:
        ""
        return asr is not None and asr.device in ("cuda", "vulkan")

    def _stretch(self) -> float:
        ""

        if not self._live_text():
            return 1.0
        if time.monotonic() >= getattr(self, "_lock_cool", 0.0):
            if getattr(self, "_lock_stretch", 1.0) != 1.0:
                self._lock_stretch = 1.0
            return 1.0
        return float(getattr(self, "_lock_stretch", 1.0))

    def _owner_every(self) -> float:
        ""
        if ORPHAN_MIN_S <= 0:
            return 1e9
        card = asr is not None and asr.device in ("cuda", "vulkan")
        base = OWNER_EVERY if card else OWNER_EVERY_CPU

        return base * min(self._stretch(), 1.35)

    def _owner_sims(self, blocks: int):
        ""
        if speaker is None or blocks <= 0 or len(self.buf) < blocks:
            return None
        try:
            e = self._vc_embed(np.concatenate(self.buf[-blocks:]), True)
        except Exception:
            return None
        if e is None:
            return None
        sims = {r: float(v["emb"] @ e) for r, v in sess.voice.items()
                if v["emb"] is not None}
        return sims or None

    def _owner_check(self, now) -> None:
        ""
        if ORPHAN_MIN_S <= 0 or speaker is None:
            return
        if not self.speaking or self.vis_dead or self.brk_i is not None:
            return
        if sum(1 for v in sess.voice.values() if v["emb"] is not None) < 2:
            return
        if self.voiced_n * 512 / SR < VIS_EMB_MIN:
            return
        if self._rising(2.0):
            return
        mx = self._vc_max()
        if not mx or max(mx.values()) < SPEAKER_THR:
            return
        nb = int(OWNER_SLICE_S * SR / 512)
        if len(self.buf) < nb:
            return

        win = np.concatenate(self.buf[-nb:])
        w_rms = float(np.sqrt(np.mean(win * win)))
        near = [float(np.sqrt(np.mean(b * b))) for b in self.buf[-3 * nb:]]
        med = float(np.median(near)) if near else 0.0
        if med <= 1e-4 or w_rms < OWNER_WIN_LEVEL * med:
            return

        try:

            voiced_win = sum(1 for v in self.vad.scan(self.buf[-nb:])
                             if v >= VAD_ON)
            if voiced_win * 512 / SR < OWNER_VAD_MIN_S:
                return
        except Exception:
            pass
        t0 = time.perf_counter()
        sims = self._owner_sims(nb)
        if not sims:
            return
        best = max(sims.values())
        if _DBG:
            dlg_log(f"dbg owner ({self.utt_id}): win {nb * 512 / SR:.1f}s "
                    f"emb {time.perf_counter() - t0:.2f}s "
                    + " ".join(f"{r}={s:.2f}" for r, s in sims.items()))
        if best >= SPEAKER_THR:

            who = max(sims, key=sims.get)
            mine = self.resolved if self.resolved in ("staff", "client") \
                else (self.role if self.role in ("staff", "client") else None)
            self._mark_own(mine is None or who == mine,
                           f"окно {nb * 512 / SR:.1f} с похоже на {who} "
                           f"({best:.2f}), пузырь у {mine}")

            if self.orphan_i >= 0:
                run_s = (len(self.buf) - self.orphan_i) * 512 / SR
                if run_s >= ORPHAN_MIN_S:
                    self._orphan_break(run_s)
                    return
            self.orphan_n = 0
            self.orphan_i = -1
            self.orphan_best = 0.0
            return
        if self.orphan_i < 0:
            self.orphan_i = max(0, len(self.buf) - nb)
            self.orphan_n = 1
            self.orphan_best = best
        else:
            self.orphan_n += 1
            self.orphan_best = max(self.orphan_best, best)

        self._mark_own(False, "ничейный голос: ни стаф, ни клиент")
        run_s = (len(self.buf) - self.orphan_i) * 512 / SR
        if run_s >= ORPHAN_MIN_S:
            self._orphan_break(run_s)

    def _split_clocks(self, cut):
        """Split before do_final so the head cannot claim the tail's capture time."""
        n = len(self.buf)
        times = list(getattr(self, "_buf_t", ()) or ())
        if len(times) != n:
            times = [None] * n
        flags = getattr(self, "_buf_v", None)
        if flags is None or len(flags) != n:
            # Legacy/injected buffers without live VAD decisions.
            try:
                flags = bytearray(int(v >= VAD_ON) for v in self.vad.scan(self.buf))
            except Exception:
                flags = bytearray()
            if len(flags) != n:
                flags = bytearray(n)
        self._buf_t = times[:cut]
        self._buf_v = flags[:cut]
        self.voiced_n = sum(self._buf_v)
        end = next((t for t in reversed(self._buf_t) if t is not None), None)
        if end is not None:
            self.last_voice = next((t for t, v in zip(reversed(self._buf_t),
                                                       reversed(self._buf_v))
                                    if v and t is not None), end)
            self.last_own = min(getattr(self, "last_own", end), self.last_voice)
        tail = times[cut:]
        limit = getattr(self, "_diar_ambiguous_at", None)
        limit = None if limit is None else max(0, limit - cut)
        return tail, flags[cut:], next((t for t in tail if t is not None), None), limit

    def _invalidate_crossing_read(self, cut):
        """A late speaker boundary may predate the last ASR result."""
        if getattr(self, "rec_blocks", 0) <= cut:
            return
        # Text offsets cannot be inferred from the fraction of audio retained.
        # Re-read just the head. The tail is owned by the next turn.
        _end_preview(self)
        self.rec_text = self.live_text = self.done_text = ""
        self.rec_blocks = self.done_blocks = self._draft_len = 0
        self._skip_spans = []
        self.seg_items = []
        self._pend_voice = self._bind_cand = None
        self._aud_blocks = cut

    def _restore_split(self, keep, clocks):
        """A continuation already contains its lead-in. Never add it twice."""
        times, flags, start, limit = clocks
        self._diar_ambiguous_at = limit
        self.hist.clear()
        self.buf_pre = 0
        self.buf = _turn_buffer(keep)
        self.buf_n = sum(map(len, keep))
        # These blocks have already passed through the same streaming decoder.
        Channel._mark_diar_start(self, self.buf_n)
        self._buf_t, self._buf_v = times, flags
        self.voiced_n = sum(flags)
        if start is not None:
            self.turn_cap = start
            self.last_voice = next((t for t, v in zip(reversed(times), reversed(flags))
                                    if v and t is not None), start)
            self.last_own = self.last_voice

    def _orphan_break(self, run_s: float) -> None:
        ""
        now = time.monotonic()
        start = int(self.orphan_i)
        if start >= len(self.buf):
            self.orphan_n = 0
            self.orphan_i = -1
            self.orphan_best = 0.0
            return

        win = max(run_s, PARTNER_LIVE_S)
        role = self.resolved or self.role
        backed = role != "staff" and self._partner_ok(role, win)
        if _DBG:
            dlg_log(f"dbg orphan probe ({self.utt_id}): полоса {win:.1f}s, "
                    f"роль {self.resolved or self.role}, "
                    f"{self._mic_say(win)}, bal "
                    f"{self._bal:.1f}/{self._bal_n}, rescue={backed}")
        if backed:
            if not getattr(self, "partner_orphan_held", False):
                self.partner_orphan_held = True
                dlg_log(f"orphan held by partner mic ({self.utt_id}): слепок "
                        f"никого не узнаёт, но второй микрофон слышит эту "
                        f"речь громче — пузырь не разрезан")
            return

        if run_s <= ORPHAN_QUIET_TAIL_S and self._is_quiet(
                np.concatenate(self.buf[start:])):
            if _DBG:
                dlg_log(f"dbg orphan quiet tail ({self.utt_id}): {run_s:.1f}s "
                        f"ничейного хвоста не громче планки шума — пузырь "
                        f"не разрезан")
            return
        nb = max(2, int(OWNER_BACK_S * SR / 512))
        embs = {r: v["emb"] for r, v in sess.voice.items()
                if v["emb"] is not None}
        head_is_band = start < 8
        if head_is_band:

            cut = None
            j = start
            for _ in range(3):
                j += nb
                if j + nb > len(self.buf):
                    break
                try:
                    e = self._vc_embed(
                        np.concatenate(self.buf[j:j + nb]), True)
                except Exception:
                    break
                if e is None:
                    break
                if max(float(v @ e) for v in embs.values()) >= SPEAKER_THR:
                    cut = j
                    break
            if cut is None:
                self.orphan_n = 0
                self.orphan_i = -1
                self.orphan_best = 0.0
                return
        else:
            for _ in range(3):
                j = start - nb
                if j < 8:
                    break
                try:
                    e = self._vc_embed(
                        np.concatenate(self.buf[j:start]), True)
                except Exception:
                    break
                if e is None:
                    break
                if max(float(v @ e) for v in embs.values()) >= SPEAKER_THR:
                    break
                start = j
            cut = self._cut_pause(start, span_s=0.8)

            band = self.buf[cut:len(self.buf) - int(OWNER_SLICE_S * SR / 512)]
            if len(band) >= 8:
                try:
                    e = self._vc_embed(np.concatenate(band), True)
                except Exception:
                    e = None
                if e is not None and max(
                        float(v @ e) for v in embs.values()) >= SPEAKER_THR:
                    self.orphan_n = 0
                    self.orphan_i = -1
                    self.orphan_best = 0.0
                    return
        if cut < 8 or cut >= len(self.buf):
            self.orphan_n = 0
            self.orphan_i = -1
            self.orphan_best = 0.0
            return
        head_s = cut * 512 / SR
        keep = list(self.buf[cut:])
        rec_keep = max(0, int(getattr(self, "_aud_blocks", cut)) - cut)
        role = self.resolved if self.resolved in ("staff", "client") \
            else (self.role if self.role in ("staff", "client") else None)
        mx = self._vc_max()
        head_was_own = (not head_is_band) and bool(self.vis) \
            and role is not None and mx.get(role, 0.0) >= SPEAKER_THR
        _head, _tail_sp = self._sp_split(cut)
        clocks = Channel._split_clocks(self, cut)
        del self.buf[cut:]
        self.buf_n = sum(len(b) for b in self.buf)
        self.last_split = now
        best = self.orphan_best
        self.orphan_n = 0
        self.orphan_i = -1
        self.orphan_best = 0.0
        dlg_log(f"voice orphan split on {self.role}-mic ({self.utt_id}): "
                f"{run_s:.1f}s речи ни на кого не похожа (sim {best:.2f}); "
                f"{head_s:.1f}s "
                f"{'закрыто пузырём' if head_was_own else 'гаснет'}, "
                f"{len(keep) * 512 / SR:.1f}s остаётся новым пузырём")
        if head_was_own:

            aud_b = int(getattr(self, "_aud_blocks", cut))
            full = getattr(self, "rec_text", "") or ""
            nch = int(round(min(1.0, cut / max(1, aud_b)) * len(full)))
            tail = full[nch:].strip()
            self.do_final(text=full[:nch].strip() or None)
        else:
            tail = ""
            self._early_reject(role or self.role, "orphan", round(best, 2))
            self.speaking = False
            self.buf.clear()
            self.buf_n = 0
        was_hidden = bool(getattr(self, "hidden", False))
        self._begin_turn(now, chain=self.sent_chain + 1, tref=clocks[2],
                         blk=getattr(self, "_turn_blk_src", None))
        if was_hidden:
            self.hidden = True
            self.hidden_t = now
        Channel._restore_split(self, keep, clocks)

        self._sp_install(_tail_sp, attr="pend")
        if tail:
            self.rec_text = tail
            self.live_text = tail
            self.rec_lang = getattr(self, "rec_lang", None) or self.last_lang
            self.rec_blocks = min(rec_keep, len(keep))

    @staticmethod
    def _voice_verdict(lang, prob: float, sims: dict, dur: float = None):
        ""
        if not sims:
            return None
        if len(sims) < 2:
            role = next(iter(sims))
            if sims[role] >= SPEAKER_THR:
                return role
            if role == "client" and \
                    sims[role] < SPEAKER_THR - SPEAKER_NOT:
                return "staff"
            return None
        best = "staff" if sims["staff"] >= sims["client"] else "client"
        if sims[best] < SPEAKER_THR:
            return None

        if (abs(sims["staff"] - sims["client"]) < SPEAKER_NOT and lang
                and prob >= LANG_GATE and sess.staff_lang != sess.cust_lang):
            if sess.cust_lang and lang == sess.cust_lang:
                return "client"
            if lang == sess.staff_lang:
                return "staff"
            return None

        if (best and lang and prob >= LANG_GATE
                and sess.cust_lang and sess.staff_lang != sess.cust_lang):
            if best == "client" and lang == sess.staff_lang:

                return "staff"
            if best == "staff" and lang == sess.cust_lang:
                return None
            if best == "client" and lang != sess.cust_lang:
                return None
        return best

    def _gate(self, lang=None, prob: float = 0.0):
        ""
        if self.diar is not None:
            return self._gate_v2(lang, prob)
        voiced = self.voiced_n * 512 / SR
        third = bool(lang and prob >= LANG_GATE
                     and lang not in (sess.staff_lang, sess.cust_lang)
                     and not confused(lang, sess.staff_lang))
        if sess.dialog_state == "wait_client":
            if self.role == "staff" and not self.shared:
                return False
            if lang and prob >= 0.55 and lang != sess.staff_lang \
                    and voiced >= MIN_FIRST_S \
                    and not (confused(lang, sess.staff_lang)
                             and prob < LANG_GATE):
                self.resolved = "client"
                return True
            return False
        self.vc_src = "gate"
        sims = self._voice_live()
        if sims is None and (sess.voice["staff"]["emb"] is not None or
                             sess.voice["client"]["emb"] is not None):

            return False
        if not self.shared:

            if sess.voice[self.role]["emb"] is None:
                return voiced >= 1.0
            sims = sims or {}
            if self.role not in sims:
                return False
            sim = sims[self.role]
            if sim >= SPEAKER_THR:
                return True
            if sim >= SPEAKER_THR - VIS_REJECT_MARGIN or voiced < VIS_REJECT_S:
                return False
            self._early_reject(self.role, "voice", round(sim, 2))
            return False

        col = self._col_of_lang(lang) if lang and prob >= LANG_GATE else None
        if col is None and sims:
            col = self._voice_verdict(lang, prob, sims, voiced)
        if col and not (col == "staff" and third):

            if sess.voice[col]["emb"] is None:
                self.resolved = col
                return True
            sims = sims or {}
            if col not in sims:
                return False
            hard = (voice_gate.cap if voiced >= CONFIRM_MIN_S
                    and len(sims) >= 2 else None)
            ok, _thr = voice_gate.allows(col, sims[col], hard)
            if ok:
                self.resolved = col
                return True

            judge_at = max(VIS_REJECT_S, VOICE_JUDGE_S)
            if voiced >= judge_at and not self._rising(judge_at) \
                    and not self._loud_over_bg_ok(col):

                self._early_reject("unknown", "voice", round(sims[col], 2))
            return False
        bs = max(sims.values()) if sims else 0.0
        if prob >= 0.6 and staff_hint(lang, prob, sess.staff_lang):
            self.resolved = "staff"
            return True
        judge_at = max(VIS_REJECT_S, VOICE_JUDGE_S)

        if third:
            if voiced >= judge_at and not self._rising(judge_at):
                self._early_reject("unknown", "voice", round(bs, 2))
            return False
        if sims and len(sims) == 2 and voiced >= judge_at and \
                not self._rising(judge_at) and \
                lang is not None and \
                not staff_hint(lang, prob, sess.staff_lang) and \
                not self._loud_over_bg_ok("client"):

            self._early_reject("unknown", "voice", round(bs, 2))
            return False

        return False

    def _ban_role(self):
        ""
        r = getattr(self, "resolved", None)
        if r in ("staff", "client"):
            return r
        return None if self.shared else self.role

    def _ban_live(self):
        ""
        if not VOICE_BAN_ON:
            return []
        now = time.monotonic()
        out = []
        for r in ("staff", "client"):
            lst = sess.voice_ban.get(r) or []
            keep = [(b, t) for b, t in lst if now - t <= VOICE_BAN_TTL]
            if len(keep) != len(lst):
                sess.voice_ban[r] = keep
            out += [(r, b) for b, _t in keep]
        return out

    def _ban_hit(self, e, role=None):
        ""
        if not VOICE_BAN_ON or e is None:
            return None
        mine = role in ("staff", "client")
        scope = (role,) if mine else ("staff", "client")
        x = VOICE_BAN_X if mine else VOICE_BAN_STRICT_X
        now = time.monotonic()
        for r in scope:
            lst = sess.voice_ban.get(r) or []
            keep = [(b, t) for b, t in lst if now - t <= VOICE_BAN_TTL]
            if len(keep) != len(lst):
                sess.voice_ban[r] = keep
            for b, _t in keep:
                sim = float(e @ b)
                if sim >= x:
                    return r, sim
        return None

    def _early_reject(self, role, kind, sim=None):
        ""
        if self.vis_dead:
            return
        self.vis_dead = True
        dlg_log(f"early reject ({role}/{kind}, sim={sim}) {self.utt_id}")
        hub.broadcast({"type": "dropped", "id": self.utt_id})

    def _foreign_proof(self, lang, prob: float, e=None):
        ""
        pair = (norm_lang(sess.staff_lang), norm_lang(sess.cust_lang or ""))
        if lang and norm_lang(lang) not in pair and prob >= LANG_GATE:
            return True, f"det={lang}/{prob:.2f} — язык вне пары"
        if e is not None:
            sims = {r: float(e @ v["emb"]) for r, v in sess.voice.items()
                    if v.get("emb") is not None}
            if len(sims) == 2 and max(sims.values()) < SPEAKER_THR:
                return True, "голос: " + " ".join(
                    f"{r}={s:.2f}" for r, s in sorted(sims.items()))
        return False, ""

    def _relisten_own(self, audio, iso, alt):
        ""
        if (audio is None or asr is None
                or not getattr(asr, "available", True)
                or len(audio) / SR > RELISTEN_MAX_S):
            return None
        t2, i2, _p2 = _asr_tr(audio, iso, getattr(self, "cap", None))
        t2 = (t2 or "").strip()
        if not t2 or (i2 is not None and i2 != iso):
            return None
        if text_lang_conflict(t2, (sess.staff_lang, sess.cust_lang),
                              FOREIGN_MIN) or text_garbage(t2):
            return None
        if alt and not text_speaks(t2, iso, alt):
            return None
        return t2, iso

    def _third_watch(self, lang, prob, text=None):
        ""
        hidden = self.hidden = getattr(self, "hidden", False)

        fam = lang_family(sess.staff_lang, sess.cust_lang)
        third = bool(sess.cust_lang and lang and norm_lang(lang)
                     not in fam) \
            or bool(sess.cust_lang and text
                    and text_lang_conflict(text, fam, FOREIGN_MIN))
        if not third:
            if not hidden:
                return False
            if time.monotonic() - getattr(self, "hidden_t", 0.0) \
                    > THIRD_GRACE_S:
                return True
            self.hidden = False
            dlg_log(f"third-lang doubt cleared: det={lang}/{prob:.2f}, "
                    f"bubble back ({self.utt_id})")
            return False
        if not hidden:
            self.hidden = True
            self.hidden_t = time.monotonic()
            why = ("language" if lang and norm_lang(lang) not in fam
                   else "letter")
            dlg_log(f"third {why} {lang}/{prob:.2f}: bubble hidden "
                    f"({self.utt_id}, {self.voiced_n * 512 / SR:.1f}s in)")
            hub.broadcast({"type": "hide", "id": self.utt_id})
        return True

    # ------------------------------------------------------------------ V2
    def _invalidate_diar(self):
        """A reset can assign channel zero to a different person."""
        if getattr(self, "drows", None) is not None:
            self.drows.clear()
        if getattr(self, "bus", None) is not None:
            self.bus.reset()
        self.diar_prev = self.diar_ch = None
        self.diar_ov = 0.
        self._diar_gap = True
        self.turn_d0 = 0

    def _mark_diar_start(self, rewind):
        self._diar_n = None
        self.turn_d0 = sum(len(r) for r in getattr(self, "drows", ()))
        offset = getattr(getattr(self, "diar", None), "row_offset", None)
        if offset is not None:
            self.turn_d0 = max(0, self.turn_d0 + offset(rewind))

    def _current_diar(self, need, *, head=False):
        """Read only this turn, in row coordinates shared by all three consumers."""
        if getattr(self, "_diar_gap", False) or not self.drows:
            return None
        count = sum(map(len, self.drows)) - self.turn_d0
        bound = getattr(self, "_diar_n", None)
        valid = count if bound is None else min(count, bound)
        if valid <= 0:
            return None
        take = min(valid, need)
        # At final() the suffix can belong to the next speaker. Exclude it
        # even after the PCM buffer has been cleared.
        skip = count - (take if head else valid)
        rows = self._drows_tail(take + skip)
        end = len(rows) - skip
        return rows[end-take:end]

    def _trim_drows(self) -> None:
        ""
        if len(self.drows) <= 240:
            return
        cut_rows = sum(len(r) for r in self.drows[:-180])
        self.drows = self.drows[-180:]

        self.turn_d0 = max(0, int(getattr(self, "turn_d0", 0)) - cut_rows)

    def _drows_tail(self, need: int) -> np.ndarray:
        ""
        acc = 0
        part = []
        for r in reversed(self.drows):
            part.append(r)
            acc += len(r)
            if acc >= need:
                break
        part.reverse()
        return np.concatenate(part, axis=0)

    def _router_diar(self):
        ""
        empty = {"staff": 0.0, "client": 0.0}
        if self.diar is None or not self.drows:
            return None, 0.0, empty
        n = max(1, int(DIAR_LOOKBACK_S / 0.01))
        m = max(1, int(DIAR_OVER_S / 0.01))
        rows = Channel._current_diar(self, max(n, m))
        if rows is None:
            self.diar_prev = None
            self.diar_ov = 0.
            return None, 0.0, empty
        seg = rows[-n:]
        ch, conf = self.bus.dominant(seg, prev=getattr(self, "diar_prev", None),
                                     hyst_in=DIAR_HYST_IN,
                                     hyst_out=DIAR_HYST_OUT,
                                     min_run_s=DIAR_MIN_RUN_S)
        self.diar_prev = ch

        self.diar_ov = v2core.overlap_share(rows[-m:] if len(rows) > m else rows)
        darg = self.bus.arg(ch, conf)
        return ch, conf, darg

    def _router_eval(self, lang=None, prob=0.0):
        ""
        self.vc_src = "router"
        sims = self._voice_live() or {}
        ch, conf, darg = self._router_diar()
        mic, bias = self._mic_hint()
        sc = v2core.score_roles(darg, sims, mic, lang, prob,
                                sess.staff_lang, sess.cust_lang,
                                _confuse_set(sess.staff_lang),
                                mic_bias=bias,
                                lang_bias=ROUTER_LANG_BIAS)
        return sc, sims, ch, conf, darg

    def _push_scores(self):
        ""
        if self.diar is None:
            return
        mic = "shared" if self.shared else self.role
        if not self.speaking:
            hub.broadcast({"type": "scores", "mic": mic, "staff": 0.0,
                           "client": 0.0, "decided": None, "on": False})
            return
        sc = getattr(self, "last_sc", None)
        sims = getattr(self, "vis_sims", None) or {}
        if sc is None and not sims:
            return
        if sc is None:
            sc = (0.0, 0.0)
        q = self.last_prob if self.last_lang else 0.8

        dec = self._lang_authority(
            v2core.decide({"staff": sc[0], "client": sc[1]}, q,
                          margin=ROUTER_MARGIN, minimum=ROUTER_MIN),
            self.last_lang, self.last_prob, sims)
        hub.broadcast({"type": "scores", "mic": mic,
                       "staff": round(sc[0], 3),
                       "client": round(sc[1], 3),

                       "sv": {r: round(v, 3) for r, v in sims.items()},
                       "decided": dec, "on": True})

    def _push_enroll(self, role, allowed, secs, why: str | None = None):
        ""
        with sess.lock:
            epoch = getattr(sess, "epoch", 0)
            if getattr(self, "epoch", epoch) != epoch:
                return
            if sess.voice[role]["emb"] is not None:
                sess.meter.done_now(role, True)
            p = sess.meter.add(role, secs, allowed)
            done = sess.voice[role]["emb"] is not None
        shown = getattr(self, "enroll_shown", None)
        if shown is None:
            shown = self.enroll_shown = {}
        state = (p, done, why)
        if shown.get(role) != state:
            shown[role] = state
            hub.broadcast({"type": "enroll", "role": role, "pct": p,
                           "done": bool(done), "why": why, "session": epoch})

    def _gate_near_miss(self, role, sim, sims, thr, dur,
                        text: str) -> bool:
        ""
        if GATE_NEAR <= 0 or thr is None or sim is None:
            return False
        if not self.shown:

            return False
        if sim < float(thr) - GATE_NEAR:
            return False
        if dur is None or float(dur) < CONFIRM_MIN_S:
            return False
        other = "client" if role == "staff" else "staff"
        so = (sims or {}).get(other)
        if so is None or sim - float(so) < GATE_NEAR_SEP:
            return False
        own = sess.staff_lang if role == "staff" else sess.cust_lang
        rival = sess.cust_lang if role == "staff" else sess.staff_lang
        return bool(own) and text_speaks(text, own, rival)

    def _gate_needed(self) -> bool:
        ""
        if voice_client_on():
            return True
        cl = sess.cust_lang
        if not cl:
            return True
        lang = getattr(self, "last_lang", None)
        prob = float(getattr(self, "last_prob", 0.0) or 0.0)
        return not (lang == cl and prob >= LANG_GATE)

    def _client_by_lang(self, lang, prob: float, text: str = "") -> bool:
        ""
        cl = sess.cust_lang
        if not cl:
            return False
        if not lang:

            return text_lang_proof(text or "", cl) >= 1.0
        if lang == cl and prob >= LANG_GATE:
            return True
        return text_lang_proof(text or "", cl) >= 1.0

    @staticmethod
    def _short_voice_conflict(sim, threshold, dur):
        # Short embeddings have high variance. Only act on large differences.
        return (sim is not None and threshold is not None and 0 < dur < 1.
                and sim < min(SPEAKER_NOT, float(threshold) - SPEAKER_NOT))

    def _opening_staff(self, lang, prob, text):
        """An unconfirmed staff reply after the client has opened the conversation."""
        return (getattr(sess, "mic_profile", None) == "dual_omni"
                and getattr(self, "shared", False) and getattr(self, "aux", None) is not None
                and sess.active and sess.dialog_state == "open"
                and getattr(self, "_sess_epoch", sess.epoch) == sess.epoch
                and not getattr(self, "hidden", False) and not getattr(self, "vis_dead", False)
                and not sess.staff_confirmed and sess.voice["staff"]["emb"] is None
                and not getattr(self, "_aux_owned", False)
                and getattr(self, "resolved", None) == "staff"
                and lang == sess.staff_lang and sess.cust_lang and lang != sess.cust_lang
                and float(prob or 0.) >= max(.85, LANG_GATE) and _staff_source_ok(text, lang)
                and text_speaks(text, lang, sess.cust_lang))

    def _early_diar_mark(self):
        # _pair_diar_change needs 750 ms on *both* sides. A candidate closer
        # to onset is unusable as proof, but stays a fence for enrollment.
        cut = getattr(self, "brk_i", None)
        return (cut is not None and getattr(self, "brk_src", None) == "diar"
                and 0 < (cut - getattr(self, "buf_pre", cut)) * 512 < .75 * SR
                and getattr(self, "_diar_ambiguous_at", None) is None
                and getattr(self, "diar_ov", 0.) < DIAR_OVER_SHARE)

    def _shifted_reply(self, lang, prob, text, client_sim):
        """Do not reject an unconfirmed reply against the previous speaker's voice."""
        snap = getattr(self, "_side_snap_pre", None) or {}
        sample = getattr(self, "_sp_last_info", None) or {}
        return (snap.get("turn") == getattr(self, "turn", -1)
                and snap.get("tier") == "shift" and snap.get("position_change")
                and not any(snap.get(k) for k in ("veto", "disputed", "pair_clock",
                                                 "mixed_voice", "distant_staff", "pair_side"))
                and sample.get("src") == "spans" and sample.get("ok")
                and sample.get("secs", 0.) >= SPEAKER_MIN_UTT
                and client_sim is not None and SPEAKER_THR - SPEAKER_NOT <= client_sim < SPEAKER_THR
                and Channel._opening_staff(self, lang, prob, text))

    def _check_reply_resume(self):
        """Keep new frames out of ASR until the extra opening wait is justified."""
        cut = self._reply_check_at
        if not sess.active or getattr(self, "_sess_epoch", sess.epoch) != sess.epoch:
            self._clear_turn_audio()
            return True
        flags = self._buf_v
        if cut >= len(flags) or not flags[cut]:
            self._reply_check_at = None
            return False
        # Buffer only the start of the reply. Finish early on new silence.
        # Capture, VAD and diarization have already consumed these blocks.
        if (len(flags) - cut < 32 and any(flags[-8:]) and self._own
                and not self.vis_dead and not self.hidden and self.buf_n < MAX_TURN*SR):
            return True
        self._reply_check_at = None
        if (speaker is not None and self._own and not self.vis_dead and not self.hidden
                and not overloaded() and Channel._early_diar_mark(self)
                and Channel._opening_staff(self, self.rec_lang, self.last_prob, self.rec_text)
                and self._lock_span(self._reply_voice_agrees, _turn_pcm(self.buf), cut, speaker)):
            self._reply_matched_at = cut
            return False
        # A different or unverifiable voice gets the original independent turn.
        # Retain a little of the silence before its VAD onset for ASR.
        self._pend_voice = self._bind_cand = None
        dlg_log(f"first reply ({self.utt_id}): separate after pause")
        Channel._split_voice_buffer(self, max(1, cut - 4))
        return True

    def _paused_reply_matches(self, audio, spans, snap, eng):
        """Check two short speech islands on the same input for translation only.

        No concatenation across a suspected speaker change. No embeddings
        from this check are retained, assigned to a role or used for training.
        """
        flags = getattr(self, "_buf_v", ())
        cut = getattr(self, "brk_i", None)
        if (not snap or not spans or cut is None or cut != spans.get("pending_cut")
                or snap.get("turn") != self.turn or snap.get("side") != "staff"
                or snap.get("tier") != "level" or not 0 < snap.get("conf", 0.) < SIDE_TRANSLATE_CONF
                or any(snap.get(k) for k in ("disputed", "veto", "pair_clock", "mixed_voice",
                                              "distant_staff", "pair_side", "two_positions"))
                or getattr(sess, "_staff_check", None) is not None
                or not self._own or self._cpu_restored
                or getattr(self, "_turn_gen", None) != getattr(self, "_src_gen", None)
                or self._skip_spans or getattr(self, "_diar_ambiguous_at", None) is not None
                or self.diar_ov >= DIAR_OVER_SHARE or not asr_on_card() or overloaded()
                or len(flags) != spans.get("nb") or audio.size != len(flags)*512
                or audio.size > 6*SR):
            return False
        voiced = np.flatnonzero(flags)
        gaps = np.flatnonzero((np.diff(voiced) - 1) * 512 >= SPLIT_RESUME_S * SR)
        if len(gaps) != 1 or len(voiced)*512 < SPEAKER_MIN_UTT*SR:
            return False
        n = int(gaps[0]) + 1
        if min(n, len(voiced) - n)*512 < .60*SR:
            return False
        left, right = int(voiced[n-1]) + 1, int(voiced[n])
        if not ((self.brk_src == "pause" and cut == right)
                or (Channel._early_diar_mark(self) and cut < left)):
            return False
        if getattr(self, "_reply_matched_at", None) == right:
            return True
        return self._lock_span(self._reply_voice_agrees, audio, right, eng)

    def _reply_voice_agrees(self, audio, right, eng):
        """One bounded check of the two sides of a pause. Keep no samples."""
        flags = self._buf_v
        if (not 0 < right < len(flags) or not flags[right] or len(flags)*512 != audio.size
                or audio.size > 6*SR or self._skip_spans or self._cpu_restored
                or getattr(self, "_turn_gen", None) != getattr(self, "_src_gen", None)):
            return False
        head, tail = np.flatnonzero(flags[:right]), np.flatnonzero(flags[right:])
        if min(len(head), len(tail))*512 < .60*SR:
            return False
        left = int(head[-1]) + 1
        if (right - left)*512 < SPLIT_RESUME_S*SR:
            return False
        # Retain consonants cropped by VAD. Padding cannot cross the gap
        # midpoint, run into another voiced region, or add to voiced time.
        middle = (left + right) // 2
        pad = min(LEADIN_BLOCKS, 12)  # up to 384 ms before and 256 ms after speech
        a = audio[max(0, int(head[0])-pad)*512:min(middle, left+8)*512]
        b = audio[max(middle, right-pad)*512:(right+int(tail[-1])+1+8)*512]
        epoch, rev = sess.epoch, getattr(sess, "lang_rev", None)
        try:
            first, second = eng.embed(a), eng.embed(b)
            if not float(first @ second) >= SPEAKER_THR:
                return False
            with sess.lock:
                if (not sess.active or sess.epoch != epoch or getattr(sess, "lang_rev", None) != rev
                        or str(self.utt_id) in sess.dropped or sess.staff_confirmed):
                    return False
                client = sess.voice["client"]["emb"]
                return all((client is None or float(v @ client) < SPEAKER_THR - SPEAKER_NOT)
                           and self._ban_hit(v, "staff") is None for v in (first, second))
        except Exception as exc:
            dlg_log(f"first reply comparison unavailable: {type(exc).__name__}")
            return False

    def _route_final_v2(self, e, lang, prob, dur, text: str = ""):
        ""
        entry_id = self.utt_id

        hit = self._ban_hit(e, self._ban_role())
        if hit is not None:
            dlg_log(f"final: banned voice {hit[0]} (sim={hit[1]:.2f}) "
                    f"— phrase dropped ({entry_id})")
            hub.broadcast({"type": "dropped", "id": entry_id})
            return None
        sims = {}
        for r in ("staff", "client"):
            emb = sess.voice[r]["emb"]
            if emb is not None:
                sims[r] = float(e @ emb)
        ch, conf, darg = self._router_diar()
        mic, bias = self._mic_hint(update=True)
        sc = v2core.score_roles(darg, sims, mic, lang, prob,
                                sess.staff_lang, sess.cust_lang,
                                _confuse_set(sess.staff_lang),
                                mic_bias=bias,
                                lang_bias=ROUTER_LANG_BIAS)
        role = v2core.decide(sc, prob if lang else 0.8,
                             margin=ROUTER_MARGIN, minimum=ROUTER_MIN)
        voice_ok = False

        if sims:
            bs = max(sims.values())
            best = max(sims, key=sims.get)
            if bs >= SPEAKER_THR:

                cs = sims.get("client")
                if (best == "staff" and sess.cust_lang
                        and lang == sess.cust_lang and prob >= LANG_GATE
                        and sess.cust_lang != sess.staff_lang
                        and ((cs is not None
                              and cs >= sims["staff"] - SPEAKER_NOT)
                             or (cs is None and text_lang_proof(
                                 text or "", sess.cust_lang) >= 1.0))):
                    best = "client"

                flip = (best == "client" and self.shared
                        and sess.cust_lang != sess.staff_lang
                        and ((lang == sess.staff_lang
                              and prob >= LANG_GATE)
                             or (text and sess.cust_lang
                                 and text_speaks(text, sess.staff_lang,
                                                 sess.cust_lang)))
                        and (sess.cust_lang is None
                             or lang != sess.cust_lang))
                if flip:
                    dlg_log("final: voice looks like client but phrase "
                            "speaks staff language — treat as staff")
                    if ch is not None and self.bus.bind.get(ch) == "client":
                        self.bus.bind.pop(ch)
                    role = "staff"
                    voice_ok = sims.get("staff", -1.0) >= SPEAKER_THR
                else:
                    if role is not None and role != best \
                            and darg.get(role, 0.0) < 1e-9:
                        dlg_log(f"final: voice '{best}' overrides "
                                f"router '{role}'")
                    role, voice_ok = best, True
            else:

                third = bool(lang and prob >= LANG_GATE
                             and lang not in (sess.staff_lang,
                                              sess.cust_lang)
                             and not confused(lang, sess.staff_lang))
                if third:
                    dlg_log(f"unknown voice + third language: det={lang} "
                            f"prob={prob:.2f} sim={bs:.2f}")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return None

        if (not voice_client_on() and sess.cust_lang and lang
                and prob >= LANG_GATE
                and lang not in (sess.staff_lang, sess.cust_lang)
                and not confused(lang, sess.staff_lang)):

            dlg_log(f"final: third language {lang}/{prob:.2f} with no "
                    f"client voice memory — dropped")
            hub.broadcast({"type": "dropped", "id": entry_id})
            return None
        auth = self._lang_authority(role, lang, prob, sims)
        if (not voice_client_on() and auth != "client"

                and (sims.get("staff") or 0.0) < SPEAKER_THR + SPEAKER_NOT
                and self._client_by_lang(lang, prob, text)):

            dlg_log("final: client language wins — client column "
                    "without voice check")
            auth = "client"
        if auth != role:
            dlg_log(f"final: staff -> client by client language "
                    f"{lang}/{prob:.2f}")
            role = auth
            if ch is not None and self.bus.bind.get(ch) == "staff":
                self.bus.bind.pop(ch)

        if (role == "client" and not voice_ok
                and sess.voice["staff"]["emb"] is None
                and not self._partner_ok("client")):
            not_client = ("client" not in sims
                          or sims["client"] < SPEAKER_THR - SPEAKER_NOT)
            client_lang = (sess.cust_lang and lang and prob >= LANG_GATE
                           and lang == sess.cust_lang)
            if not client_lang and sess.cust_lang:
                client_lang = text_lang_proof(text or "",
                                              sess.cust_lang) >= 1.0
            if not_client and not client_lang:
                dlg_log("final: diar insists 'client', voice is not client "
                        "and staff unenrolled — treat utterance as staff")
                role = "staff"
        if role is None:

            if staff_hint(lang, prob, sess.staff_lang):
                role = "staff"
            elif (sims and "client" in sims
                  and sims["client"] < SPEAKER_THR - SPEAKER_NOT):
                role = "staff"
            elif not self.shared:
                role = self.role
            elif (time.monotonic() < sess.staff_tail_until
                  and lang != sess.cust_lang):
                role = "staff"
            elif len(sims) == 2 and dur >= VIS_REJECT_S:
                wr, _ww = self._witness()
                if wr is not None:

                    dlg_log(f"final: neither known voice, but second mic "
                            f"louder — role '{wr}' by physics")
                    role = wr
                else:

                    dlg_log("final: two known voices, neither matches — "
                            f"stranger dropped (det={lang}/{prob:.2f})")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return None
            else:
                role = "client"

        if not self.shared and role != self.role and self._peer_has_role(role):
            dlg_log(f"crosstalk: {self.role}-mic heard '{role}' speech, "
                    f"owner covers it — dropped")
            hub.broadcast({"type": "dropped", "id": entry_id})
            return None

        if (not voice_client_on() and role == "client"
                and not self._client_by_lang(lang, prob, text)):

            dlg_log("final: client column is language-only — phrase goes "
                    "to staff queue")
            role = "staff"
        vrole = sess.voice[role]
        if (not voice_client_on() and role == "client"):

            voice_ok = True
        elif vrole["emb"] is not None:
            hard = (voice_gate.cap
                    if dur >= CONFIRM_MIN_S and len(sims) >= 2 else None)
            ok_gate, gthr = voice_gate.allows(role, sims.get(role), hard)
            if (not ok_gate and getattr(self, "aux", None) is not None
                    and Channel._short_voice_conflict(sims.get(role), gthr, dur)):
                # A loud fallback input cannot undo a clear mismatch.
                self._pend_voice = self._bind_cand = None
                hub.broadcast({"type": "dropped", "id": entry_id})
                dlg_log(f"voice gate: {role} short mismatch — dropped")
                return None
            if not ok_gate and dur < 1.0:
                self.quiet_rescued = True
                dlg_log(f"voice gate: {role} short window "
                        f"({dur:.1f}s) — no evidence, not punished")
                ok_gate = True
            if not ok_gate and gthr is not None and self._witness_backs(role) \
                    and (sims.get(role) or 0.0) >= gthr - BAL_GATE_SOFTEN:
                dlg_log(f"voice gate: {role} sim={sims.get(role, 0.0):.2f} "
                        f"ниже порога {gthr:.2f}, но свой микрофон явно "
                        f"громче — пускаем (dual_cardioid)")
                ok_gate = True
            if not ok_gate and gthr is not None and self._rescue_soften() \
                    and (sims.get(role) or 0.0) >= gthr - self._rescue_soften():

                dlg_log(f"voice gate: {role} sim={sims.get(role, 0.0):.2f} "
                        f"ниже порога {gthr:.2f}, но фразу спасли из тихого "
                        f"отсека (говорящие кадры шумнее шума на планку) — "
                        f"пускаем, подпись не учим")
                ok_gate = True
            if not ok_gate and self._gate_near_miss(
                    role, sims.get(role), sims, gthr, dur, text):

                dlg_log(f"voice gate: {role} sim="
                        f"{sims.get(role, 0.0):.2f} впритирку к "
                        f"{gthr:.2f}: письмо своё, голос ближе к своей "
                        f"колонке, пузырь показан — пускаем, подпись "
                        f"не учим")
                ok_gate = True
            if not ok_gate and self._partner_voice_ok(role, sims.get(role), dur):

                self.quiet_rescued = True
                self.partner_backed = True
                dlg_log(f"voice gate: {role} sim={sims.get(role, 0.0):.2f} "
                        f"ниже порога "
                        f"{gthr if gthr is not None else '?'} — но второй "
                        f"микрофон слышит эту речь явно громче, пускаем, "
                        f"подпись не учим")
                ok_gate = True
            if not ok_gate and self._loud_over_bg_ok(role):

                lv = self._loud_over_bg()
                dlg_log(f"voice gate: {role} sim={sims.get(role, 0.0):.2f} "
                        f"ниже порога "
                        f"{gthr if gthr is not None else '?'} — но речь "
                        f"громче фона на {lv[0]:.1f} dB ({lv[1]:.1f} с), "
                        f"пускаем, подпись не учим")
                ok_gate = True
            if not ok_gate:
                if role == "client" and self._shifted_reply(lang, prob, text, sims.get("client")):
                    # Diarization still points to the previous speaker. Keep this
                    # turn provisional and let the normal translation vetoes run.
                    self._side_snap_pre = dict(self._side_snap_pre, reply_only="shift")
                    self._pend_voice = self._bind_cand = None
                    self.turn_role = "staff"
                    dlg_log(f"first reply ({entry_id}): changed position, verify as staff")
                    return "staff", False
                voice_gate.reject(role)
                dlg_log(f"voice gate: {role} rejected "
                        f"(sim={sims.get(role, 0.0):.2f} "
                        f"thr={gthr if gthr is None else round(gthr, 2)}) "
                        f"det={lang}/{prob:.2f}")
                if ch is not None and self.bus.bind.get(ch) == role:
                    self.bus.bind.pop(ch)

                hub.broadcast({"type": "dropped", "id": entry_id})
                return None

        self.turn_role = role

        allowed_client = (sess.cust_lang is None or not lang
                          or lang == sess.cust_lang)
        self._pend_voice = {
            "role": role, "e": e, "dur": dur, "voice_ok": voice_ok,

            "allow": (self._staff_lesson_ok(lang, prob) if role == "staff"
                      else allowed_client),
            "lang": lang, "prob": float(prob or 0.0),
            "utt": self.utt_id,
        }

        if (role == "client" and sess.cust_lang and lang == sess.cust_lang
                and prob >= LANG_GATE and not voice_ok
                and sims.get("staff", 0.0) < SPEAKER_THR
                and ch is not None and self.bus.bind.get(ch) == "staff"):
            self.bus.bind.pop(ch)
            dlg_log(f"diar ch{ch} released from staff: client language "
                    f"{lang}/{prob:.2f}")
        strong = voice_ok or bool(
            lang and prob >= LANG_GATE
            and ((role == "staff" and lang == sess.staff_lang)
                 or (role == "client" and sess.cust_lang
                     and lang == sess.cust_lang))
            and voice_gate.threshold(role) is None
            and sims.get(role, 1.0) >= SPEAKER_THR)

        if strong:
            self._bind_cand = (ch, role, conf)
        dlg_log(f"router final: role={role} vok={voice_ok} "
                f"s={sc['staff']:.2f} c={sc['client']:.2f} "
                + ("sims=" + " ".join(f"{k}:{v:.2f}"
                                      for k, v in sorted(sims.items()))
                   + " " if sims else "")
                + f"diar=ch{ch}/{conf:.2f} mic={mic} det={lang}/{prob:.2f}")
        return role, voice_ok

    def _settle(self, cand, hold=None, confirmed=False):
        ""
        if hold is None:
            hold = DECIDE_HOLD_S
        if cand == self.resolved:
            return True

        if self.resolved is not None and not confirmed \
                and getattr(self, "diar_ov", 0.0) >= DIAR_OVER_SHARE:
            return False
        now = time.monotonic()
        if cand != getattr(self, "cand_role", None):
            self.cand_role = cand
            self.cand_t = now
        return now - self.cand_t >= hold

    def _cross_floors(self):
        """The meters can be absent or still reporting digital silence."""
        p, a = getattr(self, "stats", None), getattr(self, "astats", None)
        pair = getattr(p, "noise_db", None), getattr(a, "noise_db", None)
        if all(v is not None and math.isfinite(v) and -100. < v < 0. for v in pair):
            return pair
        return None

    def _staff_gain_match(self, mine, peer, reverse):
        """Is the apparent leak explained by a stable input gain difference?

        Only discounts a raw dB veto for an already identified staff draft.
        It cannot pick a language or a role, accept a final or train the lock.
        """
        floors = getattr(self, "_turn_floors", None)
        ac = getattr(self, "ac", None)
        if (not floors or ac is None or sess.mic_profile != "dual_omni"
                or self._aux_owned or self.vis or not sess.cust_lang
                or sess.staff_lang == sess.cust_lang or self.rec_lang != sess.staff_lang):
            return False
        current = Channel._cross_floors(self)
        if current is None or not all(-100. < v < 0. for v in floors):
            return False
        own, other = current[::-1] if reverse else current
        initial = (floors[0] - floors[1]) if reverse else (floors[1] - floors[0])
        # A large difference must predate this utterance, remain stable and
        # explain the level gap. A quiet or gated input cannot vouch for it.
        if (initial < CROSS_DB or abs(other - own - initial) > DUAL_PARTNER_DB
                or min(mine - own, peer - other) < AUX_SPEECH_DB
                or abs((peer - other) - (mine - own)) >= min(CROSS_DB, DUAL_PARTNER_DB)):
            return False
        sims = self.last_sims or {}
        if (sims.get("client", 0.) >= SPEAKER_THR
                or (sess.voice["staff"]["emb"] is not None
                    and sims.get("staff", 0.) < SPEAKER_THR)
                or not _staff_source_ok(self.live_text or self.rec_text, self.rec_lang)):
            return False
        return (ac.sync_reliable(self.turn_cap, self._tref)
                and self._witness()[0] != "client" and self._pair_role() != "client"
                and not self._pair_diffuse())

    def _xside_leak(self, *, staff_text=False) -> bool:
        """Veto live shared-channel crosstalk on simultaneous input levels.

        Capture may run ahead of decoding. The two ring tails can then belong
        to different turns. Use capture time, never the time of this check.
        This is only a veto, not a vote for the other role or a voice sample.
        """
        if not self.shared:
            return False
        n = max(4, int(CROSS_WIN_S * SR // 512))
        end = getattr(self, "_tref", 0.) or 0.
        start = max(getattr(self, "turn_cap", 0.) or 0., end - CROSS_WIN_S)
        step = 512 / SR

        def window(ring):
            if not ring or len(ring) < n:
                return []
            out = []
            # Snapshot each deque once. _capture_time has already aligned the
            # hardware clocks. A gap clears the corresponding capture ring.
            for row in reversed(list(ring)):
                if not isinstance(row, (tuple, list)) or len(row) < 2:
                    continue
                try:
                    t, db = float(row[0]), float(row[1])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(t) or not math.isfinite(db):
                    continue
                if end and t > end:
                    continue
                if t < start:
                    break
                out.append((t, db))
                if len(out) == n:
                    break
            return out

        a = window(getattr(self, "_pq", None))
        b = window(getattr(self, "_aq", None))
        # A frame can contribute to one pair at most. Skip missing blocks,
        # not the peer's entire tail. Never compare two unrelated silences.
        i = j = count = 0
        my_db = side_db = 0.
        while i < len(a) and j < len(b):
            delta = a[i][0] - b[j][0]
            if delta > step / 2:
                i += 1
            elif delta < -step / 2:
                j += 1
            else:
                my_db += a[i][1]
                side_db += b[j][1]
                count += 1
                i += 1
                j += 1
        # A short turn need not fill the 1.5 s history. Require at least
        # 320 ms together and reject sparse comparisons after a dropout.
        if count < min(10, n) or count * 2 < max(len(a), len(b)):
            return False
        # During a transition _turn_src can already mean the next input.
        reverse = getattr(self, "_aux_owned", False) or getattr(self, "_turn_blk_src", None) == "b"
        if reverse:
            my_db, side_db = side_db, my_db
        my_db /= count
        side_db /= count
        gap = side_db - my_db

        if 0.0 < gap < CROSS_DB and os.environ.get("PDC_SRC_TRACE") == "1":
            dlg_log(f"xside gap on {self.utt_id}: чужая {side_db:.1f} дБ "
                    f"против своей {my_db:.1f} дБ (маржа {CROSS_DB:.1f})")
        if gap < CROSS_DB:
            return False
        if staff_text and self._staff_gain_match(my_db, side_db, reverse):
            return False
        dlg_log(f"crosstalk gate on {self.utt_id}: чужая сторона громче на "
                f"{gap:.1f} дБ ({side_db:.1f} против {my_db:.1f})")
        return True

    def _gate_v2(self, lang=None, prob=0.0):
        ""
        voiced = self.voiced_n * 512 / SR
        sc, sims, ch, conf, darg = self._router_eval(lang, prob)
        self.last_sc = (sc["staff"], sc["client"])

        if (getattr(self, "vis_e_n", -1) >= 0 and voiced >= VIS_EMB_MIN
                and getattr(self, "vis_emb", None) is not None):
            hit = self._ban_hit(self.vis_emb, self._ban_role())
            if hit is not None:
                self._early_reject(hit[0], "отторгнутый голос", hit[1])
                return False

        self.last_sims = sims
        self.diar_ch = ch

        if sess.dialog_state == "wait_client":
            if (voiced >= MIN_FIRST_S and lang and prob >= 0.55
                    and lang != sess.staff_lang
                    and not (confused(lang, sess.staff_lang)
                             and prob < LANG_GATE)
                    and sims.get("staff", 0.0) < SPEAKER_THR):
                if not self._settle("client"):
                    return False
                self.resolved = "client"
                return True
            return False

        if sims and len(sims) == 2:
            bs = max(sims.values())
            if bs < SPEAKER_THR - VIS_REJECT_MARGIN:
                third = bool(lang and prob >= LANG_GATE
                             and lang not in (sess.staff_lang,
                                              sess.cust_lang)
                             and not confused(lang, sess.staff_lang))

                judge_at = (VIS_REJECT_S if not getattr(self, "shared", False)
                            else max(VIS_REJECT_S, VOICE_JUDGE_S))
                if third or voiced >= VIS_REJECT_S:
                    if voiced >= judge_at and not self._rising(judge_at):
                        if self._witness()[0] is not None:

                            if not self.wit_saved:
                                self.wit_saved = True
                                dlg_log(f"early reject skipped: second mic "
                                        f"witnesses this speech "
                                        f"(sim={bs:.2f}, profile close)")
                        else:
                            self._early_reject("unknown", "voice", round(bs, 2))
                            return False

        pick = self._letters_pick_column(getattr(self, "rec_text", "")
                                         or getattr(self, "live_text", "")
                                         or "")
        letters_fast = (ROUTER_LETTERS_FAST and pick == "client"
                        and bool(sess.cust_lang)
                        and not confused(sess.cust_lang, sess.staff_lang)
                        and sims.get("staff", 0.0) < SPEAKER_THR)
        role = v2core.decide(sc, prob if lang else 0.8,
                             margin=ROUTER_MARGIN, minimum=ROUTER_MIN)

        if (role == "client" and lang == sess.staff_lang
                and prob >= LANG_GATE and lang != sess.cust_lang
                and not confused(lang, sess.cust_lang)
                and sims.get("client", 0.0) < SPEAKER_THR):
            role = "staff"
            if ch is not None and self.bus.bind.get(ch) == "client":
                self.bus.bind.pop(ch)
                dlg_log(f"diar ch{ch} released from client: staff language "
                        f"{lang}/{prob:.2f}")
            dlg_log(f"lang veto: {self.utt_id} client -> staff "
                    f"({lang}/{prob:.2f}, "
                    + ",".join(f"{k}:{v:.2f}" for k, v in sorted(sims.items()))
                    + ")")

        if role == "client" and sess.voice["staff"]["emb"] is None:
            staff_lang_hit = (self.shared
                              and lang == sess.staff_lang
                              and prob >= LANG_GATE
                              and lang != sess.cust_lang)
            not_client_like = ("client" not in sims
                               or sims["client"] < SPEAKER_THR
                               - SPEAKER_NOT)
            no_client_lang = not (sess.cust_lang and lang
                                  and prob >= LANG_GATE
                                  and lang == sess.cust_lang)
            if staff_lang_hit or (not_client_like and no_client_lang):
                role = "staff"

        if role is None and not sims and not darg["staff"] and not darg["client"]:
            if lang and prob >= 0.6:
                cand = ("staff"
                        if staff_hint(lang, prob, sess.staff_lang)
                        else "client")
                if not self._settle(cand):
                    return False
                self.resolved = cand
                return True
            return False
        if role is None:

            if not ROUTER_LANG_FALLBACK:
                return False
            col = (self._col_of_lang(lang)
                   if lang is not None and prob >= LANG_GATE else None)
            if col is None and letters_fast:
                col = pick

            if col is None:
                return False
            other = "client" if col == "staff" else "staff"
            if sims.get(other, 0.0) >= SPEAKER_THR:
                return False
            gthr = voice_gate.threshold(col)
            if (gthr is not None and sess.voice[col]["emb"] is not None
                    and sims.get(col, 0.0) < gthr - self._gate_soften(col)
                    and not letters_fast):

                return False
            if not self._settle(col, 0.0 if letters_fast
                                else self._fast_hold(col, darg, sims,
                                                     lang, prob), False):
                return False
            if letters_fast and not getattr(self, "letters_fast_shown",
                                             False):
                self.letters_fast_shown = True
                dlg_log(f"letters fast lane ({self.utt_id}): роутер молчит, "
                        f"азбука фразы даёт {col} (детектор "
                        f"{lang}/{float(prob or 0.0):.2f} ниже планки)")
            was = self.resolved
            self.resolved = col
            if was is None:
                dlg_log(f"lang decides column ({self.utt_id}): роутер молчит, "
                        f"{lang}/{prob:.2f} даёт {col}"
                        + (", " + ",".join(f"{k}:{v:.2f}"
                                           for k, v in sorted(sims.items()))
                           if sims else ""))
            return True

        cand = role
        if sims:
            other = "client" if role == "staff" else "staff"

            if (sims.get(other, 0.0) >= SPEAKER_THR
                    and sims.get(role, 0.0) < SPEAKER_THR
                    and darg.get(role, 0.0) <= v2core.DIAR_STRONG * 0.5):
                dlg_log(f"router {role} overridden by locked voice -> {other}")
                cand = other

        auth = self._lang_authority(cand, lang, prob, sims)
        if (cand == "staff" and auth == "staff"
                and self._staff_answered_guest(lang, prob, sims)):

            return False
        if auth != cand:
            cand = auth
            if ch is not None and self.bus.bind.get(ch) == "staff":
                self.bus.bind.pop(ch)
                dlg_log(f"diar ch{ch} released from staff: client language "
                        f"{lang}/{prob:.2f}")
            if not getattr(self, "auth72_shown", False):
                self.auth72_shown = True
                dlg_log(f"lang veto: {self.utt_id} staff -> client "
                        f"({lang}/{prob:.2f}, "
                        + ",".join(f"{k}:{v:.2f}"
                                   for k, v in sorted(sims.items())) + ")")

        if pick is not None and pick != cand:
            cand = pick
        if cand == "staff" and self.shared and pick != "staff" \
                and self._partner_hears(PARTNER_LIVE_S):

            if not getattr(self, "partner_hold", False):
                self.partner_hold = True
                dlg_log(f"live bubble held for partner mic ({self.utt_id}): "
                        f"колонку стафа не зажигаем — второй микрофон "
                        f"слышит речь громче")
            return False
        if cand == "client" and self.shared and self.aux is not None \
                and pick != "client" \
                and not self._partner_hears(PARTNER_LIVE_S) \
                and self._main_wins(PARTNER_LIVE_S if self.live_text
                                    or getattr(self, "rec_text", "")
                                    else None):

            if not getattr(self, "main_hold", False):
                self.main_hold = True
                dlg_log(f"live bubble held for main mic ({self.utt_id}): "
                        f"колонку клиента не зажигаем — "
                        + ("основной микрофон слышит речь громче"
                           if self.live_text else
                           f"текста на экране ещё нет, а уровни "
                           f"микрофонов не различают говорящего "
                           f"[{self._say_window(PARTNER_LIVE_S)}]"))
            return False
        # destined for the strict gate — don't light up the bubble: from the
        # role's gate_free_bubbles-th bubble, voice is required, and if the
        # live snapshot doesn't reach the threshold, the final will silently
        # drop anyway
        gthr = voice_gate.threshold(cand)
        if (gthr is not None and sess.voice[cand]["emb"] is not None
                and sims.get(cand, 0.0) < gthr - self._gate_soften(cand)
                and not letters_fast):

            return False
        if self.shared and not letters_fast:
            staff_text = (cand == "staff" and (not lang or lang == sess.staff_lang)
                          and (pick == "staff" or (lang == sess.staff_lang and prob >= LANG_GATE)))
            if self._xside_leak(staff_text=staff_text):
                return False
        if not self.shared and cand != self.role:

            if self._peer_leads_other(cand):
                return False
            if voiced < CROSS_GRACE_S or self._peer_has_role(cand):
                return False

        if not self._settle(cand, 0.0 if letters_fast
                            else self._fast_hold(cand, darg, sims,
                                                 lang, prob),
                            sims.get(cand, 0.0) >= SPEAKER_THR):
            return False
        if letters_fast and not getattr(self, "letters_fast_shown", False):
            self.letters_fast_shown = True
            dlg_log(f"letters fast lane ({self.utt_id}): азбука фразы "
                    f"открывает колонку клиента сразу (детектор "
                    f"{lang}/{float(prob or 0.0):.2f} ниже планки)")
        self.resolved = cand
        return True

    def _diar_split_mark(self, now: float) -> None:
        ""
        if (self.diar is None or self.brk_i is not None or not DIAR_SPLIT
                or not self.vis or self.vis_dead or self.hidden
                or self.resolved is None or not self.drows
                or now - self.dsp_t < 0.15
                or now - self.dsp_cool_t < DIAR_SPLIT_COOL_S):
            return
        self.dsp_t = now
        before = int(DIAR_SPLIT_BEFORE_S * 100)
        hold = int(DIAR_SPLIT_HOLD_S * 100)
        rows = Channel._current_diar(self, 1200, head=True)
        if rows is None or len(rows) < before + hold + 10:
            return
        lab = rows.argmax(axis=1)
        runs = []
        cur = None
        start = cnt = 0
        for i, (l, m) in enumerate(zip(lab, rows.max(axis=1))):
            if m < DIAR_SPLIT_CONF:
                continue
            k = int(l)

            if DIAR_SPLIT_OVER and cur is not None:
                j = v2core.joined_channel(rows[i], cur, thr=DIAR_SPLIT_CONF)
                if j is not None:
                    k = j
            if cur is not None and k == cur:
                cnt += 1
            else:
                if cur is not None:
                    runs.append((cur, cnt, start))
                cur, start, cnt = k, i, 1
        if cur is not None:
            runs.append((cur, cnt, start))
        if len(runs) < 2:
            return
        (a_ch, a_n, _a0), (b_ch, b_n, b0) = runs[-2], runs[-1]
        if a_ch == b_ch or a_n < before or b_n < hold:
            return

        if b0 == self.dsp_rej and now - self.dsp_rej_t < DSP_REJ_TTL_S:
            return

        bi = int(getattr(self, "buf_pre", 0)) + (b0 * 160) // 512

        bi = self._cut_pause(bi)
        if bi < SR // 2 // 512 or bi > len(self.buf) - 2:
            return
        self.brk_i = bi
        self.brk_v = self.voiced_n
        self.brk_src = "diar"
        self.brk_b0 = b0
        self.dsp_cool_t = now
        dlg_log(f"diar split candidate on {self.utt_id}: ch{a_ch}->{b_ch} "
                f"at {b0 * 0.01:.1f}s of turn (voice veto pending)")

    def _cut_quiet(self, bi: int) -> int:
        ""
        n = len(self.buf)
        if n < 3 or bi <= 0 or bi >= n:
            return bi
        if hasattr(self.buf, "cut"):
            cut = self.buf.cut(bi, 6, 0.6, False)
            if cut is not None:
                return cut
        lo, hi = max(1, bi - 6), min(n - 1, bi + 6)
        best, best_r = bi, None
        for i in range(lo, hi):
            b = self.buf[i]
            if len(b) == 0:
                continue
            r = float(np.sqrt(np.mean(np.asarray(b, dtype=np.float32) ** 2)))
            if best_r is None or r < best_r:
                best_r, best = r, i
            if best_r is not None and r >= best_r:
                continue
        cur = self.buf[bi]
        if len(cur) == 0 or best_r is None:
            return bi
        base = float(np.sqrt(np.mean(np.asarray(cur, dtype=np.float32) ** 2)))
        return best if best_r < base * 0.6 else bi

    def _cut_pause(self, bi: int, span_s: float = 0.6,
                   factor: float = 0.3) -> int:
        ""
        n = len(self.buf)
        if n < 3 or bi <= 0 or bi >= n:
            return bi
        span = max(2, int(span_s * SR / 512))
        if hasattr(self.buf, "cut"):
            cut = self.buf.cut(bi, span, factor, True)
            if cut is not None:
                return cut
        lo, hi = max(1, bi - span), min(n - 1, bi + span)
        rows = []
        for i in range(lo, hi):
            b = self.buf[i]
            if len(b):
                rows.append((float(np.sqrt(
                    np.mean(np.asarray(b, dtype=np.float32) ** 2))), i))
        if len(rows) < 3:
            return bi
        med = float(np.median([r[0] for r in rows]))
        best_r, best = min(rows)
        return best if med > 0 and best_r < med * factor else bi

    def _srcwin_trace(self, msg):
        ""
        if not SRC_TRACE:
            return
        n = getattr(self, "_src_tr", 0)
        if n >= 600:
            return
        self._src_tr = n + 1
        dlg_log("src trace " + str(msg))

    def _src_side(self, iso):
        ""
        if not isinstance(iso, dict):
            return None

        code = str(iso.get("code") or "")
        if code.split(":")[0] in ("no-data", "gap", "clipped",
                                  "not-measured"):
            return None
        snr = iso.get("level_over_noise") or {}
        sa = snr.get("a")
        sb = snr.get("b")
        if sa is None or sb is None:
            return None
        try:
            voice_db = float(getattr(self.ac, "iso_voice_db", 0.0))
        except (TypeError, ValueError):
            voice_db = 0.0
        d = float(sa) - float(sb)
        if abs(d) < SRC_SPLIT_DOM_DB:
            return None
        dom = "a" if d > 0 else "b"
        if float(snr.get(dom) or 0.0) < voice_db:
            return None
        return "staff" if dom == "a" else "client"

    def _src_block_index(self, bt, t):
        ""
        first = None
        for i, ts in enumerate(bt):
            if ts is None:
                continue
            if first is None:
                first = i
            if float(ts) >= t:
                return i
        return None

    def _src_split_mark(self, now: float) -> None:
        ""
        if (self.brk_i is not None or not SRC_SPLIT or not self.shared
                or not self.speaking or self.resolved is None
                or getattr(self, "ac", None) is None
                or self.hidden or self.vis_dead
                or now - getattr(self, "ssp_cool_t", 0.0) < SRC_SPLIT_COOL_S):
            if SRC_TRACE and not getattr(self, "_src_g1", False):
                self._src_g1 = True
                self._srcwin_trace(
                    f"gate: brk={self.brk_i} split={SRC_SPLIT} "
                    f"shared={self.shared} spk={self.speaking} "
                    f"res={self.resolved} "
                    f"ac={getattr(self, 'ac', None) is not None} "
                    f"hid={self.hidden} vis={self.vis_dead} "
                    f"cool={round(now - getattr(self, 'ssp_cool_t', 0.0), 2)}")
            return
        bt = getattr(self, "_buf_t", None)
        if not bt:
            return
        rows = getattr(self, "_src_rows", None)
        if rows is None:
            rows = self._src_rows = []
        ac = self.ac
        w = SRC_SPLIT_WIN_S
        t0 = next((float(ts) for ts in bt if ts is not None), None)
        tlast = next((float(ts) for ts in reversed(bt) if ts is not None),
                     None)
        if t0 is None or tlast is None:
            return
        q = max(t0 + 0.2, rows[-1][1] if rows else t0 + 0.2)
        limit = tlast - SRC_SPLIT_LAG_S
        while q + w <= limit:
            try:
                iso = ac.isolation(q, q + w) \
                    if ac.sync_reliable(q, q + w) else None
            except Exception:                       # noqa: BLE001
                iso = None
            code = str((iso or {}).get("code") or "").split(":")[0]
            if iso is None or code in ("no-data", "not-measured", "gap"):

                if abs(q - getattr(self, "_src_wait_q", -1.0)) >= 1e-6:
                    self._src_wait_q = q
                    self._src_wait_t = now
                    break
                if now - float(getattr(self, "_src_wait_t", 0.0)) \
                        < SRC_SPLIT_WAIT_S:
                    break
                self._srcwin_trace(f"окно {q:.1f} без данных {round(now - float(getattr(self, '_src_wait_t', 0.0)), 1)} с — нейтрально")
                rows.append((q + w / 2.0, q + w / 2.0, None))
                q += SRC_SPLIT_STRIDE_S
                continue
            self._src_wait_q = -1.0
            side = self._src_side(iso)
            if SRC_TRACE:
                sn = (iso or {}).get("level_over_noise") or {}
                self._srcwin_trace(
                    f"win {q:.1f}-{q + w:.1f} iso="
                    f"{None if iso is None else iso.get('code')} "
                    f"snr={sn.get('a')}/{sn.get('b')} "
                    f"best={(iso or {}).get('best')} two="
                    f"{(iso or {}).get('two_voices')} -> {side}")

            rows.append((q + w / 2.0, q + w / 2.0, side))
            q += SRC_SPLIT_STRIDE_S
        if len(rows) < 3:
            return
        runs = []
        cur = None
        for (a, b, side) in rows:
            if side is None:
                continue
            if cur is not None and cur[0] == side:
                cur = (side, cur[1], b)
            else:
                if cur is not None:
                    runs.append(cur)
                cur = (side, a, b)
        if cur is not None:
            runs.append(cur)
        if len(runs) < 2:
            if SRC_TRACE and getattr(self, "_src_tr", 0) % 12 == 0:
                self._srcwin_trace(f"rows={len(rows)} runs="
                                   f"{[(r[0], round(r[2] - r[1], 1)) for r in runs]}")
            return
        (a_s, a0, a1), (b_s, b0, b1) = runs[-2], runs[-1]
        if a_s == b_s or (a1 - a0) < SRC_SPLIT_BEFORE_S \
                or (b1 - b0) < SRC_SPLIT_HOLD_S:
            self._srcwin_trace(f"переход не годится: {a_s}->{b_s} "
                            f"{round(a1 - a0, 1)}/{round(b1 - b0, 1)} с")
            return
        b0i = int(b0 * 100)
        if b0i == getattr(self, "ssp_rej", None) \
                and now - getattr(self, "ssp_rej_t", 0.0) < DSP_REJ_TTL_S:
            return
        bi = self._src_block_index(bt, b0)
        if bi is None:
            return

        bi = self._cut_pause(bi)
        if bi < SR // 2 // 512 or bi > len(self.buf) - 2:
            return
        self.brk_i = bi
        self.brk_v = self.voiced_n
        self.brk_src = "src"
        self.brk_b0 = b0i
        self.ssp_cool_t = now
        dlg_log(f"src split candidate on {self.utt_id}: речь {a_s}->{b_s} "
                f"at +{b0 - t0:.1f}s хода (серии {a1 - a0:.1f}/"
                f"{b1 - b0:.1f} с меры пары; voice veto pending)")

    def _pair_diar_change(self, i, owner, other):
        """A diarization channel change alone does not identify a new talker."""
        start = max(int(getattr(self, "buf_pre", 0)), i - int(2 * SR / 512))
        n = int(2 * SR / 512)
        left, right = self.buf[start:i], self.buf[i:i+n]
        if min(len(left), len(right)) * 512 < .75 * SR:
            return False, False
        a, b = np.concatenate(left), np.concatenate(right)
        if speaker is not None:
            try:
                ea, eb = speaker.embed(a), speaker.embed(b)
                sim = float(ea @ eb)
                if _DBG:
                    dlg_log(f"diar adjacent ({self.utt_id}): sim={sim:.2f}")
                if sim >= SPEAKER_THR:
                    return False, True
                ref = sess.voice[other]["emb"] if owner in sess.voice else None
                if (ref is not None and float(ref @ eb) >= SPEAKER_THR
                        and float(ref @ ea) < SPEAKER_THR):
                    return True, False
            except Exception as exc:
                dlg_log(f"diar adjacent unavailable: {type(exc).__name__}")
        langs = [sess.staff_lang, sess.cust_lang]
        if all(langs) and langs[0] != langs[1]:
            la = self._det_lang(a, langs)
            lb = self._det_lang(b, langs)
            if la in langs and lb in langs and la != lb:
                return True, False
        return False, False

    def _split_judge(self):
        ""
        i = self.brk_i
        now = time.monotonic()
        hold = getattr(self, "_split_hold", None)
        if hold is not None and hold[0] == i and now < hold[1]:
            return
        if i is None:
            return
        owner = self.resolved or self.role
        other = "client" if owner == "staff" else "staff"

        spatial = self.brk_src in ("src", "diar")
        if (len(self.buf[i:]) < 8
                or (not spatial
                    and (speaker is None
                         or sess.voice[other]["emb"] is None))):
            self._split_hold = (i, now + SPLIT_HOLD_S)
            return
        self.brk_i = None
        tail = self.buf[i:]
        sims = {}

        same_adjacent = False
        if (self.brk_src == "diar" and getattr(self, "shared", False)
                and getattr(self, "aux", None) is not None
                and getattr(sess, "mic_profile", None) in ("dual_omni", "dual_cardioid")
                and (speaker is None or owner not in sess.voice or sess.voice[owner]["emb"] is None
                     or sess.voice[other]["emb"] is None)):
            ok, same_adjacent = Channel._pair_diar_change(self, i, owner, other)
            if not ok:
                # A diar channel can change mid-sentence. Inconclusive
                # evidence permits continuous ASR, never a voice lesson
                # across the disputed boundary.
                if not same_adjacent:
                    previous = getattr(self, "_diar_ambiguous_at", None)
                    self._diar_ambiguous_at = i if previous is None else min(i, previous)
                dlg_log(f"diar split held ({self.utt_id}): same={same_adjacent}")
        elif (spatial
                and (speaker is None
                     or sess.voice[owner]["emb"] is None
                     or (self.brk_src == "diar"
                         and sess.voice[other]["emb"] is None))):

            ok = True
        else:
            try:
                e = self._vc_embed(np.concatenate(tail), True)
            except Exception:
                self._split_hold = (i, now + SPLIT_HOLD_S)
                return
            sims = {r: float(v["emb"] @ e) for r, v in sess.voice.items()
                    if v["emb"] is not None}
            mx = self._vc_max()
            drop = float(mx.get(owner, 1.0)) - sims.get(owner, 0.0)
            if self.brk_src == "src":

                ok = not (sims.get(owner, 0.0) >= SPEAKER_THR
                          and drop < 0.12)
            elif self.brk_src == "diar":

                ok = (sims.get(other, 0.0) >= SPEAKER_THR
                      and (sims.get(owner, 0.0) < SPEAKER_THR
                           or drop >= 0.12))
            else:
                ok = (sims.get(other, 0.0) >= SPEAKER_THR
                      and sims.get(owner, 0.0) < SPEAKER_THR)
        if not ok:

            if sims.get(owner, 0.0) >= SPEAKER_THR:
                self._sp_reattr(i, "self")
                turn = getattr(self, "_hybrid", None)
                if (self.brk_src == "pause" and turn is not None
                        and getattr(turn, "pause", None) == (i, owner)
                        and sims.get(other, 0.0) < SPEAKER_THR
                        and getattr(self, "diar_ov", 0.) < DIAR_OVER_SHARE):
                    turn.pause = None
            if self.brk_src == "diar":
                self.dsp_rej = self.brk_b0
                self.dsp_rej_t = time.monotonic()
                self.dsp_cool_t = time.monotonic()
            elif self.brk_src == "src":

                self.ssp_rej = self.brk_b0
                self.ssp_rej_t = time.monotonic()
                self.ssp_cool_t = time.monotonic()
            else:

                self._split_hold = (i, now + SPLIT_HOLD_S)
            return
        self._split_hold = None
        if self.brk_src == "src":

            self._pend_voice = None
            self._bind_cand = None
        dlg_log(f"voice split on {owner}-mic ({self.utt_id}): "
                f"{self.brk_src} -> "
                f"voice flipped {owner} -> {other} "
                f"(sim {sims.get(owner, 0.0):.2f}->"
                f"{sims.get(other, 0.0):.2f})")
        Channel._split_voice_buffer(self, i)

    def _split_voice_buffer(self, i, *, first=None):
        """Close the first speaker and retain the second speaker's audio exactly once."""
        keep = list(self.buf[i:])
        _head, _tail_sp = self._sp_split(i)
        clocks = Channel._split_clocks(self, i)
        del self.buf[i:]
        self.buf_n = sum(len(b) for b in self.buf)
        Channel._invalidate_crossing_read(self, i)
        if first is None:
            self.do_final()
        else:
            text, self.last_lang, self.last_prob, end = first
            self._tiny_assisted = True
            current = self._tref
            try:
                self._tref = end
                self.do_final(text=text, lang=self.last_lang)
            finally:
                self._tref = current
        # Stop can complete while the head is being recognized. A new turn
        # must never inherit the retained tail under the next session's epoch.
        if (getattr(self, "_sess_epoch", sess.epoch) != sess.epoch
                or (getattr(self, "stop_evt", None) is not None and self.stop_evt.is_set())):
            self._clear_turn_audio()
            return
        self._begin_turn(time.monotonic(), tref=clocks[2],
                         blk=getattr(self, "_turn_blk_src", None))
        Channel._restore_split(self, keep, clocks)

        self._sp_install(_tail_sp, attr="self")

    def _sentence_break(self, cut_blocks: int, text=None, tail: str = "",
                        hard: bool = False) -> bool:
        ""
        now = time.monotonic()
        wait = self._sentence_wait()
        cut = min(int(cut_blocks), len(self.buf))
        head_s = cut * 512 / SR

        # A confirmed bilingual handoff can arrive before a usable partial.
        # Let do_final decode the head instead of waiting on the mixed window.
        done = bool(text or hard) and head_s >= VIS_EMB_MIN + 0.5
        marks = _sentence_ends(text, SENT_PUNCT) if text else 0

        if not hard and done and BUBBLE_MIN_SENTS > 1 \
                and head_s < BUBBLE_LONG_S and marks < BUBBLE_MIN_SENTS:
            return False
        if not done and self.buf_n / SR < wait:
            return False
        if now - getattr(self, "last_split", 0.0) < self._sentence_cool():
            return False

        floor = VIS_EMB_MIN + 0.5 if done else max(wait, VIS_EMB_MIN + 0.5)
        if cut < 8 or head_s < floor:
            return False
        keep = list(self.buf[cut:])
        rec_keep = max(0, int(getattr(self, "_aud_blocks", cut)) - cut)
        _head, _tail_sp = self._sp_split(cut)
        clocks = Channel._split_clocks(self, cut)
        del self.buf[cut:]
        self.buf_n = sum(len(b) for b in self.buf)
        if text is None:
            Channel._invalidate_crossing_read(self, cut)
        self.last_split = now
        why = (f"смена говорящего, знаков {marks}" if hard
               else f"договорил по паузе, знаков {marks}" if done
               else f"ждём {wait:.1f}s")
        dlg_log(f"sentence split on {self.role}-mic ({self.utt_id}): "
                f"{head_s:.1f}s closed (предложение {self.sent_chain + 1}, "
                f"{why}), "
                f"{len(keep) * 512 / SR:.1f}s continues as a new bubble")
        self.do_final(text=text)

        cut_entry = getattr(self, "_last_entry", None)

        was_hidden = bool(getattr(self, "hidden", False))
        self._begin_turn(now, chain=self.sent_chain + 1, tref=clocks[2],
                         blk=getattr(self, "_turn_blk_src", None))

        if cut_entry is not None:
            self.split_prev = (cut_entry.get("id"), cut_entry.get("role"), now)
        if was_hidden:
            self.hidden = True
            self.hidden_t = now
        Channel._restore_split(self, keep, clocks)

        self._sp_install(_tail_sp)
        if tail.strip():

            self.rec_text = tail.strip()
            self.live_text = self.rec_text
            self.rec_lang = getattr(self, "rec_lang", None) or self.last_lang
            self.rec_blocks = min(rec_keep, len(keep))
        return True

    def _pair_pause(self, tref):
        """Confirm a gap before room speech can extend an established long turn.

        A lagging decoder may still be reading the middle of the sentence. Use
        capture time on both inputs and drain *all* PCM in the normal final.
        Levels are relative to each mic's own recent speech, never to its peer.
        """
        if (getattr(self, "aux", None) is None or sess.mic_profile != "dual_omni"
                or not self.shared or not self._own or getattr(self, "_aux_owned", False)):
            return False
        # CPU may not have reached its first decode window. Let the usual
        # final read that window once rather than waiting for another speaker.
        unread = (cpu_product_mode() and not self.rec_blocks and not self.rec_text
                  and not self.rec_lang and not self.resolved and not self.vis
                  and sess.cust_lang and sess.staff_lang and sess.cust_lang != sess.staff_lang
                  and self.voiced_n * 512 >= 3 * SR)
        if not unread and (not self.vis or self.resolved not in ("client", "staff")
                           or not self.rec_text or not self.rec_lang
                           or self._col_of_lang(self.rec_lang) != self.resolved):
            return False
        return Channel._pair_level_drop(self, tref)

    def _pair_level_drop(self, tref):
        # The VAD has its own trailing hangover. Require a half-second drop
        # on both inputs, including at least 12 consecutive non-speech blocks.
        if len(self._buf_v) < 12 or any(self._buf_v[-12:]):
            return False
        # No spatial inference. USB phase alignment is irrelevant to a sustained
        # drop, but a gap, stale peer or missing history invalidates the test.
        for ring in (self._pq, self._aq):
            samples = [(t, db) for t, db in list(ring) if tref - 3. < t <= tref]
            if (len(samples) < 88 or tref - samples[-1][0] > .07
                    or any(not 0 < b[0]-a[0] < .065 for a,b in zip(samples, samples[1:]))):
                return False
            before = sorted(db for t, db in samples if t <= tref - .48)
            quiet = [db for t, db in samples if t > tref - .48]
            if len(before) < 65 or len(quiet) < 13:
                return False
            level = before[3*len(before)//4]
            if not (sorted(quiet)[4*len(quiet)//5] <= level - 12.
                    and max(quiet[-6:]) <= level - 6.):
                return False
        return True

    def _background_pause(self):
        """End a suspect staff preamble at a real gap, without deciding its role."""
        if (getattr(self, "aux", None) is None or sess.mic_profile != "dual_omni"
                or not self.shared or getattr(self, "_aux_owned", False)
                or self.resolved == "client" or not self.rec_lang
                or self._col_of_lang(self.rec_lang) != "staff"):
            return False
        if cpu_product_mode():
            # No voice model here. A distant start relative to *both* learned
            # positions can bring forward a normal final, never delete speech.
            ac = getattr(self, "ac", None)
            return (isinstance(ac, PairEngine) and self.last_voice - self.turn_cap >= 5.
                    and ac.distant_from_staff(self.turn_cap, self.turn_cap + 5., sustained=True))
        # A subsequent genuine answer must not validate an entire unshown
        # background turn. Use the current voice generation, never another call.
        return (not self.vis and not self.resolved and sess.staff_confirmed
                and speaker is not None and self.vis_e_n*512 >= VOICE_JUDGE_S*SR
                and 0 <= self.voiced_n - self.vis_e_n <= SR//512
                and "staff" in self._vc_max() and self.vis_best is not None
                and self.vis_best < SPEAKER_THR - VIS_REJECT_MARGIN)

    def _held_voice_pause(self):
        """A pause held for a missing voice is not a spatial change.
        Allow a later acoustic end after the decoder passed the mark, but
        keep the original fence for enrollment and speaker attribution.
        """
        i = getattr(self, "brk_i", None)
        hold = getattr(self, "_split_hold", None)
        if (i is None or not hold or hold[0] != i or self.brk_src != "pause"
                or sess.mic_profile != "dual_cardioid" or not self.shared or self.aux is None
                or not self._own or self._aux_owned or not self.vis or not self.rec_text
                or self.rec_blocks <= i or self.brk_v is None
                or (self.voiced_n - self.brk_v) * 512 < SPLIT_JUDGE_S * SR
                or self.resolved not in ("staff","client") or not asr_on_card()
                or not Channel._turn_language_matches(self, self.rec_lang)):
            return False
        other = "staff" if self.resolved == "client" else "client"
        return speaker is None or sess.voice[other]["emb"] is None

    def _long_pause_due(self, tref):
        """Prefer complete sentences. Never guess text offsets from audio duration."""
        start = getattr(self, "turn_cap", 0.)
        if not start:
            return False
        age, quiet = tref - start, tref - self.last_voice
        if age < min(5., LONG_SEARCH) or quiet < .32:
            return False
        if (self.hidden or self.vis_dead
                or not self._pre_pause_done()
                or tref - getattr(self, "last_own", self.last_voice) < .32):
            return False
        if self.brk_i is not None:
            if (age >= LONG_SEARCH and .48 <= quiet < SILENCE_END
                    and Channel._held_voice_pause(self)
                    and isinstance(getattr(self, "ac", None), PairEngine)
                    and self.ac.sync_reliable(tref - 3., tref)
                    and Channel._pair_level_drop(self, tref)):
                return True
            # A pause marker can wait indefinitely for the *other* voice
            # signature, which is optional. Keep the marker for attribution,
            # but don't let it disable every subsequent well-supported end.
            if (getattr(self, "aux", None) is None or sess.mic_profile != "dual_omni"
                    or self.brk_src != "pause" or getattr(self, "brk_v", None) is None
                    or (self.voiced_n - self.brk_v)*512 < SPLIT_JUDGE_S*SR):
                return False
        elif age >= LONG_PAUSE:
            return True
        # The CPU can already have the rest of a breath in the capture queue.
        # Don't take the short-cut on a stale draft; keep the normal silence
        # threshold and both hard limits.
        if (age >= LONG_SEARCH and quiet < SILENCE_END and cpu_product_mode()
                and sess.mic_profile == "dual_omni" and getattr(self, "_own", False)
                and getattr(self, "rec_blocks", 0) and len(self.buf)-self.rec_blocks >= SR//512
                and getattr(self, "q", None) is not None and self.q.qsize()*512 >= SILENCE_END*SR):
            return False
        if quiet < SILENCE_END and Channel._background_pause(self):
            return True
        text = (self.live_text or "").rstrip()
        fresh = len(self.buf) - self.rec_blocks <= 4 + round(quiet*SR/512)
        # Give ordinary phrases more time than long ones. A fresh dangling
        # ending keeps the normal hesitation budget. An old draft does not.
        if ((.38 if age >= LONG_SEARCH else .48) <= quiet < SILENCE_END
                and not (fresh and self._dangling_end(text))
                and Channel._pair_pause(self, tref)):
            return True
        return (self.brk_i is None and age >= LONG_SEARCH and fresh
                and bool(text) and text[-1] in SENT_PUNCT
                and not self._dangling_end(text))

    def _cap_valve(self, now: float):
        """Drain the prefix and unread tail. Carry pre-roll only into contiguous speech."""
        end = getattr(self, "_tref", 0.)
        if (LEADIN_BLOCKS and end and end - self.last_voice < .08
                and self.brk_i is None and not self.hidden and not self.vis_dead):
            n = min(LEADIN_BLOCKS, max(1, round(.28 * SR / 512)))
            self._cap_overlap = (end, self._turn_blk_src, self._turn_gen,
                                 tuple(self.buf[-n:]))
        dlg_log(f"bubble cap ({self.utt_id}): {len(self.buf)*512/SR:.2f}s, drain tail")
        self.do_final()

    def _peer_has_role(self, role):
        ""
        now = time.monotonic()
        for ch in list(sess.channels.values()):
            if ch is self or ch.shared or ch.vis_dead:
                continue
            held = ch.resolved if ch.speaking \
                else getattr(ch, "turn_role", None)
            if held != role:
                continue
            if ch.speaking or now - getattr(ch, "turn_end", 0.0) < 1.5:
                return True
        return False

    def _peer_leads_other(self, cand):
        ""
        mine = _norm_cmp(getattr(self, "live_text", "") or "")
        if not mine:
            return False
        for ch in list(sess.channels.values()):
            if ch is self or ch.shared or ch.vis_dead or not ch.speaking:
                continue
            other = ch.resolved or getattr(ch, "turn_role", None)
            if not other or other == cand:
                continue
            if _text_sim(mine, _norm_cmp(getattr(ch, "live_text", "")
                                          or "")) >= 0.6:
                return True
        return False

    def _need_lang(self, now):
        ""
        if self.vis or self.vis_dead:
            return False
        if now - self.last_partial < VIS_CPU_LANG_S:
            return False
        if not self.shared and sess.dialog_state == "open":
            return False
        return True

    def _cpu_live(self) -> bool:
        ""
        if self.buf_n < CPU_FIRST_PARTIAL_S * SR:
            return False
        if mt is not None and getattr(mt, "state", "") == "ok" \
                and getattr(mt, "backend", "") == "cpu":
            if CM_ON and not CM_LIVE:

                if CM_PROBE and getattr(self, "live_probe", False):
                    return True
                return self.buf_n >= CM_CHUNK_S * SR and mtq.empty()
            if getattr(self, "live_probe", False):
                return True

            if self.buf_n >= LIVE_CHUNK_S * SR and mtq.empty():
                return True
            return False
        return True

    def _cadence(self) -> float:
        ""
        if asr is not None and asr.device not in ("cuda", "vulkan"):
            interval = getattr(self, "_part_itv", CPU_PART_BASE)
            # A verified interjection can already have a full return window
            # queued when the first split completes. Wait for the active
            # translation and normal split cooldown, not a second CPU tick.
            pending = getattr(self, "_cpu_return", None)
            if (pending and pending == (self.rec_blocks, (sess.staff_lang, sess.cust_lang))
                    and self.rec_lang == sess.staff_lang
                    and (len(self.buf)-self.rec_blocks)*512 >= ASR_CHUNK_S*SR
                    and not mt_busy.is_set() and mtq.empty()):
                return min(interval, self._sentence_cool())
            return interval
        return max(PARTIAL_EVERY, GPU_PARTIAL_EVERY,
                   getattr(self, "_part_itv", 0.0))

    def _pace(self, dur: float, gpu: bool = False):
        ""
        base = max(PARTIAL_EVERY, GPU_PARTIAL_EVERY) if gpu \
            else CPU_PART_BASE
        cap = max(base, GPU_PARTIAL_MAX if gpu else CPU_PARTIAL_MAX)
        itv = getattr(self, "_part_itv", base)
        if dur > itv:
            itv = min(max(itv, dur) * 1.6, cap)
        elif dur * 3 < itv:
            itv = max(base, itv * 0.8)
        self._part_itv = itv

    def _window(self) -> np.ndarray:

        return _turn_pcm(self.buf, -int(18 * SR / 512))

    def _final_windows(self, nb, cut):
        """Freeze the 18 s analysis window and the full unread tail before clear.

        Both consumers read detached PCM. An unread tail may start before the
        analysis window. Keeping only the last 18 s would lose unprocessed speech.
        """
        if hasattr(self.buf, "window"):
            win = max(0, nb - int(18 * SR / 512))
            start = min(win, cut)
            pcm = self.buf.window(start, nb)
            if pcm is not None:
                return pcm[(win-start)*512:], pcm[(cut-start)*512:]
        return self._window(), (_turn_pcm(self.buf, cut) if cut < nb
                                else np.empty(0, dtype=np.float32))

    def _chunk_bounds(self):
        ""
        n = len(self.buf)
        if n < 2:
            return None
        cursor = getattr(self, "rec_blocks", 0)
        lo = max(0, cursor - int(ASR_CHUNK_OVERLAP_S * SR / 512))
        # A pause ahead of the cursor still contains unheard audio before it.
        if lo > 0:
            lo = min(cursor, self._cut_pause(lo))
        hi = min(n, lo + int(ASR_CHUNK_S * SR / 512))
        if hi < n:
            hi = self._cut_pause(hi)
        return (lo, hi) if hi > lo else None

    def _chunk_stuck(self, lo: int, hi: int) -> None:
        ""
        if getattr(self, "_stuck_win", None) != (lo, hi):
            self._stuck_win = (lo, hi)
            self._stuck_hits = 1
            return
        self._stuck_hits = int(getattr(self, "_stuck_hits", 1)) + 1
        if self._stuck_hits < STUCK_ATTEMPTS:
            if _DBG:
                dlg_log(f"dbg chunk retry ({self.utt_id}): окно блоков {lo}-{hi} "
                        f"без текста {self._stuck_hits}-й раз — пробую ещё "
                        f"(потолок {STUCK_ATTEMPTS})")
            return

        owner = _cpu_probe_owner(self)
        probe = CpuProbeRead() if owner else None
        with probe.bind(record=True) if probe else nullcontext():
            alt = self._silent_probe(lo, hi)
        if (alt and probe and owner == _cpu_probe_owner(self)
                and Channel._cpu_cardioid_boundary(self, lo, hi, alt, probe)):
            return
        if (alt is not None and not (self.live_text or "")
                and not getattr(self, "_pin_fixed", False)
                and not self.vis_dead):

            self._pin_fixed = True
            self.rec_lang = alt[0]
            self._stuck_win = None
            self._stuck_hits = 0
            dlg_log(f"shared lang ({self.utt_id}): начало пузыря молчит "
                    f"{STUCK_ATTEMPTS} чтения подряд — окно блоков {lo}-{hi} "
                    f"прочитано в {alt[0]} ({len(alt[1])} знаков), пин пузыря "
                    f"исправлен на {alt[0]}, окно перечитается")
            handled = True
        else:
            handled = alt is not None and self._speaker_change(
                lo, alt[0],
                f"пин молчит {STUCK_ATTEMPTS} чтения подряд, окно блоков "
                f"{lo}-{hi} прочитано в {alt[0]} ({len(alt[1])} знаков)")
        # _speaker_change may have created a new turn. Bind only after the
        # cut, including the case where the final will revisit a skipped span.
        if alt and probe and probe.saved and owner == _cpu_probe_owner(self):
            self._cpu_probe = (owner, self.utt_id, alt[0], probe)
        if handled:
            return
        self.rec_blocks = max(int(getattr(self, "rec_blocks", 0)), hi)
        self._stuck_win = None
        self._stuck_hits = 0
        spans = getattr(self, "_skip_spans", None)
        if spans is not None and hi > lo:
            spans.append((lo, hi))
        if _DBG:
            dlg_log(f"dbg chunk skip ({self.utt_id}): окно блоков {lo}-{hi} "
                    f"{STUCK_ATTEMPTS} раз без текста — помечаю прочитанным, "
                    f"звук добьёт финал")

    def _cpu_cardioid_boundary(self, lo, hi, other=None, probe=None, *, onset=None):
        """Recheck a language change against the paired recording before splitting."""
        ac = getattr(self, "ac", None)
        cursor = self.rec_blocks
        owner = _cpu_probe_owner(self)
        next_lang = sess.cust_lang if self.rec_lang == sess.staff_lang else sess.staff_lang
        if (not owner or sess.mic_profile != "dual_cardioid" or not isinstance(ac, PairEngine)
                or not self.rec_text or not self.live_text or self._skip_spans
                or not self._turn_language_matches(self.rec_lang)
                or (other and other[0] != next_lang)
                or not text_lang_proof(self.rec_text, self.rec_lang)
                or text_lang_proof(self.rec_text, next_lang)
                or (other and text_lang_proof(other[1], self.rec_lang))
                or not 0 < lo <= cursor < hi <= len(self.buf)
                or getattr(self, "_cpu_restored", 0)):
            return False
        if onset is not None and (other is not None or probe is not None
                                  or (onset - cursor)*512 < 2*ac.win_s*SR):
            return False
        uid = self.utt_id
        trusted = bool(other and probe and probe.covers(next_lang, (hi-lo)*512, PIN_TEXT_TRUST))
        if not trusted and (hi != len(self.buf) or getattr(self, "_cpu_recovery_at", None) == cursor):
            return False
        # A relative change on both inputs determines the cut. The pin
        # needs independent language evidence, even for a calibrated pair.
        start = max(self.buf_pre, lo - round(3*SR/512))
        ts = self._buf_t
        if (len(ts) < hi or len(self._buf_v) < hi or start >= lo or any(t is None for t in ts[start:hi])
                or any(abs(b-a-512/SR) > .004 for a,b in zip(ts[start:hi-1], ts[start+1:hi]))):
            return False
        at = ac.cardioid_transition(ts[start], ts[hi-1])
        if at is None and trusted:
            # A short overlap may contaminate the initial pair of windows.
            # Use a longer prefix of this same turn, with identical clock,
            # ownership and transition requirements.
            earlier = max(self.buf_pre, lo - round(6*SR/512))
            if (earlier < start and all(t is not None for t in ts[earlier:start])
                    and all(abs(y-x-512/SR) <= .004 for x,y in zip(ts[earlier:start],ts[earlier+1:start+1]))):
                start = earlier
                at = ac.cardioid_transition(ts[start], ts[hi-1])
        if at is None:
            return False
        cut = min(range(start,hi), key=lambda k: abs(ts[k] - at)) + 1
        # The known head can end close to a read boundary. Check speech
        # immediately around the step, including the already confirmed head,
        # without moving any committed audio into the new turn.
        width = math.ceil(2 * ac.win_s * SR / 512)
        if (not cursor <= cut < hi or cut*512 < THIRD_TRUST_S*SR
                or (onset is not None and not cut + width <= onset < hi)
                or min(cut-start, hi-cut) < width
                or min(sum(self._buf_v[cut-width:cut]), sum(self._buf_v[cut:cut+width]))*512 < .65*SR
                or (self.brk_i is not None and
                    (getattr(self, "brk_src", None) != "pause" or abs(self.brk_i-cut)*512 > ac.win_s*SR))):
            return False
        if not trusted:
            # Do this before a blank on the old pin can close the whole
            # turn. Only a disjoint, independently verified reply counts.
            if not 2*SR <= (hi-cut)*512 <= ASR_CHUNK_S*SR:
                return False
            self._cpu_recovery_at = cursor
            try:
                raw = _turn_pcm(self.buf, cut, hi)
                if onset is not None:
                    # An accepted word on the old pin could be another
                    # conversation. Only the opposite, already identified
                    # position may supply an independent reply here.
                    side = getattr(self, "_turn_blk_src", None)
                    peer = "b" if side == "a" else "a"
                    role = "staff" if next_lang == sess.staff_lang else "client"
                    if (side not in ("a", "b") or ac.role_for_side(peer) != role
                            or not ac.sync_reliable(ts[start], ts[hi-1])):
                        return False
                    before = self._src_quality(ac, ts[start], ts[cut]-ac.win_s/2)
                    old, new = before.get(side), before.get(peer)
                    if (not old or not new or old[2] or new[2]
                            or min(old[1], new[1]) < AC_SRC_MIN_FR
                            or old[0] - new[0] < AC_SRC_GAIN_DB):
                        return False
                    pcm = Channel._asr_input(self, raw, hi, reply=True)
                    if pcm is raw:
                        return False
                else:
                    pcm = Channel._asr_input(self, raw, hi)
                text, lang, score = self._asr_pin(pcm, next_lang)
            except Exception as exc:
                dlg_log(f"cpu reply unavailable ({uid}): {type(exc).__name__}")
                return False
            if (lang != next_lang or not text or not PIN_TEXT_TRUST <= (score or 0.) <= 1.
                    or text_garbage(text) or not text_lang_proof(text, lang)
                    or text_lang_proof(text, self.rec_lang)):
                return False
        if (self.utt_id != uid or self.rec_blocks != cursor or not self._owner_live()
                or owner != _cpu_probe_owner(self) or not self._sentence_break(cut, hard=True)):
            return False
        # Never use the mixed reading. A separate verified reply covers
        # exactly the first blocks of the new turn, just like a manual suffix.
        self.rec_lang, self._lang_hyp, self.split_prev = next_lang, False, None
        if onset is not None:
            self.rec_text, self.rec_blocks = text, hi-cut
            self.last_lang, self.last_prob = next_lang, score
        return True

    def _cardioid_prior(self, lo, hi, current, lead):
        """Confirm the last successful input with context, return just [lo, hi)."""
        if (lo <= 0 or getattr(self, "_cardioid_read", None) is None
                or not self._own or not asr_on_card() or overloaded()):
            return None
        rec = self.rec_blocks
        if (self._cardioid_read != (self._turn_blk_src, rec, current)
                or not lo <= rec < hi):
            return None
        start = max(getattr(self, "buf_pre", 0), lo - lead)
        if start >= lo:
            return None
        ts = self._buf_t[start:hi]
        if (len(ts) != hi-start or any(t is None for t in ts)
                or any(abs(y-x-512/SR) > .004 for x,y in zip(ts,ts[1:]))):
            return None
        capture = _turn_pcm(self.buf, start, hi)
        chosen = Channel._asr_input(self, capture, hi)
        if chosen is capture:
            return None
        return chosen[(lo-start)*512:], start

    def _cardioid_retry_head(self, lo, hi, current, detected, candidates, head):
        """After a blank the next short LID head and tail can share most of
        their samples. If the original speaker still occupies the same physical
        side, include a little of the preceding speech in the head check only.
        Never replay those samples into ASR, the bubble or the voice lock.
        """
        prev = getattr(self, "_stuck_win", None)
        if (not prev or prev[0] != lo or not lo < prev[1] < hi
                or getattr(self, "_stuck_hits", 0) != 1
                or not isinstance(getattr(self, "ac", None), PairEngine)
                or getattr(self, "_aux_owned", False) or not self._own
                or not candidates or current not in candidates or detected not in candidates
                or detected == current or not self.rec_text or not self.live_text
                or self.hidden or self.vis_dead or not lo <= self.rec_blocks < hi
                or not Channel._turn_language_matches(self, current)
                or (hi-lo)*512 >= 2*len(head) or not asr_on_card() or overloaded()):
            return head
        start = max(self.buf_pre, lo-len(head)//1024)
        ts = self._buf_t[start:hi]
        if (start >= lo or len(ts) != hi-start or any(t is None for t in ts)
                or any(abs(y-x-512/SR) > .004 for x,y in zip(ts,ts[1:]))
                or not self.ac.holds_cardioid_side(ts[lo-start], ts[-1],
                                                   self.resolved, self._turn_blk_src)):
            return head
        return np.concatenate((_turn_pcm(self.buf, start, lo), head))

    def _cardioid_head(self, lo, blocks, current, short):
        prior = Channel._cardioid_prior(self, lo, lo+blocks, current, blocks)
        if prior is None:
            return short, lo
        pcm, start = prior
        return pcm[:len(short)], start

    def _cardioid_continuation(self, lo, hi, current, candidates):
        """A nearby background voice can win a short window on the capture mic."""
        if (not getattr(self, "_cardioid_read", None) or not self.rec_text
                or not isinstance(getattr(self, "ac", None), PairEngine)
                or (hi-self.rec_blocks)*512 < DET_HEAD_S*SR):
            return None
        prior = Channel._cardioid_prior(self, lo, hi, current, int(ASR_CHUNK_S*SR/512))
        if prior is None:
            return None
        pcm, start = prior
        # A real change of sides must go through the normal handoff logic.
        if self.ac.cardioid_transition(self._buf_t[start], self._buf_t[hi-1]) is not None:
            return None
        # Never let the already decoded overlap vote for the old speaker.
        fresh = pcm[(self.rec_blocks-lo)*512:]
        if self._det_lang(fresh, candidates) == current:
            return pcm
        return None

    def _handoff_tail_matches(self, aud, width, current, detected, candidates):
        """A previous voice can dominate the opening of an interrupted reply."""
        prev = getattr(self, "split_prev", None)
        if (not prev or not candidates or current not in candidates or detected not in candidates
                or current == detected or width < 1 or aud.size < 2*width
                or sess.mic_profile != "dual_omni" or not asr_on_card() or overloaded()
                or not isinstance(getattr(self, "ac", None), PairEngine)
                or getattr(self, "aux", None) is None or getattr(self, "_aux_owned", False)
                or not self._own or self.hidden or self.resolved or self.vis_dead or self.live_text
                or self.rec_text or self.rec_blocks or self._lang_hyp or self.brk_i is not None
                or prev[0] in sess.dropped or prev[1] != self._col_of_lang(detected)):
            return False
        return self._det_lang(aud[-width:], candidates) == current

    def _hybrid_staff_read(self, turn, lo, hi, chosen, detected):
        """Keep one coherent peer recording on the first reply after a split."""
        if (getattr(sess, "mic_profile", None) != "dual_omni"
                or not getattr(turn, "background", False) or turn.lo or turn.pause is not None
                or not getattr(self, "sent_chain", 0) or getattr(self, "brk_i", None) is not None
                or detected != sess.staff_lang or turn.lang != detected or not turn.continuous(self)
                or not 0 < self.rec_blocks < hi - lo or hi != len(self.buf)
                or not 0 <= lo*512 <= min(.32, ASR_CHUNK_OVERLAP_S)*SR
                or chosen.size != (hi - lo)*512 or chosen.size > ASR_CHUNK_S*SR
                or getattr(self, "_extra_reads", 0) or overloaded()
                or getattr(self, "_cpu_restored", 0) or getattr(self, "_diar_gap", False)
                or getattr(self, "done_text", "") or getattr(self, "seg_items", None)
                or not Channel._opening_staff(self, detected, self.last_prob, self.rec_text)):
            return None
        # The rolling detector can have skipped a few leading frames. Require
        # the same synchronized alternative over the complete interval.
        original = _turn_pcm(self.buf, 0, hi)
        peer = Channel._asr_input(self, original, hi) if lo else chosen
        if (peer is original or peer.size != hi*512
                or not np.array_equal(peer[lo*512:], chosen)):
            return None
        # Use the normal chunk budget from the onset. Leave any excess
        # frames unread for the next language check and the next speaker.
        if lo:
            original, peer = original[:chosen.size], peer[:chosen.size]
        read = Channel._context_end(self, peer, self.rec_text, detected, self.last_prob,
                                    whole=True, rescue=False, paired_prefix=True)
        if (not read or read[1] != detected or not PIN_TEXT_TRUST <= read[2] <= 1.
                or not _staff_source_ok(read[0], read[1]) or not turn.continuous(self)
                or re.findall(r"\d+", self.rec_text) != re.findall(r"\d+", read[0])
                or _hybrid_negations(read[0]) != _hybrid_negations(self.rec_text)
                or not _hybrid_preserves(read[0], self.rec_text, prefix=True)):
            return None
        return original, peer, read

    def _hybrid_opening_break(self, turn, lo, hi):
        """The full rolling window can still vote for the first client during a handoff."""
        if (getattr(sess, "mic_profile", None) != "dual_omni" or sess.cust_lang
                or sess.lang_mode != "auto" or getattr(self, "resolved", None) != "client"
                or not getattr(turn, "background", False) or turn.lo or turn.pause is not None
                or getattr(self, "brk_i", None) is not None or not self.rec_text
                or turn.lang not in SUPPORTED or turn.lang == sess.staff_lang
                or not sess.staff_lang or not turn.continuous(self)):
            return False
        lo = max(lo, self.rec_blocks)
        if (hi-lo)*512 < (DET_HEAD_S+THIRD_TRUST_S)*SR:
            return False
        return Channel._pair_language_break(
            self, lo, hi, turn.lang, sess.staff_lang, None, opening=turn)

    def _hybrid_mark(self):
        """Identity of the last accepted window, without retaining its text."""
        return (self.utt_id, self.rec_blocks, self.rec_lang, getattr(self, "_turn_blk_src", None),
                sess.epoch, sess.lang_rev)

    def _hybrid_blank(self, lo, hi, reason):
        """One early LID opportunity after a mixed reading followed by a short RNNT blank."""
        mark = getattr(self, "_hybrid_mixed", None)
        if mark is None:
            return
        self._hybrid_mixed = None
        if (reason != "no_speech" or mark != Channel._hybrid_mark(self)
                or getattr(self, "_stuck_win", None) != (lo, hi)
                or getattr(self, "_preview_tried", None) != self.utt_id or getattr(self, "_hybrid", None)
                or not 0 <= lo <= self.rec_blocks < hi == len(self.buf)
                or not DET_HEAD_S*SR <= (hi-lo)*512 < THIRD_TRUST_S*SR
                or not self._own or self.stop_evt.is_set() or overloaded()
                or getattr(self, "_aux_owned", False) or getattr(self, "_diar_gap", False)
                or sess.mic_profile != "dual_omni" or not sess.cust_lang
                or not Channel._turn_language_matches(self, self.rec_lang)):
            return
        interval = self._cadence()
        if interval > max(PARTIAL_EVERY, GPU_PARTIAL_EVERY):
            return  # preserve adaptive backoff on slow hardware
        # Schedule from the actual frame deficit, with one block of margin.
        # The normal capture loop still checks voice, queue and audio length.
        left = math.ceil(THIRD_TRUST_S*SR/512) - (hi-lo)
        self.last_partial -= max(0., interval - (left+1)*512/SR)

    def _hybrid_pause_break(self, lo, hi, current, other):
        """A growing blank window must not pin a bilingual conversation to its first syllables."""
        saved = getattr(self, "_hybrid_silent_edge", None)
        if saved is None:
            return False
        key, prior_lo, cut = saved
        prev = getattr(self, "_stuck_win", None)
        if (hi-cut)*512 < THIRD_TRUST_S*SR or prev == (lo,cut):
            return False
        self._hybrid_silent_edge = None
        if (not prev or prev[0] != lo or prior_lo != lo or not cut < prev[1] < hi
                or key != Channel._hybrid_mark(self) or not self.rec_text or not self.rec_blocks
                or current != self.rec_lang or not current or not other or current == other
                or {current, other} != {sess.staff_lang, sess.cust_lang}
                or sess.mic_profile != "dual_omni" or not self.shared or self._aux_owned
                or (self.resolved is not None and not Channel._turn_language_matches(self, current))
                or not self._own or self.hidden or self.vis_dead or self.stop_evt.is_set() or overloaded()
                or getattr(self, "_diar_gap", False) or self._turn_gen != self._src_gen
                or (self.brk_i is not None and self.brk_src != "pause")
                or not getattr(asr, "hybrid_enabled", False) or not asr_on_card()):
            return False
        ts, flags = self._buf_t, self._buf_v
        pause = math.ceil(SENT_SPLIT_PAUSE_S*SR/512)
        if (not 0 <= lo <= self.rec_blocks < cut < hi <= min(len(ts),len(flags),len(self.buf))
                or not 0 < pause <= cut-lo or any(flags[cut-pause:cut])
                or (cut-lo)*512 < DET_HEAD_S*SR or not ts[lo]
                or any(t is None or not 0 < t-p < .07 for p,t in zip(ts[lo:hi-1],ts[lo+1:hi]))
                or any(b > cut for _,b in getattr(self, "_skip_spans", ()))):
            return False
        # A real pause gives a timestamp, not a speaker. The normal paired
        # handoff still has to prove a spatial change and both languages.
        width = int(3*SR/512)
        a, b = max(lo,cut-width), min(hi,cut+width)
        if min(sum(flags[a:cut]),sum(flags[cut:b]))*512 < .85*SR:
            return False
        return Channel._pair_language_break(self, a, b, current, other, None, stalled=(key,cut))

    def _hybrid_resume_check(self, turn):
        """Advance a cancelled preview's language check only for a short mixed head."""
        if (not getattr(turn, "background", False) or turn.lo or turn.pause is not None
                or getattr(self, "brk_src", None) != "pause" or self.resolved != "client"
                or sess.mic_profile != "dual_omni" or sess.cust_lang or sess.lang_mode != "auto"
                or not isinstance(getattr(self, "ac", None), PairEngine)
                or self.hidden or self._aux_owned or getattr(self, "_diar_gap", False)
                or getattr(self, "_cpu_restored", 0) or not asr_on_card() or overloaded()
                or not turn.continuous(self) or not Channel._turn_language_matches(self, turn.lang)
                or self._cadence() > max(PARTIAL_EVERY, GPU_PARTIAL_EVERY)):
            return False
        lo, hi, ts = self.rec_blocks, len(self.buf), self._buf_t
        if (self.brk_i != hi-1 or len(ts) != hi or not 0 < lo < hi-1
                or (hi-lo)*512 < (DET_HEAD_S+3)*SR or not ts[lo]
                or any(t is None or not 0 < t-p < .07 for p,t in zip(ts[lo:-1],ts[lo+1:]))):
            return False
        at = self.ac.level_transition(ts[lo], ts[-1])
        if at is None or not ts[lo] < at <= ts[-1]-3.:
            return False
        # Only the rollback path needs help. If the ordinary disjoint
        # probes fit, leave the incoming speaker's first window intact.
        cut = min(range(lo, hi), key=lambda i: abs(ts[i]-at)) + 1
        return (cut-lo)*512 < DET_HEAD_S*SR

    def _hybrid_recovery_head(self, lo, hi, capture, selected, current, other):
        """After a pause rollback, consume only the verified opening of a mixed window."""
        if (getattr(sess, "mic_profile", None) != "dual_omni" or sess.cust_lang
                or getattr(self, "_hybrid", None) or getattr(self, "_preview_tried", None) != self.utt_id
                or not (getattr(asr, "_preview_session", None) or getattr(asr, "preview_shared", False))
                or getattr(self, "brk_src", None) != "pause" or self.brk_i is None
                or getattr(self, "resolved", None) != "client" or not self._own
                or not self.rec_text or not Channel._turn_language_matches(self, current)
                or other != sess.staff_lang or current != self.rec_lang
                or getattr(self, "_aux_owned", False) or getattr(self, "_skip_spans", None)
                or getattr(self, "_diar_gap", False) or not asr_on_card() or overloaded()):
            return None
        # The head was verified in do_partial. Keep both language probes
        # disjoint and never mark the rest as read, even when ASR returns blank.
        head, width = int(DET_HEAD_S*SR/512), int(3*SR/512)
        end = lo + head
        ts = self._buf_t
        if (not 0 <= lo <= self.rec_blocks < end <= self.brk_i < hi <= len(ts)
                or hi-end < width or capture.size != (hi-lo)*512 or selected.size != capture.size
                or not ts[lo] or any(t is None or not 0 < t-p < .07
                                     for p,t in zip(ts[lo:hi-1],ts[lo+1:hi]))):
            return None
        key = _HybridTurn.identity(self)
        if self._det_lang(selected[-width*512:], None) != other:
            return None
        raw = capture[:head*512]
        aud = Channel._asr_input(self, raw, end)
        if not np.array_equal(aud, selected[:raw.size]) and self._det_lang(aud, None) != current:
            return None
        if key != _HybridTurn.identity(self) or self.stop_evt.is_set():
            return None
        return raw, aud, end

    def _hybrid_edge_read(self, turn, pcm, nb):
        """Confirm the stable ending on one contiguous ASR read, without moving the split."""
        cut, context = turn.handoff
        if not turn.result or pcm.size != cut*512:
            return None
        stream, confidence, stable = turn.result
        if (nb != cut or not 0 < self.rec_blocks < nb or not self.rec_text
                or not PIN_TEXT_TRUST <= confidence <= 1. or not stable
                or not stream.startswith(stable) or turn.key != turn.identity(self)
                or self.resolved != "client" or sess.cust_lang or not self.shared
                or not Channel._turn_language_matches(self, turn.lang)
                or getattr(self, "_diar_gap", False) or getattr(self, "_cpu_restored", 0)):
            return None
        # Only an ending in a script exclusive to the client is eligible.
        # An amount, name in another script or ambiguous short reply cannot qualify.
        last = re.search(r"[^\W\d_]+$", stable.rstrip(" .?!。！？…"))
        if (not last or not text_script_only(last[0], turn.lang)
                or text_lang_proof(last[0], sess.staff_lang)
                or len(_norm_cmp(stable)) <= len(_norm_cmp(self.rec_text))
                or not _hybrid_preserves(self.rec_text, stable, prefix=True)):
            return None
        read = Channel._context_end(
            self, np.concatenate((pcm, context)), self.rec_text, turn.lang, self.last_prob,
            whole=True, rescue=False, paired_prefix=True)
        if (not read or read[1] != turn.lang or not PIN_TEXT_TRUST <= read[2] <= 1.
                or turn.key != turn.identity(self) or self.stop_evt.is_set()
                or re.findall(r"\d+", read[0]) != re.findall(r"\d+", stable)
                or _hybrid_negations(read[0]) != _hybrid_negations(stable)
                or not _hybrid_preserves(stable, read[0])):
            return None
        heard, proof = _norm_cmp(read[0]), _norm_cmp(stable)
        if heard != proof:
            # The stream can see farther into the next turn. Return only
            # words heard by both, exactly as read at the physical edge.
            line = read[0].rstrip(" .?!。！？…")
            last = re.search(r"[^\W\d_]+$", line)
            if (len(heard) < .8 * len(proof) or not last
                    or not stable.casefold().startswith(line.casefold() + " ")
                    or not text_script_only(last[0], turn.lang)
                    or text_lang_proof(last[0], sess.staff_lang)):
                return None
        return read

    def _pair_language_break(self, lo, hi, current, detected, candidates, *, opening=None, stalled=None):
        """Split inside an unread multi-second window, not at its stale ASR cursor."""
        if (getattr(sess, "mic_profile", None) != "dual_omni"
                or not isinstance(getattr(self,"ac",None), PairEngine)
                or not getattr(self, "live_text", "") or getattr(self, "hidden", False)
                or getattr(self, "vis_dead", False)
                or getattr(self,"_aux_owned",False) or hi-lo < 3*SR/512
                or not asr_on_card() or overloaded()):
            return False
        if stalled is not None:
            key, cut = stalled
            if (candidates is not None or opening is not None or not lo < cut < hi
                    or current == detected or {current, detected} != {sess.staff_lang, sess.cust_lang}
                    or key != Channel._hybrid_mark(self) or not self._owner_live()):
                return False
        elif candidates:
            if current not in candidates or detected not in candidates or detected == current:
                return False
        elif (detected != sess.staff_lang or getattr(self,"resolved",None) != "client"
              or not Channel._turn_language_matches(self,current)):
            return False
        ts = self._buf_t
        if not (0 <= lo < hi <= len(ts)) or not ts[lo] or not ts[hi-1]:
            return False
        if any(t is None or not 0 < t-p < .07 for p,t in zip(ts[lo:hi-1],ts[lo+1:hi])):
            return False
        if stalled is not None:
            if not self.ac.pause_contrast(ts[lo],ts[cut-1],ts[hi-1]):
                return False
        else:
            at = self.ac.level_transition(ts[lo],ts[hi-1])
            if at is None:
                return False
            cut = min(range(lo,hi), key=lambda i: abs(ts[i]-at)) + 1
        if (cut < self.rec_blocks or (cut-lo)*512 < DET_HEAD_S*SR
                or (hi-cut)*512 < (THIRD_TRUST_S if opening is not None else 1.)*SR
                or cut*512 < THIRD_TRUST_S*SR):
            return False
        # Each half must verify itself. Do not attribute the mixture to
        # either participant from levels or the language of the full window.
        width = int(3*SR/512)
        left = _turn_pcm(self.buf,max(lo,cut-width),cut)
        right = _turn_pcm(self.buf,max(cut,hi-width),hi)
        if stalled is not None and (left.size != (cut-lo)*512 or right.size != (hi-cut)*512):
            return False
        if (self._det_lang(Channel._asr_input(self, left, cut), candidates) != current
                or self._det_lang(Channel._asr_input(self, right, hi), candidates) != detected):
            return False
        if stalled is not None and (key != Channel._hybrid_mark(self) or not self._owner_live()):
            return False
        if opening is not None:
            if self._hybrid is not opening or not opening.continuous(self):
                return False
            # Already buffered context for ASR only. Keep clocks, ownership,
            # the voice sample and every block of the next turn unchanged.
            end = cut + math.ceil(min(.32, ASR_CHUNK_OVERLAP_S)*SR/512)
            if cut < end <= opening.cursor and end*512 <= ASR_CHUNK_S*SR:
                opening.handoff = cut, _turn_pcm(self.buf, cut, end)
        try:
            if not self._sentence_break(cut, hard=True):
                return False
        finally:
            if opening is not None:
                opening.handoff = None
        self.rec_lang, self._lang_hyp = detected, False
        return True

    def _pause_handoff(self):
        """The outgoing mic can see silence while the reply is already
        running on its peer. Split before claiming that time as silence.
        """
        ac = getattr(self, "ac", None)
        if (not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or not self.shared or self._aux_owned or not self._own
                or self.hidden or self.vis_dead or not self.rec_text or not self.rec_blocks
                or not sess.cust_lang or not sess.staff_lang or sess.cust_lang == sess.staff_lang
                or not Channel._turn_language_matches(self, self.rec_lang)
                or not self._owner_live() or not asr_on_card() or overloaded()):
            return False
        peer = "b" if self._turn_blk_src == "a" else "a"
        role = "staff" if self.resolved == "client" else "client"
        if ac.role_for_side(peer) != role:
            return False
        hi, ts = len(self.buf), self._buf_t
        need = round(DET_HEAD_S * SR/512)
        if hi - self.rec_blocks < need or len(ts) != hi or not ts[-1]:
            return False
        start = max(self.buf_pre, hi - 3*need)
        stamps = ts[start:]
        if (not stamps or any(t is None for t in stamps)
                or any(abs(y-x-512/SR) > .004 for x,y in zip(stamps, stamps[1:]))):
            return False
        at = ac.cardioid_transition(stamps[0], stamps[-1])
        if at is None:
            return False
        split = min(range(start,hi), key=lambda i: abs(ts[i]-at-ac.win_s/2)) + 1
        cut = max(self.rec_blocks, split)
        if (cut*512 < THIRD_TRUST_S*SR or not need <= hi-cut <= 2*need
                or not self.ac.sync_reliable(ts[cut], ts[-1])):
            return False
        raw = _turn_pcm(self.buf, hi-need, hi)
        alt = Channel._asr_input(self, raw, hi)
        new = sess.cust_lang if role == "client" else sess.staff_lang
        if (alt is raw or self._det_lang(alt, [sess.staff_lang,sess.cust_lang]) != new
                or not self._owner_live() or not self._sentence_break(cut, hard=True)):
            return False
        self.rec_lang, self._lang_hyp = new, False
        return True

    def _cardioid_handoff(self, lo, hi, current, detected, candidates):
        """Resolve a mixed-language chunk only when both microphones agree on a step."""
        if (getattr(sess, "mic_profile", None) != "dual_cardioid"
                or not isinstance(getattr(self, "ac", None), PairEngine)
                or self.hidden or self.vis_dead
                or not candidates or current not in candidates or detected not in candidates
                or current == detected or getattr(self, "_aux_owned", False)
                or not asr_on_card() or overloaded()):
            return False
        ts = self._buf_t
        if hi > len(ts) or not ts[lo] or not ts[hi-1]:
            return False
        at = self.ac.cardioid_transition(ts[lo], ts[hi-1])
        if at is None or any(t is None or not 0 < t-p < .07
                             for p,t in zip(ts[lo:hi-1],ts[lo+1:hi])):
            return False
        cut = min(range(lo,hi), key=lambda i: abs(ts[i]-at)) + 1
        need = round(DET_HEAD_S*SR/512)
        if (cut-lo < need or hi-cut < need or cut < self.rec_blocks
                or cut*512/SR < THIRD_TRUST_S):
            return False
        tail = _turn_pcm(self.buf, hi-need, hi)
        tail = Channel._asr_input(self, tail, hi)
        if self._det_lang(tail, candidates) != detected:
            return False
        # Finalize through the usual decoder so the unread end is retained.
        # _sentence_break transfers all later blocks and their capture clocks.
        if not self._sentence_break(cut, hard=True):
            return False
        self.rec_lang = detected
        self._lang_hyp = False
        return True

    def _turn_language_matches(self, lang):
        """Check the existing role without committing a pending auto language."""
        role = getattr(self, "resolved", None)
        if not lang or role not in ("staff", "client"):
            return False
        if not sess.cust_lang and role == "client":
            return (getattr(sess, "lang_mode", None) == "auto" and lang != sess.staff_lang
                    and not getattr(self, "_lang_hyp", False))
        return Channel._col_of_lang(self, lang) == role

    def _speaker_change(self, lo: int, lang: str, why: str,
                        hard: bool = False) -> bool:
        ""
        if not (self.live_text or "") or self.hidden or self.vis_dead:
            return False
        try:
            own_now = self._forced_lang()
        except Exception:                        # noqa: BLE001
            own_now = None
        cut = self._cut_pause(lo) if lo > 0 else lo
        # Never move a cut from inside the committed prefix past its end.
        # Usually live_text already covers it. A frozen preview can lag behind.
        cursor = getattr(self, "rec_blocks", 0)
        if 0 < lo <= cursor < cut:
            cut = cursor
        if cut < 8:
            return False

        # A short hypothesis can be replaced. Never erase an answer that
        # has already reached the correct column. Let the normal split keep
        # the answer, or retain it unchanged if the split is still too early.
        published = (getattr(self, "shown", False) and own_now and own_now != lang
                     and Channel._turn_language_matches(self, own_now)
                     and text_lang_proof(self.live_text, own_now))
        if cut * 512 / SR < THIRD_TRUST_S and not published:
            if self._pin_fixed:
                return False
            self._pin_fixed = True
            self._lang_hyp = self._lang_hyp_src = False
            self.rec_lang = lang
            self._draft_len = 0
            self.rec_text = ""
            self.live_text = ""
            self.rec_blocks = 0
            self.done_text = ""
            self.done_blocks = 0
            self.seg_items = []
            self._skip_spans = []
            self._stuck_win = None
            self._stuck_hits = 0
            dlg_log(f"shared lang ({self.utt_id}): {why} — голова пузыря "
                    f"{cut * 512 / SR:.1f}s, резать нечего: пин "
                    f"{own_now or 'det'} переприкреплён на {lang}, окна "
                    f"читаются заново")
            return True
        turn = getattr(self, "_hybrid", None)
        unread = hard and isinstance(turn, _HybridTurn) and turn.unread_before(self, cut, lang)
        if not self._sentence_break(cut, text=self.live_text if not unread else None,
                                    tail="", hard=hard):
            return False
        self.rec_lang = lang
        self._lang_hyp = False
        dlg_log(f"shared lang ({self.utt_id}): {why} — говорящий сменился: "
                f"пузырь в пине {own_now or 'det'} закрыт, новый читает в {lang}")
        return True

    def _silent_probe(self, lo: int, hi: int):
        ""
        if not getattr(self, "shared", False):
            return None
        stepb = max(1, int(ASR_CHUNK_S * SR / 512))
        nb = len(self.buf)
        top = min(int(hi), nb)
        pos = int(lo)
        if pos >= top:
            return None
        try:
            own = self._forced_lang()
            cands = [c for c in (self._shared_cands() or [])
                     if c and c != own]
        except Exception:                        # noqa: BLE001
            return None
        cands = cands[:2]
        if not cands:
            return None

        part = int(lo)
        for _ in range(PROBE_PARTS):
            if part >= top:
                return None
            seg = _turn_pcm(self.buf, part, min(top, part + stepb))
            if seg.size < int(0.4 * SR):
                part += stepb
                continue
            for lang in cands:
                try:
                    t2, _l2, _p2 = self._asr_pin(seg, lang)
                except Exception as exc:
                    dlg_log(f"ANOMALY: проба окна ({self.utt_id}) упала: "
                            f"{type(exc).__name__}: {exc}")
                    return None
                if t2 and not text_garbage(t2) and text_lang_proof(t2, lang):
                    return lang, t2.strip()
            part += stepb
        return None

    def _reread_langs(self, seg) -> list:
        ""
        out = []
        try:
            own = self._forced_lang()
        except Exception:                        # noqa: BLE001
            own = None
        if own:
            out.append(own)
        try:
            for c in (self._shared_cands() or []):
                if c and c not in out:
                    out.append(c)
        except Exception:                        # noqa: BLE001
            pass
        if len(out) < 3:
            topk = getattr(asr, "detect_topk", None)
            if topk is not None:
                try:
                    for c, _p in (topk(seg, None, 3) or []):
                        if c and c not in out:
                            out.append(c)
                except Exception:                # noqa: BLE001
                    pass
        return out[:3]

    def _reread_spans(self, text: str, blocks=None) -> str:
        ""
        spans = list(getattr(self, "_skip_spans", None) or [])
        self._skip_spans = []
        if not spans:
            return text

        stepb = max(1, int(ASR_CHUNK_S * SR / 512))
        blocks = self.buf if blocks is None else blocks
        nb = len(blocks)
        try:
            own = self._forced_lang()
        except Exception:                        # noqa: BLE001
            own = None
        calls, alt, got = 0, 0, []
        for lo, hi in spans:
            pos, top = int(lo), min(int(hi), nb)
            while pos < top and calls < REREAD_CALLS:
                seg = _turn_pcm(blocks, pos, min(top, pos + stepb))
                if seg.size < int(0.4 * SR):
                    break
                hit = ""
                for lang in self._reread_langs(seg):
                    calls += 1
                    try:
                        t2, _l2, _p2 = self._asr_pin(seg, lang)
                    except Exception as exc:
                        dlg_log(f"ANOMALY: дочитывание окна ({self.utt_id}) упало: "
                                f"{type(exc).__name__}: {exc}")
                        calls = REREAD_CALLS
                        break
                    if t2 and not text_garbage(t2):
                        if own and lang != own:

                            alt += 1
                            dlg_log(f"skip re-read ({self.utt_id}): молчавшее окно "
                                    f"прочитано в пине {lang} — чужую речь в "
                                    f"этот пузырь не кладём")
                            break
                        hit = t2.strip()
                        break
                    if calls >= REREAD_CALLS:
                        break
                if hit:
                    got.append(hit)
                pos += stepb
        joined = " ".join(g for g in got if g).strip()
        if joined:
            dlg_log(f"skip re-read ({self.utt_id}): добито {len(spans)} окно "
                    f"({len(joined)} знаков) на закрытии пузыря, чужих пинов {alt}")
            merged = _merge_chunk(text, joined)
            if merged == text + joined and text and _SPACED_SCRIPT.match(joined[0]):
                merged = text.rstrip() + " " + joined
            text = merged
        return text

    def _log_empty_final(self, where, iv, audio_s, voiced_s, lang, prob,
                         pin, own, turn):
        ""
        code, elang, econf = asr_empty_reason()
        with _EMPTY_LOCK:
            n = int(EMPTY_STATS["n"])
        try:
            i0, i1 = iv
            iv_s = f"{float(i0):.2f}-{float(i1):.2f}"
        except Exception:                       # noqa: BLE001
            iv_s = "none"
        dlg_log(f"final empty ({self.utt_id}): cause={code or 'none'} "
                f"iv={iv_s} audio={float(audio_s):.2f} "
                f"voiced={float(voiced_s):.2f} lang={lang or 'none'}"
                f"/p={float(prob or 0.0):.2f} conf={float(econf):.2f} "
                f"elang={elang or 'none'} pin={pin or 'none'} path={where} "
                f"own={own} epoch={int(getattr(self, 'epoch', 0) or 0)} "
                f"turn={int(turn or 0)} n={n}")

    def _sparse_opening_end(self, prefix, text, lang, cursor, end):
        """A long voiced tail can return one token, bypassing the blank-tail rescue."""
        if (sess.mic_profile != "dual_omni" or sess.cust_lang or lang != self.rec_lang
                or getattr(self, "resolved", None) != "client"
                or not 0 < cursor < end or not prefix or not text
                or not Channel._turn_language_matches(self, lang)):
            return False
        flags = getattr(self, "_buf_v", ())
        if len(flags) != end:
            return False
        head, tail = sum(flags[:cursor]), sum(flags[cursor:])
        if min(head, tail)*512 < 2*SR:
            return False
        before = len(_norm_cmp(prefix))
        added = len(_norm_cmp(text))-before
        return before >= 9 and 0 < 4*added*head < before*tail

    def _staff_tail_evidence(self, lang, prob, text):
        """Count speech belonging to this turn beyond the last committed ASR block."""
        snap = getattr(self, "_sp_snap", None) or {}
        flags = getattr(self, "_buf_v", ())
        cursor = getattr(self, "rec_blocks", 0)
        if (not Channel._opening_staff(self, lang, prob, text)
                or getattr(self, "rec_lang", None) != lang or getattr(self, "_cpu_restored", 0)
                or getattr(self, "_turn_gen", None) != getattr(self, "_src_gen", None)
                or getattr(self, "_skip_spans", ()) or snap.get("pending_cut") is not None
                or not 0 < cursor < len(flags) or len(flags) != snap.get("nb")):
            return False
        # One bit per 32 ms. Count an overlapping span at most once. A pending
        # speaker change cannot license an extension, even if the text matches.
        owned = bytearray(len(flags))
        for span in snap.get("spans", ()):
            lo, hi = max(cursor, span["b0"]), min(len(flags), span["b1"])
            if hi > lo:
                if span["attr"] != "self":
                    return False
                owned[lo:hi] = flags[lo:hi]
        return sum(owned) * 512 >= 2 * SR

    def _context_end(self, audio, text, lang, prob, *, whole=False, rescue=True,
                     paired_prefix=False, overlap=None, split_at=0):
        """One bounded GPU pass on the same utterance, sharing the end-repair budget."""
        # Auto locks the client language later, in finish_utt. An established
        # first turn still gets the same single end repair as a manual turn.
        opening = (whole and not sess.cust_lang and lang in supported_langs()
                   and lang != sess.staff_lang and getattr(sess, "lang_mode", None) == "auto"
                   and getattr(self, "shared", False) and getattr(self, "resolved", None) == "client"
                   and getattr(self, "rec_lang", None) == lang and getattr(self, "rec_blocks", 0)
                   and text and text_lang_proof(text, lang)
                   and (rescue or paired_prefix or Channel._dangling_end(text)))
        verify_tail = (whole and not opening and not paired_prefix
                       and _hybrid_open_tail(self, text, lang, overlap, audio.size))
        rev = getattr(sess, "lang_rev", None)
        stop = getattr(self, "stop_evt", None)
        if (not lang or (lang not in (sess.staff_lang, sess.cust_lang) and not opening and not verify_tail)
                or (not whole and (not getattr(self, "shared", False)
                                   or getattr(self, "aux", None) is None))
                or not getattr(self, "_own", True) or (stop is not None and stop.is_set())
                or getattr(self, "_extra_reads", 0)
                or not (SR <= audio.size <= (ASR_WHOLE_S if whole else min(10, ASR_CHUNK_S + 2)) * SR)
                or overloaded() or not asr_on_card()):
            return None
        self._extra_reads = 1
        started = time.monotonic()
        try:
            full, iso, score = self._asr_pin(audio, lang)
        except Exception as exc:
            dlg_log(f"whole ASR fallback ({self.utt_id}): {type(exc).__name__}")
            return None
        if ((stop is not None and stop.is_set()) or getattr(sess, "lang_rev", None) != rev
                or not full or norm_lang(iso) != lang or text_garbage(full)
                or not text_lang_proof(full, lang)):
            return None
        before = _norm_cmp(text or "")
        after = _norm_cmp(full)
        if (whole and isinstance(overlap, _HybridOverlap) and overlap.short is None
                and before != after and _hybrid_duplicate_at(text, len(overlap.prefix))):
            if not (after.startswith(_norm_cmp(overlap.prefix))
                    and after.endswith(_norm_cmp(text[len(overlap.prefix):]))):
                return None
            if (not rescue and not opening and not paired_prefix
                    and PIN_TEXT_TRUST <= float(score or 0) <= 1.
                    and _hybrid_repeated_join(self, overlap, text, full, lang, audio.size)):
                return full, lang, score
            # An inconclusive timestamp match gives no extra permission. Keep
            # the usual two-anchor comparison below for an otherwise intact read.
        if verify_tail:
            if (PIN_TEXT_TRUST <= float(score or 0) <= 1.
                    and _hybrid_open_tail(self, text, lang, overlap, audio.size)
                    and _hybrid_tail_agrees(overlap, text, full, audio.size)):
                return full, lang, score
            return None
        if opening or paired_prefix:
            # A different negative in the new ending must not mask a lost one.
            if (not float(score or 0) >= .90 or len(after) <= len(before)
                    or not _hybrid_preserves(text, full)
                    or _hybrid_negations(text) - _hybrid_negations(full)):
                return None
        if whole:
            # Similar spelling can hide a different count. Compare it first.
            if not opening and not paired_prefix and before != after:
                quantity = _hybrid_quantity_match(
                    self, text, full, lang, float(score or 0), float(prob or 0), rescue, audio.size, split_at)
                if quantity is not None:
                    return (full, lang, score) if quantity else None
            # A complete decode can be shorter after removing repeated words.
            aligned = False
            if (len(before) >= 6 and .60 * len(before) <= len(after) <= 2 * len(before)
                    and float(score or 0) >= .90
                    and (not re.search(r"\d", before)
                         or re.findall(r"\d+", before) == re.findall(r"\d+", after))):
                anchors, ratio = _hybrid_alignment(before, after)
                aligned = bool(anchors and ratio >= .55
                               and anchors[0].a <= max(5, len(before) // 4)
                               and anchors[0].b <= max(5, len(after) // 4)
                               and len(before) - anchors[-1].a - anchors[-1].size
                               <= min(10, len(after) - anchors[-1].b - anchors[-1].size + 2))
                if (not aligned and overlap is not None and not rescue and not paired_prefix
                        and not opening and PIN_TEXT_TRUST <= float(score) <= 1.):
                    aligned = _hybrid_overlap_end(self, overlap, text, full, lang, audio.size,
                                                  anchors, ratio)
            if (aligned and len(before) - len(after) >= 8
                    and getattr(sess, "mic_profile", None) == "dual_omni"
                    and getattr(self, "resolved", None) == "staff" and lang == sess.staff_lang
                    and not getattr(self, "_cpu_restored", 0)
                    and _staff_source_ok(text, lang) and not text_garbage(text)
                    and _lost_sentence(text, full, anchors)):
                return None
            if aligned and (opening or paired_prefix):
                # Extra words near the beginning are no evidence of a new ending.
                last = anchors[-1]
                if len(after) - last.b <= len(before) - last.a:
                    return None
            # A non-empty stream can stop after the first clause. The normal
            # twofold limit would discard an already decoded, exact continuation.
            if (not aligned and not rescue and not paired_prefix and not opening
                    and len(before) >= 6 and len(after) > 2 * len(before)
                    and after.startswith(before) and after.count(before) == 1
                    and PIN_TEXT_TRUST <= float(score or 0) <= 1.
                    and Channel._staff_tail_evidence(self, lang, score, full)
                    and _hybrid_preserves(text, full, prefix=True)):
                aligned = True
            dlg_log(f"whole ASR ({self.utt_id}): {audio.size/SR:.2f}s "
                    f"{len(before)}->{len(after)} accept={aligned} "
                    f"{(time.monotonic()-started)*1000:.0f}ms")
            if aligned:
                return full, lang, score
            if not rescue:
                return None
        if len(after) <= len(before):
            return None

        missing_start = any(lo == 0 for lo, _ in getattr(self, "_skip_spans", ()))
        aligned_end = missing_start and len(before) >= 6 and after.endswith(before)

        matched = False
        if (len(before) >= 9 and not after.startswith(before)
                and float(score or 0) >= 0.9):
            anchors = [b for b in difflib.SequenceMatcher(
                None, before, after, autojunk=False).get_matching_blocks() if b.size >= 3]
            matched = (len(anchors) >= 2 and anchors[0].a <= 2 and anchors[0].b <= 2
                       and sum(b.size for b in anchors) >= 0.55 * len(before)
                       and re.findall(r"\d+", before) == re.findall(r"\d+", after))
        if before and not (after.startswith(before) or aligned_end or matched):
            full = _extend_endpoint(text, full)
            if len(_norm_cmp(full)) <= len(before):
                return None
        dlg_log(f"end context ({self.utt_id}): {audio.size / SR:.2f}s "
                f"{len(before)}→{len(_norm_cmp(full))} знаков")
        return full, lang, max(float(prob or 0), float(score or 0))

    def _cpu_retry_lang(self, force, size):
        opening = getattr(self, "_cpu_opening", None)
        if opening and cpu_product_mode() and not force and not self.rec_text and not self.rec_lang:
            self._cpu_opening = None
            if (opening[:3] == (self.utt_id, sess.staff_lang, sess.cust_lang)
                    and not self.rec_blocks and size >= opening[4]):
                return opening[3]
        rejected = getattr(self, "_cpu_rejected_pin", None)
        if (not rejected or not cpu_product_mode() or force or self.rec_text or self.rec_lang
                or getattr(self, "rec_blocks", 0)
                or rejected[:3] != (self.utt_id, sess.staff_lang, sess.cust_lang)
                or rejected[3] not in (sess.staff_lang, sess.cust_lang)
                or size < rejected[4]):
            return None
        self._cpu_rejected_pin = None
        return sess.staff_lang if rejected[3] == sess.cust_lang else sess.cust_lang

    def _cpu_empty_end(self, tail, window, text, pin, elapsed):
        """One wider read after a blank CPU decode, on exactly the same input."""
        if (not cpu_product_mode() or asr_on_card() or not pin or pin != self.rec_lang
                or pin not in (sess.staff_lang, sess.cust_lang)
                or not getattr(self, "_own", False) or getattr(self, "vis_dead", False)
                or getattr(self, "_aux_owned", False) or getattr(self, "_skip_spans", None)
                or getattr(self, "_extra_reads", 0) or not self.rec_blocks
                or not SR <= tail.size <= 4.5 * SR
                or asr_empty_reason()[:2] != ("no_speech", pin)
                or self.stop_evt.is_set()):
            return text
        stamps = getattr(self, "_buf_t", None)
        if not stamps or len(stamps) <= self.rec_blocks:
            return text
        cut = stamps[self.rec_blocks]
        if (cut is None or self.last_own < cut + .25 or self._is_quiet(tail)
                or not text_lang_proof(text, pin)):
            return text
        size = tail.size + 40 * 512  # 1.28 s of left context, same endpoint
        projected = elapsed * size / tail.size
        if (window.size < size or size > ASR_CHUNK_S * SR or projected > 2.5
                or (self.q is not None and self.q.qsize() +
                    1.25 * projected * SR / 512 >= BACKLOG_WARN)):
            return text
        pcm = window[-size:]
        if not np.array_equal(pcm[-tail.size:], tail):
            pcm = Channel._asr_input(self, pcm, len(stamps))
            if not np.array_equal(pcm[-tail.size:], tail):
                return text
        self._extra_reads = 1
        start = time.monotonic()
        try:
            full, iso, score = self._asr_pin(pcm, pin)
            if (self.stop_evt.is_set() or self.vis_dead or norm_lang(iso) != pin
                    or not (float(score or 0.) >= .90)):
                return text
            joined = _join_cpu_end(text, full, pin)
            dlg_log(f"cpu end ({self.utt_id}): {tail.size / SR:.2f}s "
                    f"retry={time.monotonic()-start:.2f}s accepted={joined != text}")
            return joined
        except Exception as exc:
            dlg_log(f"cpu end ({self.utt_id}): {type(exc).__name__}")
            return text

    def _finish_tail(self, tail, window, *, evidence=None):
        ""
        rt = (getattr(self, "rec_text", "") or "").strip()
        if isinstance(asr, asr_tiny.TinyASR) and not rt:
            # The native full pass owns its context windows and joins them once.
            return self._asr_pin(tail if tail.size else window, self._forced_lang(),
                                 other_mic=self._tiny_other_mic)
        try:
            force = self._forced_lang()
        except Exception:                        # noqa: BLE001
            force = None

        if tail.size < int(0.4 * SR):
            # A recheck may relabel a tentative opening, never the text
            # already shown or a longer prefix outside the recheck window.
            previous = force
            part = window[-int(ASR_CHUNK_S * SR):]
            if not rt or (not getattr(self, "shown", False) and part.size == window.size):
                force = self._lang_recheck(part, force)
            end, iso, confidence = self._asr_pin(part, force)
            if rt and force != previous:
                if (end and norm_lang(iso) == force and text_lang_proof(end, force)
                        and not text_garbage(end) and float(confidence or 0.) >= .90):
                    return end, iso, confidence
                self.rec_lang = previous
                return rt, previous, float(getattr(self, "last_prob", 0.) or 0.)
            if rt and not (end or "").strip().startswith(rt):
                # A tiny remainder cannot justify replacing or duplicating
                # the entire previously decoded head.
                end = _extend_endpoint(rt, end or "")
                iso = self.rec_lang or iso
            return end, iso, confidence
        # A rejected acoustic language guess is not a verified speaker.
        # Reuse the scheduled final call for the other configured language
        # only when it will reread the same opening. No extra decode.
        retry_other = Channel._cpu_retry_lang(self, force, tail.size)
        if retry_other:
            force = retry_other
            dlg_log(f"cpu final ({self.utt_id}): retry in {force}")
        step = int(ASR_CHUNK_S * SR)
        ov = int(ASR_CHUNK_OVERLAP_S * SR)
        merged = rt
        lang = self.rec_lang or getattr(self, "last_lang", None)
        prob = float(getattr(self, "last_prob", 0.0) or 0.0)
        if retry_other:
            # last_lang may describe the rejected empty preview. Only the
            # first nonempty validated tail can establish a new language.
            lang, prob = None, 0.
        pos, calls = 0, 0
        n = len(tail)
        whole = False
        while pos < n and calls < 6:
            seg = tail[pos:min(n, pos + step)]
            if seg.size < int(0.4 * SR):
                whole = True
                break
            t0 = time.monotonic()
            try:
                if evidence and not pos:
                    with capture_asr_tokens(True) as observed:
                        read = self._asr_pin(seg, force)
                    t2, l2, p2 = _cpu_hybrid_choice(evidence, read, observed, seg.size) or read
                else:
                    t2, l2, p2 = self._asr_pin(seg, force)
            except Exception as exc:                   # noqa: BLE001
                dlg_log(f"finish tail ({self.utt_id}): распознавание хвоста "
                        f"сорвалось: {type(exc).__name__}: {exc}")
                break
            calls += 1
            if _DBG:
                dlg_log(f"dbg tail asr ({self.utt_id}): {seg.size / SR:.1f}s "
                        f"за {time.monotonic() - t0:.2f}s → "
                        f"{len(t2 or '')} знаков (приватность .166)")
            if t2 and not text_garbage(t2):
                merged = _merge_chunk(merged, t2)
            elif not t2 and rt and not pos and n <= step and l2 == force:
                merged = Channel._cpu_empty_end(self, tail, window, rt, force,
                                               time.monotonic() - t0)
            if l2 and not lang and (not retry_other or merged):
                lang = l2
            prob = max(prob, float(p2 or 0.0))
            if pos + step >= n:
                whole = True
                break
            # Shift the last overlap back if only a fraction of a word
            # would otherwise be skipped by the minimum decoder window.
            pos = min(pos + step - ov, n - min(step, int(0.8 * SR)))
        if not whole:

            dlg_log(f"finish tail ({self.utt_id}): дочитано {(pos + step) / SR:.1f}s "
                    f"из {n / SR:.1f}s — потолок {calls} вызовов, остаток "
                    f"{(n - pos) / SR:.1f}s не прочитан")
        if (len((merged or "").strip()) <= len(rt) and n >= int(0.4 * SR)
                and not self._is_quiet(tail)):

            self._log_empty_final("tail", getattr(self, "_claim_iv", None),
                                  n / SR, self.voiced_n * 512 / SR, lang,
                                  prob, force, getattr(self, "_own", None),
                                  getattr(self, "turn", 0))

        pl = (sess.staff_lang, sess.cust_lang)
        town, tforeign = phrase_script_votes(merged, pl)
        if town >= _MIN_FOREIGN and town > tforeign:
            merged = strip_bubble_foreign(merged, lang or self.rec_lang, pl)
        self.rec_text = merged
        if lang:
            self.rec_lang = lang
        return merged, lang, prob

    def _sentence_wait(self) -> float:
        ""
        return max(SENT_SPLIT_MIN_WAIT,
                   SENT_SPLIT_MIN_S * (SENT_SPLIT_DECAY **
                                       getattr(self, "sent_chain", 0)))

    def _sentence_cool(self) -> float:
        ""
        return max(0.4, SENT_SPLIT_COOL_S * (SENT_SPLIT_DECAY **
                                             getattr(self, "sent_chain", 0)))

    def _pre_pause_done(self) -> bool:
        ""
        if self.q is None or self.q.empty():
            return True

        oldest = self._q_head_t()
        return oldest is not None and oldest >= float(self.last_voice)

    def _thought_hold(self):
        ""
        if not THOUGHT_HOLD:
            return 0.0, ""

        if getattr(self, "_cardioid_read", None) and Channel._peer_at_pause(self):
            return min(THOUGHT_HOLD_S, HOLD_LOOKAHEAD_S), "второй вход"
        if self.brk_i is not None:
            # Only an untestably early diar marker can wait another few frames.
            # Never extend a real handoff, an established voice, or a complete sentence.
            if (speaker is not None and Channel._early_diar_mark(self)
                    and .60*SR <= self.voiced_n*512 < SPEAKER_MIN_UTT*SR
                    and self._own and self.vis and not self.hidden and not self.vis_dead
                    and self.rec_text and self.rec_text.rstrip()[-1:] not in SENT_PUNCT
                    and Channel._opening_staff(self, self.rec_lang, self.last_prob, self.rec_text)
                    and asr_on_card() and not overloaded()):
                return min(.25, THOUGHT_HOLD_S, HOLD_LOOKAHEAD_S), "первый ответ"
            return 0.0, "смена"
        text = (getattr(self, "live_text", "") or
                getattr(self, "rec_text", "")).strip()
        # A first syllable may produce either no draft or a tiny stable one.
        # Give the same brief lookahead in both cases while a recent staff
        # sample awaits verification. A complete reply still closes as usual.
        ref = getattr(sess, "_staff_check", None)
        cap = min(THOUGHT_HOLD_S, HOLD_LOOKAHEAD_S)
        if (ref and speaker is not None and getattr(self, "aux", None) is not None
                and .18 * SR <= getattr(self, "voiced_n", 0) * 512 < .5 * SR
                and self.buf_n < MAX_TURN * SR and not self.hidden and not self.vis_dead
                and 0 <= self._tref - ref[1] <= AUX_WIN_S and str(ref[0]) not in sess.dropped
                and getattr(self, "rec_lang", None) in (None, sess.staff_lang)
                and (not text or (self.rec_lang == sess.staff_lang
                     and text[-1] not in SENT_PUNCT and not self._recent_own_done()
                     and not self._dangling_end(text)))
                and _resume_enabled()):
            return min(cap, RESUME_HOLD), "голос"
        if not text:
            return 0.0, ""
        if self.buf_n >= MAX_TURN * SR:
            return 0.0, "потолок"

        if self._dangling_end(text):
            if getattr(self, "_cardioid_read", None) and Channel._cardioid_pause_complete(self):
                return min(cap, RESUME_HOLD), "после черновика"
            # A connector in a stale partial is not evidence about the end of
            # the utterance. Only shorten the extra wait after both a substantial
            # unread *voiced* tail and real silence. do_final still reads it all.
            pos = getattr(self, "rec_blocks", 0)
            flags = getattr(self, "_buf_v", ())
            if (pos and getattr(self, "aux", None) is not None
                    and len(flags) == len(self.buf) and text == self.rec_text.strip()
                    and (_resume_enabled() or (
                        cpu_product_mode() and sess.mic_profile == "dual_cardioid"
                        and getattr(self, "q", None) is not None
                        and self.q.qsize() * 512 >= SILENCE_END * SR))):
                pause = max(1, math.ceil(SILENCE_END * SR / 512))
                if (len(flags) - pos >= 2 * pause and not any(flags[-pause:])
                        and sum(flags[pos:]) >= pause):
                    return min(cap, RESUME_HOLD), "после черновика"

            return cap, "оборвано"
        if text[-1] in SENT_PUNCT:
            return 0.0, "точка"
        if self._recent_own_done():

            return 0.0, "договаривает"
        if self._tokens_stable():
            return 0.0, "стабильно"
        # An uncertain partial without an open connector doesn't justify
        # another two seconds of build-up. Keep the longer hold for dangling
        # clauses and the existing CPU policy.
        if _resume_enabled():
            cap = min(cap, RESUME_HOLD)
        return cap, "вдох"

    def _hold_due(self, tref, own_quiet, room_quiet, hold):
        ""
        if hold <= 0.0:
            return True
        if own_quiet >= SILENCE_END + hold:
            return True
        return (self._hold_t0 > 0.0
                and tref - self._hold_t0 >= HOLD_BUDGET_S
                and own_quiet >= SILENCE_END)

    @staticmethod
    def _dangling_end(text: str) -> bool:
        ""
        t = (text or "").rstrip()
        if not t:
            return False
        if t[-1] in ",;:—–、":
            return True
        m = re.search(r"([^\s,;:—–、]+)\s*$", t)
        if not m:
            return False
        w = m.group(1).lower().strip("«»\"'()…")

        w = w.strip("。．.!！?？")
        if w in HOLD_DANGLING:
            return True
        if _HOLD_JA_TAIL.search(w):
            return True

        return bool(_HOLD_JA_STEM.search(w))

    def _recent_own_done(self) -> bool:
        ""
        hist = getattr(self, "_own_done", None)
        if not hist or len(hist) < 3:
            return False
        done = sum(1 for s in hist
                   if s and s.strip() and s.strip()[-1] in SENT_PUNCT)
        return done * 2 >= len(hist)

    def _tokens_stable(self) -> bool:
        ""
        txt = (getattr(self, "live_text", "") or
               getattr(self, "rec_text", ""))
        prev = getattr(self, "_partial_txt", "")
        st = getattr(self, "_stable_t", 0.0)
        tref = getattr(self, "_tref", 0.0)
        if not prev or st <= 0.0 or tref <= 0.0:
            return False
        return txt == prev and (tref - st) >= PARTIAL_EVERY

    _STAGE_NAMES = frozenset(("cap_begin", "cap_end", "partial1", "pause_ok",
                              "hold", "asr_done", "final", "draft1", "trans"))

    def _stage_mark(self, name, t, why=""):
        ""
        if name not in self._STAGE_NAMES:
            return
        st = getattr(self, "_stage_t", None)
        if st is None:
            st = self._stage_t = {}
        if name not in st:
            st[name] = t
        if why and name == "hold":
            st["hold_why"] = why
        role = getattr(self, "role", None)
        if role is not None:
            view = STAGE_VIEW.setdefault(role, {"t": {}, "why": ""})
            view["t"].setdefault(name, t)
            if why and name == "hold":
                view["why"] = why

    def _quiet_margin(self) -> float:
        ""
        return QUIET_MARGIN_DB

    def _quiet_level(self, audio):
        ""
        try:
            # Compare capture PCM to the noise floor of that *same* device.
            # The coordinator may already be preparing a different next turn.
            stats = self.astats if getattr(self, "_turn_blk_src", None) == "b" else self.stats
            ndb = float(stats.noise_db)
            if ndb <= -100.0:
                return None
            udb = float(seg_stats(audio)["rms_db"])
        except Exception:
            return None
        return udb, ndb

    def _is_quiet(self, audio) -> bool:
        lv = self._quiet_level(audio)
        return lv is not None and lv[0] < lv[1] + self._quiet_margin()

    def _quiet_client_read(self, pcm, text, lang, prob, heard):
        """A rising percentile during uninterrupted speech is not a speaker change.

        Protect only an already open single-mic conversation. Keep the
        original final, voice, enrollment and language checks in force.
        """
        if (getattr(sess, "mic_profile", None) != "single" or getattr(self, "aux", None) is not None
                or not getattr(self, "shared", False) or not getattr(self, "_own", False)
                or not asr_on_card() or sess.dialog_state != "open" or not sess.staff_confirmed
                or self.hidden or self.vis_dead or self.resolved not in (None, "client")
                or not lang or lang != sess.cust_lang or not sess.staff_lang or lang == sess.staff_lang
                or self.rec_lang not in (None, lang) or heard not in (None, lang)
                or min(self.voiced_n*512, pcm.size) < RESCUE_MIN_VOICED_S*SR):
            return False
        if text:
            if not PIN_TEXT_TRUST <= (prob or 0.) <= 1. or not text_speaks(text, lang, sess.staff_lang):
                return False
        elif (self.resolved != "client" or self.rec_lang != lang or not self.rec_blocks
              or pcm.size >= THIRD_TRUST_S*SR or not text_speaks(self.rec_text, lang, sess.staff_lang)
              or asr_empty_reason()[:2] != ("no_speech", lang)):
            # A short blank still goes through _chunk_stuck. It must not
            # invalidate valid speech before a whole window can be checked.
            return False
        lv = self._quiet_level(pcm)
        return lv is not None and lv[0] >= lv[1] + RESCUE_MARGIN_DB

    def _voiced_level(self) -> float | None:
        ""
        try:
            if getattr(self, "_turn_blk_src", None) == "b":
                with self._alock:
                    frames, floor = list(self._aq), self.astats.noise_db
            else:
                frames, floor = list(self._pq), self.stats.noise_db
            return Channel._speech_med(frames, floor, getattr(self, "turn_cap", 0.0)
                                       or self.turn_start, getattr(self, "_tref", 0.0)
                                       or time.monotonic(), VOICED_FLOOR_DB)
        except Exception:
            return None

    def _text_proof(self, extra: str = "") -> bool:
        ""
        try:
            rec = (getattr(self, "rec_text", "") or "").strip()
            extra = (extra or "").strip()

            txt = rec if len(rec) >= len(extra) else extra
            if len(txt) < TEXT_PROOF_MIN:
                return False
            pl = lang_family(sess.staff_lang, sess.cust_lang)
            own, foreign = phrase_script_votes(txt, pl)
            return own >= TEXT_PROOF_MIN and own > foreign
        except Exception:
            return False

    def _pub_span(self) -> tuple | None:
        ""
        try:
            if getattr(self, "_aux_iv", None):
                return self._aux_iv
            t0 = float(getattr(self, "turn_cap", 0.0) or 0.0)
            if t0 <= 0.0:
                return None
            hi = int(getattr(self, "rec_blocks", 0) or 0)
            t1 = self._chunk_time(hi) if hi > 0 else None
            if t1 is None:
                t1 = float(getattr(self, "_tref", t0) or t0)
            if t1 <= t0:
                t1 = t0 + 512.0 / SR
            return (t0, t1)
        except Exception:
            return None

    def _chunk_time(self, hi: int) -> float | None:
        ""
        try:
            if self._cap_t0 <= 0.0 or hi <= 0:
                return None
            n = len(self.buf)
            if hi > n:
                return None

            bt = getattr(self, "_buf_t", None)
            if bt is not None and len(bt) == n:
                t = bt[hi - 1]
                if t is not None:
                    return float(t)
            return self._cap_t0 + (self._cap_seq - n + hi - 1) * 512.0 / SR
        except Exception:
            return None

    def _mic_say(self, win_s: float | None = None,
                 t1: float | None = None) -> str:
        ""
        if self.aux is None:
            return "второго микрофона нет"
        try:
            t_end = t1 if t1 else (getattr(self, "_tref", 0.0)
                                   or time.monotonic())
            if win_s is not None:
                t0 = t_end - max(float(win_s), 0.6)
            else:
                t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
            pn = float(self.stats.noise_db)
            an = float(self.astats.noise_db)
            p = Channel._speech_med(list(self._pq), self.stats.noise_db,
                                    t0, t_end)
            with self._alock:
                aq = list(self._aq)
            a = Channel._speech_med(aq, self.astats.noise_db, t0, t_end)
            pm = (f"шум {pn:.1f} дБ, кадра выше "
                  f"{AUX_SPEECH_DB:.0f} дБ нет" if p is None else
                  f"{p:.1f} дБ, {p - pn:.1f} над шумом {pn:.1f}")
            am = (f"шум {an:.1f} дБ, кадра выше "
                  f"{AUX_SPEECH_DB:.0f} дБ нет" if a is None else
                  f"{a:.1f} дБ, {a - an:.1f} над шумом {an:.1f}")
            return f"основной {pm}; второй {am}"
        except Exception:
            return "судить нечем"

    def _say_window(self, win_s: float | None = None) -> str:
        ""
        try:
            t_end = getattr(self, "_tref", 0.0) or time.monotonic()
            pn = float(self.stats.noise_db)
            p = Channel._speech_med(list(self._pq), self.stats.noise_db,
                                    t_end - max(float(win_s or 0.6), 0.6),
                                    t_end)
            return (f"{p - pn:.1f} дБ над шумом" if p is not None else
                    f"речи нет (шум {pn:.1f})")
        except Exception:
            return "судить нечем"

    def _pending_cardioid_end(self, hi, alternate, text, lang, prob):
        """An inconclusive quiet probe must not stop the active speaker's clock."""
        if (sess.mic_profile != "dual_cardioid" or not getattr(self, "_own", False)
                or self.hidden or self.vis_dead or not self.rec_text or not self.rec_blocks
                or not asr_on_card() or not Channel._turn_language_matches(self, self.rec_lang)
                or self._aux_owned or not isinstance(self.ac, PairEngine)
                or (self.brk_i is not None and self.brk_src != "pause")):
            return False
        elapsed = (hi - self.rec_blocks) * 512 / SR
        if not 0 < elapsed <= AC_SRC_HEAD_S or not self.ac.sync_reliable(self._tref - elapsed, self._tref):
            return False
        if self._cardioid_read is None:
            # An early pause probe includes mostly the silence being measured.
            # Give resumed speech one normal decode. Real silence still closes
            # on the VAD deadline, without extending it or accepting draft text.
            if (alternate or not self.live_probe
                    or not SENT_SPLIT_PAUSE_S <= self._tref - self.last_voice < SILENCE_END):
                return False
            needed = max(PIN_TEXT_TRUST, LANG_GATE)
            if elapsed > 2 * SILENCE_END:
                # The scheduled probe includes the VAD pause. Charge that part
                # only once for a clear same-language client continuation.
                # A silent/mixed probe or a staff voice keeps the tighter limit.
                if (not text or self.resolved != "client" or not sess.cust_lang
                        or elapsed - SENT_SPLIT_PAUSE_S > 2 * SILENCE_END):
                    return False
                needed = max(needed, .90)
            if not text:
                return asr_empty_reason()[0] == "no_speech"
        else:
            if self._cardioid_read != (self._turn_blk_src, self.rec_blocks, self.rec_lang):
                return False
            if not text:
                if elapsed <= SILENCE_END + LEADIN_S:
                    return True
                # A short, resumed sound can yield a blank while the peer
                # is still carrying speech. Keep this window unread for the
                # normal final. Do not extend or restart the hold timer.
                hold = getattr(self, "_hold_t0", 0.)
                return bool(alternate and hold > 0. and 0. <= self._tref - hold <= SILENCE_END
                            and hi == len(self.buf) and lang in (None, self.rec_lang)
                            and asr_empty_reason()[0] == "no_speech"
                            and Channel._peer_at_pause(self))
            if not alternate:
                return False
            needed = max(.90, LANG_GATE)
        return (lang == self.rec_lang and (prob or 0.) >= needed
                and text_lang_proof(text, lang) and not text_garbage(text))

    def _cardioid_pause_complete(self):
        """An old dangling preview from the other mic can join a bystander
        speaking after a full pause. Finalize all PCM only when both live
        inputs have gone quiet. A later same-speaker continuation may rejoin.
        """
        ac = getattr(self, "ac", None)
        if (not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or not self._own or self.hidden or self.vis_dead or self._aux_owned
                or not self.rec_text or not self.rec_lang or not sess.cust_lang
                or self._cardioid_read != (self._turn_blk_src, self.rec_blocks, self.rec_lang)
                or self.rec_lang not in (sess.staff_lang, sess.cust_lang)
                or min(self.rec_blocks, self.voiced_n)*512 < THIRD_TRUST_S*SR
                or not _resume_enabled() or not asr_on_card()):
            return False
        end = self._tref
        start = end - SILENCE_END
        if (start - max(self.last_voice, self.last_own) < RESUME_HOLD
                or not ac.sync_reliable(start, end)):
            return False
        with self._alock:
            inputs = ((list(self._pq), self.stats.noise_db),
                      (list(self._aq), self.astats.noise_db))
        step = 512 / SR
        for ring, noise in inputs:
            frames = [(t, db) for t, db in ring if start < t <= end]
            if (noise is None or noise <= -100.
                    or len(frames) < max(3, int(SILENCE_END/step) - 1)
                    or frames[0][0] - start > 2*step or end - frames[-1][0] > 2*step
                    or any(not 0 < b[0]-a[0] < 2*step for a, b in zip(frames, frames[1:]))
                    or not all(db <= noise + VOICED_FLOOR_DB for _, db in frames)):
                return False
        return True

    def _peer_at_pause(self):
        """The VAD sees the capture channel. Keep an already proven alternate
        input only while it still contains speech. Never mark a voice as owned."""
        # A pause mark can outlive the resumed words if there is no second
        # voice reference to compare. Require an actual read past that mark.
        if getattr(self, "brk_i", None) is not None and (
                self.brk_src != "pause" or self.rec_blocks <= self.brk_i):
            return False
        if (sess.mic_profile != "dual_cardioid" or self.buf_n >= MAX_TURN * SR
                or not self._own or not self.rec_text or self.hidden or self.vis_dead
                or self._cardioid_read != (self._turn_blk_src, self.rec_blocks, self.rec_lang)
                or not self._turn_language_matches(self.rec_lang) or not asr_on_card()
                or not isinstance(self.ac, PairEngine) or self._aux_owned):
            return False
        t = self._tref
        start = t - SILENCE_END
        if not self.ac.sync_reliable(start, t):
            return False
        with self._alock:
            frames, floor = ((list(self._aq),self.astats.noise_db) if self._turn_blk_src == "a"
                             else (list(self._pq),self.stats.noise_db))
        mid = (start+t)/2
        return all(Channel._speech_med(frames,floor,a,b,VOICED_FLOOR_DB) is not None
                   for a,b in ((start,mid),(mid,t)))

    def _cardioid_continues(self, selected, text, lang, prob):
        """Do not mark an established reply as foreign just because the
        unused cardioid input went quiet. This is never an onset or a vote."""
        if (sess.mic_profile != "dual_cardioid" or not self._own
                or not lang or lang != self.rec_lang or not text
                or not self.rec_text or self.hidden or self.vis_dead
                or getattr(self, "_cardioid_read", None) != (self._turn_blk_src, self.rec_blocks, lang)
                or (prob or 0.) < max(.90, LANG_GATE) or not text_lang_proof(text, lang)
                or not Channel._turn_language_matches(self, lang)):
            return False
        stats = self.astats if self._turn_blk_src == "a" else self.stats
        floor = float(stats.noise_db)
        return floor > -100. and _rms_db(selected) >= floor + self._quiet_margin()

    def _capture_peer_heard(self, win_s=None, t1=None) -> bool:
        """Only at the quiet gate, 'peer' is relative to the captured PCM."""
        return self._partner_hears(win_s, t1, reverse=getattr(self, "_turn_blk_src", None) == "b")

    def _partner_hears(self, win_s: float | None = None,
                       t1: float | None = None, *, reverse=False) -> bool:
        ""
        if self.aux is None or not self.shared or DUAL_PARTNER_DB <= 0.0:
            return False
        t_end = t1 if t1 else (getattr(self, "_tref", 0.0)
                               or time.monotonic())
        if win_s is not None:
            t0 = t_end - max(float(win_s), 0.6)
        else:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
            if not t0:
                return False
        try:
            with self._alock:
                aq = list(self._aq)

            a = Channel._speech_med(aq, self.astats.noise_db, t0, t_end,
                                    VOICED_FLOOR_DB)
            p = Channel._speech_med(list(self._pq), self.stats.noise_db,
                                    t0, t_end, VOICED_FLOOR_DB)
            pn = float(self.stats.noise_db)
            an = float(self.astats.noise_db)
            if reverse:
                p, a, pn, an = a, p, an, pn
            if a is None:
                return False
        except Exception:
            return False
        if p is None:

            return self._text_proof()
        return (a - an) >= (p - pn) + DUAL_PARTNER_DB

    def _main_wins(self, win_s: float | None = None,
                   t1: float | None = None) -> bool:
        ""
        if self.aux is None or not self.shared or DUAL_MAIN_DB <= 0.0:
            return False
        t_end = t1 if t1 else (getattr(self, "_tref", 0.0)
                               or time.monotonic())
        if win_s is not None:
            t0 = t_end - max(float(win_s), 0.6)
        else:
            t0 = getattr(self, "turn_cap", 0.0) or self.turn_start
            if not t0:
                return False
        try:
            p = Channel._speech_med(list(self._pq), self.stats.noise_db,
                                    t0, t_end, VOICED_FLOOR_DB)
            if p is None:
                return False
            with self._alock:
                aq = list(self._aq)

            a = Channel._speech_med(aq, self.astats.noise_db, t0, t_end,
                                    VOICED_FLOOR_DB)
            pn = float(self.stats.noise_db)
            an = float(self.astats.noise_db)
            if a is None:

                return True
        except Exception:
            return False
        return (p - pn) >= (a - an) + DUAL_MAIN_DB

    def _partner_ok(self, role: str | None,
                    win_s: float | None = None,
                    t1: float | None = None) -> bool:
        ""
        if role == "staff":
            return self._main_wins(win_s, t1)
        return (role is not None and self._partner_hears(win_s, t1))

    def _partner_voice_ok(self, role: str | None, sim: float | None, dur: float) -> bool:
        ""
        if role == "staff":

            info = getattr(self, "_sp_last_info", None) or {}
            mic = info.get("vp_input")
            if (mic in ("a", "b") and sess.voice["staff"].get("vp_input") == mic
                    and info.get("src") == "spans" and info.get("ok")
                    and min(dur, info.get("secs", 0.)) >= max(VIS_REJECT_S, CONFIRM_MIN_S)
                    and (sim is None or not math.isfinite(sim)
                         or sim < min(VOICE_CLUSTER_SIM, SPEAKER_THR - VIS_REJECT_MARGIN))):
                return False
        return self._partner_ok(role)

    def _partner_marks(self) -> None:
        ""
        if (getattr(self, "resolved", None)
                or getattr(self, "role", None)) == "staff":
            return
        if not getattr(self, "partner_backed", False):

            self.partner_backed = True
            dlg_log(f"partner mic backs ({self.utt_id}): второй микрофон "
                    f"слышит речь громче основного — тихий кусок читаем, "
                    f"фразу не рвём")
        self._mark_own(True)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    def _loud_floor(self) -> float | None:
        ""
        try:
            t1 = float(self.turn_start)
            med = Channel._speech_med(list(self._pq), self.stats.noise_db,
                                      t1 - LEVEL_WIN_S, t1)
        except Exception:
            med = None
        with _LVL_LOCK:
            bg = _STAFF_LVL["bg"]
        try:
            bg = float(bg) if bg is not None else None
        except (TypeError, ValueError):
            bg = None
        if med is None:
            return bg
        return max(med, bg) if bg is not None else med

    def _loud_over_bg(self):
        ""
        floor = self._loud_floor()
        if floor is None:
            return None
        try:
            t0, t1 = self.turn_start, time.monotonic()
            hot = sorted(db for t, db in self._pq if t0 <= t <= t1
                         and db > floor + LOUD_OVERRIDE_DB)
        except Exception:
            return None
        if len(hot) < 3:
            return None
        return hot[len(hot) // 2] - floor, len(hot) * 512.0 / SR

    def _loud_over_bg_ok(self, role: str | None = None) -> bool:
        ""
        if not getattr(self, "shared", False):
            return False
        if role == "staff":
            return False
        lv = self._loud_over_bg()
        if lv is None or lv[0] < LOUD_OVERRIDE_DB                 or lv[1] < LOUD_OVERRIDE_MIN_S:
            return False
        if not getattr(self, "loud_rescued", False):
            dlg_log(f"loud over bg ({self.utt_id}): речь громче фона на "
                    f"{lv[0]:.1f} dB, {lv[1]:.1f} с — у микрофона человек")
            self.loud_rescued = True
        return True

    @staticmethod
    def _speech_med(pairs, ndb: float, t0: float, t1: float,
                    over_db: float = AUX_SPEECH_DB) -> float | None:
        ""
        if ndb is None or ndb <= -100.0:
            return None
        xs = sorted(db for t, db in pairs if t0 <= t <= t1
                    and db > ndb + over_db)
        if len(xs) < 3:
            return None
        return xs[len(xs) // 2]

    def _balance(self, t0: float | None = None, t1: float | None = None,
                 update: bool = False, center: float | None = None,
                 center_n: int | None = None) -> tuple[str | None, float]:
        ""
        if self.aux is None:
            return None, 0.0
        if t0 is None:

            t0, t1 = getattr(self, "_aux_iv", None) or (
                getattr(self, "turn_cap", 0.0) or self.turn_start, time.monotonic())
        elif t1 is None:
            t1 = time.monotonic()
        try:

            # A hardware noise gate may supply digital zero between turns.
            # In that case require real level samples on BOTH inputs,
            # and use only this relative measurement for balance.
            def floor(db):
                return -55.0 if db is not None and db <= -100 else db
            p = Channel._speech_med(self._pq, floor(self.stats.noise_db), t0, t1,
                                    VOICED_FLOOR_DB)
            with self._alock:
                aq = list(self._aq)
            a = Channel._speech_med(aq, floor(self.astats.noise_db), t0, t1,
                                    VOICED_FLOOR_DB)
            if p is None or a is None:
                return None, 0.0
            dev = p - a
            bal = self._bal if center is None else float(center)
            bn = int(self._bal_n) if center_n is None else int(center_n)
            if bn == 0:
                verdict = (None, 0.0)
            else:
                r0, w0 = v2core.mic_balance_weight(dev - bal)

                if r0 == "staff":
                    r0 = self._role_for_input("a")
                elif r0 == "client":
                    r0 = self._role_for_input("b")
                verdict = (r0, w0)
            if update:
                self._bal = (dev if self._bal_n == 0
                             else self._bal + AUX_BAL_EMA * (dev - self._bal))
                self._bal_n += 1
            return verdict
        except Exception:
            return None, 0.0

    def _mic_hint(self, update: bool = False):
        ""
        mic = None if self.shared else self.role
        r, w = self._balance(update=update)
        prof = sess.mic_profile
        if prof == "dual_omni" and self.stereo is not None:
            r2, w2 = self.stereo.witness()
            if r2 is not None and (r is None or w2 >= w):
                r, w = r2, w2
        elif prof == "dual_cardioid" and r and w > 0.0:

            w = min(0.30, w * v2core.MIC_BAL_BOOST)
        return mic, ({r: w} if r and w > 0.0 else None)

    def _witness(self) -> tuple[str | None, float]:
        ""
        if self.aux is None:
            return None, 0.0
        prof = sess.mic_profile
        if prof == "dual_omni":
            return self.stereo.witness() if self.stereo is not None \
                else (None, 0.0)
        if prof != "dual_cardioid":
            return None, 0.0
        r, w = self._balance()
        return (r, w) if r is not None and w >= BAL_WITNESS_W else (None, 0.0)

    def _witness_backs(self, role: str | None) -> bool:
        ""
        r, _w = self._witness()
        return role is not None and r == role

    def _gate_soften(self, role: str) -> float:
        ""
        return BAL_GATE_SOFTEN if self._witness_backs(role) else 0.0

    def _rescue_soften(self) -> float:
        ""
        return RESCUE_GATE_SOFTEN if getattr(self, "quiet_rescued", False) else 0.0

    def _pinned(self) -> bool:
        ""
        return bool(getattr(asr, "pinned", False))

    def _auto_lock_ok(self, lang, prob, dur, text: str = "") -> bool:
        ""
        if not self._pinned():
            return True
        if prob < PIN_LOCK_P:
            return False
        return dur >= (MIN_FIRST_S if text_lang_proof(text, lang) >= 1.0
                       else PIN_LOCK_S)

    def _short_only_drop(self, lang, prob, dur, text: str = "") -> bool:
        ""
        if lang is None or prob < MIN_FIRST_CONF:
            return False

        if lang == sess.staff_lang and lang != sess.cust_lang:
            return False
        if confused(lang, sess.staff_lang) and prob < LANG_GATE:
            return False
        if self._pinned() and prob < PIN_LOCK_P:
            return False
        need = MIN_FIRST_S
        if self._pinned() and text_lang_proof(text, lang) < 1.0:
            need = max(need, PIN_LOCK_S)
        return dur < need

    def _aux_tag_entry(self, seg: dict, prov: str, verdict: str = ""):
        ""
        try:
            ev = self._side_evidence(getattr(self, "_aux_turn", None))
            if not ev["prov"]:
                base = (prov or "none").split("+")[0]
                ev["prov"] = "" if base == "none" else str(prov or "")
            with sess.lock:
                for e in reversed(list(sess.entries)):
                    if e.get("id") == self.utt_id:
                        e["src"] = "aux"
                        e["interval"] = (seg["t0"], seg["t1"])

                        e["side_prov"] = ev["prov"]
                        e["side_evidence"] = {
                            "side": ev["side"], "prov": ev["prov"],
                            "conf": ev["conf"], "turn": ev["turn"],
                            "t": (float(seg["t0"]), float(seg["t1"])),
                            "verdict": verdict or ""}
                        break
        except Exception:                              # noqa: BLE001
            pass

    def _forget_tiny_opening(self):
        held = getattr(sess, "tiny_opening", None)
        if held is not None and held.uid == getattr(self, "utt_id", None):
            with sess.lock:
                if sess.tiny_opening is held:
                    sess.tiny_opening = None

    def _retry_tiny_opening(self):
        """Called only by the audio owner between turns, never on the socket thread."""
        held = sess.tiny_opening
        if held is None or held.uid != self.utt_id:
            return
        if held.chosen is None and time.monotonic() < held.expires:
            return

        def current():
            return (held.epoch == sess.epoch and self._owner_live() and held.engine is asr
                    and held.rev + 1 == sess.lang_rev and held.chosen == sess.cust_lang
                    and sess.staff_lang == held.staff and sess.lang_mode == "manual"
                    and held.uid == self.utt_id and held.uid not in sess.dropped
                    and held.uid not in sess.final_ids and not self.speaking
                    and self.closed_id != held.uid and sess.dialog_state == "wait_client")

        with sess.lock:
            if held is not sess.tiny_opening:
                return
            sess.tiny_opening = None
            if not held.chosen or not current():
                return
            event = dict(type="first_retry", session=held.epoch, rev=sess.lang_rev)
            if time.monotonic() >= held.expires:
                hub.broadcast(dict(event, phase="repeat"))
                return
            # The same failed audio must not also be prepended to the next speaker.
            self._drop_tail = None
            hub.broadcast(dict(event, phase="reading"))
        try:
            # Run the usual fixed-pair detector, decoder, text and speaker gates.
            # Choosing a language cannot turn a staff greeting into a client turn.
            text, lang, p = self._asr_pin(held.pcm, held.chosen)
            with sess.lock:
                if not current() or not text or lang != held.chosen:
                    return
            text = strip_bubble_foreign(text, lang, (held.staff, held.chosen)).strip()
            if not text or text_garbage(text):
                return
            p = max(p, text_lang_proof(text, lang))
            if not _manual_opening(text, lang, p, held.dur):
                return
            before = self._tref
            try:
                self._tref = held.end
                self._tiny_assisted = True
                self.finish_utt(text, lang, p, "client", held.pcm, held.dur,
                                spans=self._sp_snap)
            finally:
                self._tref = before
        except Exception as exc:
            dlg_log(f"First utterance retry: {type(exc).__name__}")
        finally:
            with sess.lock:
                if (sess.active and held.epoch == sess.epoch and sess.lang_rev == held.rev + 1
                        and self._owner_live() and held.uid not in sess.dropped):
                    # final_ids is set by the translation worker, often later.
                    entry = getattr(self, "_last_entry", None)
                    shown = bool(entry and entry.get("id") == held.uid
                                 and entry.get("role") == "client" and not entry.get("rev_dead"))
                    hub.broadcast(dict(event, phase="done" if shown else "repeat"))

    def _offer_tiny_languages(self, rev, audio=None, dur=0.):
        # A decoder worker and the final dialog gate can reject the same turn.
        # Only offer that turn's choices, once, while its owner is still live.
        choices = getattr(self, "_tiny_choices", None)
        if choices is None or getattr(self, "_tiny_asked", False):
            return
        turn, revision, codes = choices
        with sess.lock:
            if (revision != rev or rev != sess.lang_rev or self.epoch != sess.epoch
                    or not sess.active or not self._owner_live() or sess.cust_lang
                    or sess.lang_mode != "auto" or self.utt_id != turn or turn in sess.dropped
                    or getattr(self, "_tiny_asked", False)):
                return
            self._tiny_asked = True
            sess.lang_suggestions = codes
            sess.tiny_opening = None
            if (audio is not None and MIN_FIRST_S * SR <= audio.size <= ASR_WHOLE_S * SR
                    and dur >= MIN_SPEECH and not self.speaking
                    and getattr(self, "_own", True) and not getattr(self, "_aux_owned", False)
                    and not getattr(self, "rec_blocks", 0) and not getattr(self, "_skip_spans", None)
                    and not getattr(self, "vis_dead", False) and self.closed_id != turn
                    and sess.dialog_state == "wait_client" and turn not in sess.final_ids):
                sess.tiny_opening = _TinyOpening(
                    turn, self.epoch, rev, sess.staff_lang, asr,
                    time.monotonic() + FIRST_RETRY_TTL, audio.copy(), dur,
                    self._tref, None)
            hub.broadcast({"type": "language_uncertain", "session": self.epoch,
                           "rev": rev, "suggestions": codes, "turn": turn})

    def _asr_pin(self, aud, forced, *, other_mic=None):
        ""
        if isinstance(asr, asr_tiny.TinyASR):
            engine = asr
            rev = sess.lang_rev
            voiced = getattr(self, "voiced_n", 0) * 512 / SR if other_mic is not None else 0.
            result = _asr_tr(aud, forced, getattr(self, "cap", None), other_mic=other_mic,
                             voiced_seconds=voiced)
            if engine is not asr or rev != sess.lang_rev:
                return "", None, 0.
            text, code, score = result
            invalid = bool(text and (text_lang_conflict(text, (code,), min_foreign=2)
                                     or text_garbage(text)))
            if (not sess.cust_lang and sess.lang_mode == "auto"
                    and len(aud) >= MIN_FIRST_S * SR and not getattr(self, "_tiny_asked", False)):
                codes = engine.suggestions()
                if invalid or (not text and engine.empty_reason()[0] in ("uncertain", "weak_text")):
                    self._tiny_choices = (self.utt_id, rev, codes)
                    final = other_mic is not None
                    self._offer_tiny_languages(rev, aud if final else None, voiced)
                elif text and code != sess.staff_lang and codes:
                    self._tiny_choices = (self.utt_id, rev, codes)
            if invalid:
                return "", None, 0.
            if other_mic is not None and text and engine.used_other_mic():
                if not self._owner_live() or self.utt_id in sess.dropped:
                    return "", None, 0.
                self._tiny_assisted = True
            return result
        det_ok = False

        if forced is None and self.shared and cpu_product_mode() \
                and not getattr(self, "rec_lang", None):

            side, prov = self._cpu_side_evidence(
                turn=getattr(self, "turn", 0))
            self._side_prov = prov
            # Pick one initial decode language. Do not change an established
            # pin, attribute a voice, or run a second inference on the CPU.
            moved = (side == "client" and prov == "pair" and sess.lang_mode == "manual"
                     and sess.cust_lang and sess.staff_lang and sess.cust_lang != sess.staff_lang
                     and not getattr(self, "_aux_owned", False)
                     and Channel._client_departure(self, getattr(self, "turn_cap", None),
                                                  getattr(self, "_tref", None)) == "rise")
            # In wait_client the only admissible manual opening is the
            # configured customer language. A raw level comparison on an
            # uncalibrated desk pair must not spend the first pass on staff.
            if ((side is None or (side == "staff" and prov in ("calib", "cold")))
                    and sess.mic_profile == "dual_omni" and sess.dialog_state == "wait_client"
                    and sess.lang_mode == "manual" and sess.cust_lang
                    and not getattr(self, "_aux_owned", False)):
                forced = sess.cust_lang
            elif (side == "staff" or moved) and sess.staff_lang:
                forced = sess.staff_lang
            elif side == "client" and sess.cust_lang:
                forced = sess.cust_lang
        if forced is None and self.shared:
            code = self._shared_lang(aud)
            if code is None:
                cand = self._shared_cands()
                # With only one learned position, a returning customer can
                # be spatially neutral. Try that language first, keeping
                # the normal second choice and all pin checks.
                if (len(cand) == 2 and cpu_product_mode() and sess.dialog_state == "open"
                        and sess.lang_mode == "manual" and sess.mic_profile == "dual_omni"
                        and not getattr(self, "_aux_owned", False)
                        and not getattr(self, "rec_lang", None)
                        and isinstance(getattr(self, "ac", None), PairEngine)
                        and self.ac.matches_client_position(getattr(self, "turn_cap", None),
                                                            getattr(self, "_tref", None))):
                    cand = [sess.cust_lang, sess.staff_lang]
                if cand:

                    for c in cand:
                        text, lang, prob = _asr_tr(aud, c, getattr(self, "cap", None))
                        if (text or "").strip():
                            if not self._pin_agrees(aud, c, prob):
                                dlg_log(f"shared lang ({self.utt_id}): пин {c} "
                                        f"дал {len(text)} знаков при conf "
                                        f"{prob:.2f}, детектор по этому аудио "
                                        f"его не поддерживает — текст выброшен")
                                continue

                            self._lang_hyp_src = True
                            dlg_log(f"shared lang ({self.utt_id}): детектор "
                                    f"слабый — речь прочитана в пине {c}")
                            return text, norm_lang(lang), prob
                    dlg_log(f"shared lang ({self.utt_id}): пусто в обоих "
                            f"языках ({'/'.join(cand)})")
                    return "", None, 0.0

            else:
                forced = code
                det_ok = True
                self._lang_hyp_src = False
        if forced is None and self.shared and len(aud) / SR >= 1.0:

            hint = hint_lang()

            if hint and hint != sess.staff_lang and not overloaded():
                th, lh, ph = _asr_tr(aud, hint, getattr(self, "cap", None))
                if (th or "").strip():
                    if self._pin_agrees(aud, hint, ph):
                        dlg_log(f"shared lang ({self.utt_id}): подсказка "
                                f"прошлого разговора — речь прочитана "
                                f"в пине {hint}")
                        return th, norm_lang(lh), ph
                    dlg_log(f"shared lang ({self.utt_id}): подсказка {hint} "
                            f"дала {len(th)} знаков при conf {ph:.2f}, "
                            f"детектор по этому аудио её не поддерживает "
                            f"— читаем как раньше")
        # The native call is the only step a confirmed probe may replace.
        # Run pin agreement, script checks and token observation every time.
        checked = getattr(self, "_cpu_probe", None)
        replay = None
        if checked and checked[2] == forced:
            self._cpu_probe = None
            if checked[:2] == (_cpu_probe_owner(self), self.utt_id):
                replay = checked[3]
        with replay.bind() if replay else nullcontext():
            r = _asr_tr(aud, forced, getattr(self, "cap", None))
        # Wide retries are for bootstrap only. In auto mode cust_lang is
        # still unset during the entire first turn. A blank in the middle
        # must not overwrite its pin or advance the cursor on background text.
        established = (forced and forced == getattr(self, "rec_lang", None)
                       and getattr(self, "rec_text", ""))
        if (not (r[0] or "").strip() and self.shared and not established
                and not self._shared_cands()
                and len(aud) / SR >= 1.0
                and not overloaded()):
            topk = getattr(asr, "detect_topk", None)
            if topk is not None and not cpu_product_mode():

                try:
                    cands = topk(aud, None, 3) or []
                except Exception:                   # noqa: BLE001
                    cands = []
                for c2, p2 in cands:
                    if c2 not in SUPPORTED or c2 == forced:
                        continue
                    t2, l2, pr2 = _asr_tr(aud, c2, getattr(self, "cap", None))
                    if (t2 or "").strip():
                        if p2 < DET_PIN_MIN or not self._pin_agrees(aud, c2, pr2):
                            dlg_log(f"shared lang ({self.utt_id}): кандидат "
                                    f"{c2} (det {p2:.2f}) дал текст при conf "
                                    f"{pr2:.2f} — детектор слабый, не берём")
                            continue
                        dlg_log(f"shared lang ({self.utt_id}): пин "
                                f"{forced or 'det'} молчит — речь прочитана "
                                f"в {c2} (det {p2:.2f})")
                        return t2, norm_lang(l2), pr2
        t, l, p = r
        if (t or "").strip() and not det_ok and not self._pin_agrees(aud, forced, p):

            dlg_log(f"pin text rejected ({self.utt_id}): {forced} дал "
                    f"{len(t)} знаков при conf {p:.2f}, детектор по этому "
                    f"аудио язык не подтверждает — показываем пусто")
            return "", None, 0.0
        return t, norm_lang(l), p

    def _shared_lang(self, aud) -> str | None:
        ""
        est = getattr(self, "rec_lang", None)
        if est:

            return est
        cand = self._shared_cands()
        code = self._det_lang(aud, cand or None)
        if code:
            return code
        if len(cand) == 1:
            return cand[0]

        return None

    def _shared_cands(self) -> list[str]:
        ""
        if not sess.cust_lang:
            return []
        cand = [c for c in dict.fromkeys((sess.staff_lang, sess.cust_lang)) if c]
        if len(cand) > 1 and sess.dialog_state == "wait_client":
            cand = ([c for c in cand if c != sess.staff_lang]
                    + [c for c in cand if c == sess.staff_lang])
        return cand

    def _det_lang(self, aud, allow: list[str] | None) -> str | None:
        ""
        det = getattr(asr, "detect", None)
        if det is None:
            return None
        if cpu_product_mode():

            return None
        try:
            code, p = det(aud, allow)
        except Exception:                         # noqa: BLE001
            return None
        if not code:
            return None
        if _DBG:
            dlg_log(f"dbg shared det ({self.utt_id}): {code} ({p:.2f})"
                    + ("" if p >= PIN_LOCK_P else " — слабый"))
        return code if p >= PIN_LOCK_P else None

    def _pin_agrees(self, aud, pin, prob) -> bool:
        ""
        if not pin:
            return True
        if prob >= PIN_TEXT_TRUST:
            return True
        if len(aud) < int(DET_MIN_S * SR):
            return True
        topk = getattr(asr, "detect_topk", None)
        if topk is None:
            return True
        if cpu_product_mode():

            return True
        try:
            cands = topk(aud, None, 5) or []
        except Exception:                     # noqa: BLE001
            return True
        for c, p in cands:
            if c == pin:
                return p >= DET_PIN_MIN
        return False

    def _lang_recheck(self, aud, cur: str | None) -> str | None:
        ""
        if not cur or not self.shared:
            return cur
        if not getattr(self, "_lang_hyp", False):
            return cur

        turn = getattr(self, "turn", None)
        if getattr(self, "_lang_recheck_done", False) \
                and getattr(self, "_lang_recheck_turn", None) == turn:
            return cur
        allow = list(dict.fromkeys(c for c in (sess.staff_lang,
                                                 sess.cust_lang) if c))
        if len(allow) < 2:

            return cur
        code = self._det_lang(aud, allow)

        self._lang_recheck_done = True
        self._lang_recheck_turn = turn
        if not code or code == cur or not self._col_of_lang(code):
            return cur
        dlg_log(f"cold lang ({self.utt_id}): гипотеза {cur} переоценена один "
                f"раз — свежее аудио этого канала уверенно читается в {code}")
        self.rec_lang = code
        self._lang_hyp = False
        return code

    def _empty_adopt(self, det36: str, cs0: float) -> None:
        ""
        if not getattr(self, "shared", False) or not det36:
            return
        est = getattr(self, "rec_lang", None)
        if not est or est == det36:
            return
        if not getattr(self, "_lang_hyp", False):
            return
        if (getattr(self, "live_text", "") or "").strip():
            return
        if not self._col_of_lang(det36):
            return
        turn = getattr(self, "turn", None)
        if getattr(self, "_adopt_turn", "x") == turn:
            return
        self._adopt_turn = turn
        dlg_log(f"empty lang ({self.utt_id}): пузырь без текста принят в "
                f"{det36} — детектор {cs0:.1f} с, гипотеза {est} снята")
        self.rec_lang = det36
        self._lang_hyp = False
        self._mark_own(True, "пустой пузырь говорит на языке детектора")

    def _forced_lang(self) -> str | None:
        ""
        if self.shared:
            est = getattr(self, "rec_lang", None)
            if est:
                return est
            if sess.cust_lang and sess.cust_lang == sess.staff_lang:
                return sess.staff_lang

            return None
        if self.role == "staff":
            return sess.staff_lang
        return sess.cust_lang

    def _col_of_lang(self, lang: str | None) -> str | None:
        ""
        if not lang or sess.staff_lang == sess.cust_lang:
            return None
        if lang == sess.staff_lang:
            return "staff"
        if lang == sess.cust_lang:
            return "client"
        return None

    def _lang_authority(self, role, lang, prob: float,
                        sims: dict) -> str | None:
        ""
        if role != "staff":
            return role
        cl = sess.cust_lang
        if not cl or cl == sess.staff_lang or lang != cl or prob < LANG_GATE:
            return role
        if confused(lang, sess.staff_lang):
            return role
        if self._staff_answered_guest(lang, prob, sims):
            return role
        return "client"

    def _staff_answered_guest(self, lang, prob: float, sims: dict) -> bool:
        ""
        if not (sess.cust_lang and lang and lang == sess.cust_lang
                and prob >= LANG_GATE):
            return False
        s = float(sims.get("staff", 0.0))
        if s < SPEAKER_THR:
            return False

        cs = sims.get("client")
        if cs is None:
            return False
        return cs < s - SPEAKER_NOT

    def _text_authority(self, chan, text: str) -> str:
        ""
        if chan not in ("staff", "client"):
            return chan
        cl, st = sess.cust_lang, sess.staff_lang
        if not cl or cl == st or not text:
            return chan
        ncl, nst = script_pair_votes(text, cl, st)
        sims = getattr(self, "last_sims", None) or {}
        if chan == "staff":
            if (not confused(cl, st) and ncl >= _MIN_FOREIGN and ncl > nst
                    and not self._staff_answered_guest(cl, 1.0, sims)):
                return "client"
            return chan

        if not confused(st, cl) and nst >= _MIN_FOREIGN and nst > ncl:
            return "staff"
        return chan

    def _letters_pick_column(self, text: str) -> str | None:
        ""
        cl, st = sess.cust_lang, sess.staff_lang
        if not cl or not st or not text or confused(cl, st):
            return None
        try:
            ncl, nst = script_pair_votes(text, cl, st)
        except Exception:
            return None
        if ncl >= _MIN_FOREIGN and ncl > nst:
            return "client"
        if nst >= _MIN_FOREIGN and nst > ncl:
            return "staff"
        return None

    def _live_chan(self, text: str) -> str | None:
        ""
        chan = self.resolved
        if chan is None:
            return chan
        auth = self._text_authority(chan, text)
        if (auth == "staff" and text
                and not _staff_source_ok(text, getattr(self, "rec_lang", None))):
            return "pending"
        if auth == chan:
            return chan
        self.resolved = auth
        ch = getattr(self, "diar_ch", None)
        if ch is not None and self.bus.bind.get(ch) == chan:
            self.bus.bind.pop(ch)
            dlg_log(f"diar ch{ch} released from {chan}: letters say {auth}")
        if not getattr(self, "auth73_shown", False):
            self.auth73_shown = True
            dlg_log(f"letter veto: {self.utt_id} {chan} -> {auth} "
                    f"({len(text or '')} знаков, приватность .166)")
        return auth

    def _resolve_role(self, lang: str | None) -> str:
        ""
        if self.shared:
            col = self._col_of_lang(lang)
            if col is not None:
                return col

            r, w = self._balance()
            if r is not None and w >= v2core.MIC_BAL_W:
                return r

            if self._main_wins():
                if _DBG:
                    dlg_log(f"dbg live role ({self.utt_id}): язык куска не "
                            f"различён, основной микрофон слышит речь "
                            f"громче второго — стаф")
                return "staff"
            return "client"
        return self.role

    @staticmethod
    def _detail_lag(primary, alternate):
        """Find one block offset supported throughout a final utterance."""
        if primary.size < 3*SR or primary.size != alternate.size or primary.size % 512:
            return None
        a,b = (10*np.log10(1.e-12 + np.mean(x.reshape(-1,512)**2,axis=1))
               for x in (primary,alternate))
        # A constant gain offset cancels in the correlation. Never stretch
        # PCM, join time ranges or apply this offset to speaker attribution.
        votes = []
        for x,y in zip(np.array_split(a,3),np.array_split(b,3)):
            u = x[2:-2] - x[2:-2].mean()
            v = np.lib.stride_tricks.sliding_window_view(y, len(u))
            v = v - v.mean(axis=1,keepdims=True)
            r = (v @ u) / (np.linalg.norm(u)*np.linalg.norm(v,axis=1)+1.e-9)
            best = int(np.argmax(r))
            if not r[best] >= .80 or r[best] - np.partition(r,-2)[-2] < .025:
                return None
            votes.append(best-2)
        return votes[0] if len(set(votes)) == 1 else None

    @staticmethod
    def _clearer_input(primary, alternate, *, speech_detail=False, coherent=None):
        """Compare aligned frames, not absolute USB levels. Return bias toward alternate."""
        if (primary.size != alternate.size or primary.size < SR or primary.size % 512
                or not np.isfinite(alternate).all() or np.max(np.abs(alternate)) >= .995):
            return 0.
        def levels(x):
            return 10 * np.log10(1.e-12 + np.mean(x.reshape(-1, 512)**2, axis=1))
        a, b = levels(primary), levels(alternate)
        if min(np.ptp(a), np.ptp(b)) < 10:
            return 0.
        # Reject unrelated conversations. Allow USB jitter up to two frames.
        links = []
        for lag in range(-2, 3):
            u, v = (a[lag:], b[:len(b)-lag]) if lag >= 0 else (a[:lag], b[-lag:])
            u, v = u - u.mean(), v - v.mean()
            links.append(float(u @ v) / (float(np.linalg.norm(u)*np.linalg.norm(v)) + 1e-9))
        if max(links) < .62:
            return 0.
        def bands(x, db):
            frames = x.reshape(-1, 512)
            spec = np.abs(np.fft.rfft(frames*np.hanning(512), axis=1))**2
            low = spec[:,8:39].sum(1)
            high = spec[:,51:109].sum(1)
            level = 10*np.log10(high+1e-12)
            # Ignore constant high-frequency background. Estimate contrast
            # against the quietest frames on this particular device.
            floor = np.median(level[db <= np.percentile(db, 15)])
            ratio = level - 10*np.log10(low+1e-12)
            active = db >= np.percentile(db, 60)
            detail = contrast = 0.
            if speech_detail and primary.size >= 3*SR:
                upper = 10 * np.log10(spec[:,109:165].sum(1) + 1e-12)
                detail = np.median(np.clip((upper - 10*np.log10(low+1e-12))[active], -60, -6))
                contrast = np.median(upper[active]) - np.median(upper[db <= np.percentile(db, 15)])
            return (np.median(np.clip(ratio[active], -55, -6)),
                    np.median(level[active])-floor, np.percentile(db,85)-np.percentile(db,15),
                    detail, contrast)
        pa, ca, da, ua, xa = bands(primary, a)
        pb, cb, db, ub, xb = bands(alternate, b)
        if cb < 10 or db < 9 or cb < ca - 15:
            return 0.
        score = pb - pa + .25*np.clip(cb-ca, -10, 10)
        # A speakerphone can suppress both the quiet floor and consonants.
        # Require modulation in both speech bands; static hiss is not detail.
        if (speech_detail and primary.size >= 3*SR and pb-pa >= 3
                and ub-ua >= 6 and min(cb, xb) >= 18 and xb >= xa-6
                and db >= da-6):
            score = max(score, min(2*(pb-pa), ub-ua))
        # Only a verified match across all thirds may use the upper band
        # when competing speech partly masks the middle band.
        if (coherent and speech_detail and pb-pa >= 2 and ub-ua >= 6
                and min(cb,xb) >= 20 and cb >= ca-2 and xb >= xa and db >= da-3):
            score = max(score,ub-ua)
        # On a noisy mic, steady hiss can appear to be speech detail.
        # Prefer a large active/quiet contrast in both consonant bands
        # only for matching envelopes, including the beginning and end.
        if (coherent is not None and speech_detail and primary.size >= 3*SR and xa < 6 and db >= da
                and min(cb,xb) >= 20 and min(cb-ca,xb-xa) >= 15):
            for u,v in zip(np.array_split(a,3),np.array_split(b,3)):
                u,v = u-u.mean(),v-v.mean()
                if float(u @ v) < .70*(np.linalg.norm(u)*np.linalg.norm(v)+1e-9):
                    break
            else:
                score = max(score,6.)
        return float(score)

    @staticmethod
    def _same_cardioid_audio(primary, alternate, *, dense=False):
        """Corroborate a large SNR advantage despite differing room envelopes.

        Bound work independently of turn duration. A common delay must explain
        both halves of the window. Never use the delay sign to infer identity.
        """
        if primary.size != alternate.size or primary.size < SR or primary.size % 512:
            return False
        if not np.isfinite(alternate).all() or np.max(np.abs(alternate)) >= .995:
            return False
        # At a large SNR difference a sparse grid may sample the room
        # between syllables. Cover a full CPU chunk before rejecting the
        # better recording. Keep all level, delay and coherence thresholds.
        count = min(192 if dense else 48, 2 * (primary.size // 1024))
        idx = np.linspace(0, primary.size // 512 - 1, count, dtype=int)
        a, b = (x.reshape(-1, 512)[idx] for x in (primary, alternate))
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        # A shared low-level component alone is insufficient. When the
        # prospective input is loud, the inter-mic gain must remain fairly
        # stable. This rejects another voice near that mic without assuming
        # that the two microphones have the same sensitivity.
        ratio = np.log((na + 1e-8) / (nb + 1e-8))
        active = nb >= np.median(nb)
        if (np.ptp(nb) < 1e-5 or np.percentile(nb, 85) < 2 * np.percentile(nb, 15)
                or np.std(ratio) < .03 or np.std(ratio[active]) * (20 / np.log(10)) > 4.5):
            return False
        a /= np.maximum(na[:, None], 1e-6)
        b /= np.maximum(nb[:, None], 1e-6)
        cross = np.fft.rfft(a, 1024) * np.fft.rfft(b, 1024).conj()
        # Do not amplify the quietest frames to a full vote. Use relative
        # energy on both inputs and cap the weight ratio at four. Require
        # consistent delay and agreement in each half as before.
        support = np.minimum(na / max(np.median(na), 1e-6), nb / max(np.median(nb), 1e-6))
        weights = np.clip(support, .25, 1.).reshape(2, -1)
        halves = np.fft.irfft(np.sum(cross.reshape(2, count//2, -1) * weights[:,:,None], axis=1)
                              / weights.sum(axis=1, keepdims=True))
        avg = halves.mean(0)
        delay = int(np.argmax(np.abs(avg)))
        if not (min(delay, 1024-delay) <= .012 * SR and abs(avg[delay]) >= .25
                and np.min(halves[:, delay] * np.sign(avg[delay])) >= .18):
            return False
        # A short frame can match a neighbouring pitch period even with a
        # whole callback missing. Cross-check the lag on a longer central
        # slice using GCC-PHAT. Never use the sign as a speaker cue.
        width = min(primary.size, 48 * 512)
        start = (primary.size - width) // 2
        end = start + width
        nfft = 1 << (width - 1).bit_length()
        # Average adjacent samples and zero pad to at least twice that length.
        x, y = (v[start:end:2] + v[start+1:end:2] for v in (primary, alternate))
        spectrum = np.fft.rfft(x, nfft) * np.fft.rfft(y, nfft).conj()
        corr = np.fft.irfft(spectrum / (np.abs(spectrum) + 1e-8))
        peak = int(np.argmax(np.abs(corr)))
        return 2 * min(peak, nfft - peak) <= .012 * SR

    def _tiny_aligned(self, side):
        """Copy a single contiguous peer interval without holding the lock during inference."""
        stamps = self._buf_t
        n = len(stamps)
        if self.buf_pre >= n or n * 512 > ASR_WHOLE_S * SR:
            return None
        source = stamps[self.buf_pre:]
        step = 512 / SR
        if (any(t is None or not math.isfinite(t) for t in source)
                or any(abs(y-x-step) > .004 for x,y in zip(source, source[1:]))):
            return None
        end = float(source[-1])
        begin = end - n * step
        with self._alock:
            ring = tuple(self._ppcm if side == "a" else self._apcm)
        if len(ring) < n:
            return None
        i = min(range(n-1, len(ring)), key=lambda j: abs(ring[j][1]-end))
        rows = ring[i-n+1:i+1]
        if (not abs(rows[0][1]-begin-step) <= .022
                or any(not abs(r[1]-t) <= .018 for r,t in zip(rows[self.buf_pre:], source))
                or any(r[2].size != 512 for r in rows)
                or any(y[0] != x[0]+1 or not abs(y[1]-x[1]-step) <= .004
                       for x,y in zip(rows, rows[1:]))):
            return None
        other = np.concatenate([r[2] for r in rows])
        if not 0. < np.max(np.abs(other)) < .995:
            return None
        return other

    def _tiny_handoff(self, turn):
        """Split only a verified change from the peer microphone to the current input."""
        ac = self.ac
        if (not isinstance(ac, PairEngine) or not self._buf_t or not self._buf_t[-1]
                or self.turn_cap is None or self.buf_n != len(self._buf_t) * 512
                or self.buf_n > ASR_WHOLE_S * SR or self.quiet_rescued
                or ac.profile != sess.mic_profile or self._turn_blk_src not in ("a", "b")):
            return False
        window = ac.last_window_t()
        if window == turn.side_window:
            return False
        turn.side_window = window
        end = self._buf_t[-1]
        start = max(self.turn_cap, end-7.5)
        at = ac.handoff_transition(start, end)
        if (at is not None and at - self.turn_cap >= 2.5
                and (turn.probed_at is None or at - turn.probed_at > 2.)
                and (turn.change_at is None or at - turn.change_at > 2.)):
            turn.change_at = at
        at = turn.change_at
        if at is None or not 2.5 <= end-at <= 4.:
            return False
        sides = ac.handoff_sides(self.turn_cap, at, end)
        if not sides or sides[1] != self._turn_blk_src:
            return False
        # Bound the extra inference cost to one attempt per transition.
        turn.probed_at, turn.change_at = at, None
        old, new = (self._role_for_input(k) for k in sides)
        if (old == new or (self._cpu_caption_role and self._cpu_caption_role != old)
                or (sess.dialog_state != "open" and old != "client")):
            return False
        previous = self._tiny_aligned(sides[0])
        if previous is None:
            return False
        current = _turn_pcm(self.buf)
        cut = min(range(self.buf_pre, len(self._buf_t)), key=lambda i: abs(self._buf_t[i]-at)) + 1
        edges = ac.handoff_edges(previous, current, cut)
        if edges is None:
            return False
        stop, begin = edges
        lang = turn.pair[int(old == "client")]
        reply = turn.pair[int(new == "client")]
        # Two positions are only a trigger. Both speech intervals need
        # independent, strong language evidence from the respective inputs.
        code, score = turn.engine.detect(current[cut*512:], turn.pair)
        if code != reply or not .70 <= score <= 1.:
            return False
        code, score = turn.engine.detect(current[:cut*512], turn.pair)
        if code and code != lang and score >= .60:
            return False
        head = previous[:stop*512]
        code, score = turn.engine.detect(head, turn.pair)
        if code != lang or not asr_tiny.AUTO_MIN <= score <= 1.:
            return False
        text, code, score = self._asr_pin(head, lang)
        if (not text or code != lang or not asr_tiny.AUTO_MIN <= score <= 1.
                or turn.engine is not asr or turn.key != _HybridTurn.identity(self)
                or not self._cpu_caption_ready()):
            return False
        self._split_voice_buffer(begin, first=(text, code, score, self._buf_t[stop-1]))
        return True

    def _tiny_other_mic(self, pcm, pair, code, confidence):
        """Read the matching final interval only. Never reuse an auxiliary or partial turn."""
        if (not self.shared or self.aux is None or not self._own or self._aux_owned
                or not cpu_product_mode() or sess.mic_profile not in AC_DUAL_PROFS or self.ac is None
                or pair != (sess.staff_lang, sess.cust_lang)
                or not self._owner_live() or self.utt_id in sess.dropped
                or self.rec_blocks or self.quiet_rescued or self._cpu_restored
                or self._skip_spans or not 1.5 * SR <= pcm.size <= ASR_WHOLE_S * SR):
            return None
        opening = sess.dialog_state == "wait_client"
        if not pair[1]:
            if not opening or sess.lang_mode != "auto" or code is not None:
                return None
        elif opening and (sess.lang_mode != "manual" or confidence >= .35):
            return None
        src = self._turn_blk_src
        stamps = self._buf_t
        n = len(stamps)
        if src not in ("a", "b") or n * 512 != pcm.size or self.buf_pre >= n:
            return None
        end = stamps[-1]
        if end is None or not math.isfinite(end) or stamps[self.buf_pre] is None:
            return None
        begin = end - pcm.size / SR
        start = max(self.turn_cap or begin, stamps[self.buf_pre] - 512 / SR, begin)
        stop = min(end, begin + asr_tiny.LID_SAMPLES / SR)
        horizon, stale = self._src_horizon(self.ac, end)
        if stale or not self._coord_ready(horizon):
            return None
        verify_tail = not opening and pcm.size >= asr_tiny.LID_SAMPLES + asr_tiny.LID_CONTEXT
        side = self.ac.language_side(start, stop, end, opening=opening, verify_tail=verify_tail)
        if not side or side == src:
            return None
        role = "client" if opening else self.ac.role_for_side(side)
        if role not in ("staff", "client"):
            return None
        target = pair[0 if role == "staff" else 1]
        if not opening and code == target and confidence >= asr_tiny.PAIR_MIN:
            return None
        other = self._tiny_aligned(side)
        if other is None or np.array_equal(pcm, other):
            return None
        return asr_tiny.MicEvidence(target, other, opening, verify_tail)

    def _asr_input(self, pcm, hi, *, speech_detail=False, reply=False):
        """One complete source per ASR call. No writes to capture or speaker state."""
        profile = getattr(sess, "mic_profile", None)
        if reply and (profile != "dual_cardioid" or not cpu_product_mode()):
            return pcm
        limit = ASR_WHOLE_S if speech_detail and profile == "dual_omni" else LEVEL_WIN_S
        if (not getattr(self, "shared", False) or getattr(self, "aux", None) is None
                or profile not in AC_DUAL_PROFS
                or not SR <= pcm.size <= limit * SR or pcm.size % 512
                or getattr(self, "_aux_owned", False)):
            return pcm
        stamps = getattr(self, "_buf_t", None)
        if not stamps or hi > len(stamps) or hi < 1 or stamps[hi-1] is None:
            return pcm
        end = float(stamps[hi-1])
        side = getattr(self, "_turn_blk_src", None)
        if side not in ("a", "b") or not getattr(self, "_own", True):
            return pcm
        horizon, stale = Channel._src_horizon(self, getattr(self, "ac", None), end)
        if stale or not self._coord_ready(horizon):
            return pcm
        if profile == "dual_cardioid":
            # The active route may still be the previous talker's close mic.
            # Require independent SNR evidence and matching speech envelopes.
            try:
                quality = self._src_quality(self.ac, end - pcm.size/SR, end)
                current = quality.get(side)
                candidate = quality.get("b" if side == "a" else "a")
            except Exception:
                return pcm
            if not candidate or candidate[2] or candidate[1] < AC_SRC_MIN_FR:
                return pcm
            gain = candidate[0] - (current[0] if current else 0.)
            if reply and (not current or current[2] or current[1] < AC_SRC_MIN_FR
                          or gain < max(8., AC_SRC_GAIN_DB)):
                return pcm
            # A near tie on quiet, correlated tracks may still hide a large
            # difference in intelligibility. Never use it to move the capture
            # owner or as evidence of the role.
            if gain < AC_SRC_GAIN_DB and not (
                    current and not current[2] and gain > 1.
                    and pcm.size >= 1.5 * SR and _rms_db(pcm) < -32.):
                return pcm
        ring = self._apcm if side == "a" else self._ppcm
        n = pcm.size // 512
        with self._alock:
            items = list(ring)
        if len(items) < n:
            return pcm
        i = min(range(n-1, len(items)), key=lambda j: abs(items[j][1]-end))
        rows = items[i-n+1:i+1]
        final_pair = speech_detail and profile == "dual_omni" and pcm.size >= 3*SR
        settling = False
        live = getattr(self, "_live_clock", False)
        if live or reply:
            if final_pair:
                # Pre-roll may be unstamped. A hole inside the recorded
                # part of either capture invalidates a paired read.
                first = max(hi-n, int(getattr(self, "buf_pre", 0)))
                source = stamps[first:hi]
                if (not source or any(t is None for t in source)
                        or any(abs(y-x-512/SR) > .004 for x,y in zip(source,source[1:]))):
                    return pcm
            if (abs(rows[-1][1] - end) > .018
                    or any(abs(y[1]-x[1]-512/SR) > .004 for x,y in zip(rows, rows[1:]))
                    or not self.ac.sync_reliable(end - pcm.size/SR, end)):
                return pcm
            start_error = abs(rows[0][1] - end + (n-1)*512/SR)
            settling = start_error > .022
            if settling and (not final_pair or start_error > .082):
                return pcm
        if (abs(rows[-1][1]-end) > .065 or
                abs(rows[0][1] - end + (n-1)*512/SR) > .10 or
                any(y[0]!=x[0]+1 or not 0 <= y[1]-x[1] <= .11
                    for x,y in zip(rows, rows[1:]))):
            return pcm
        if any(r[2].size != 512 for r in rows):
            return pcm
        other = np.concatenate([r[2] for r in rows])
        if reply:
            # This is a new speaker after a confirmed change of position.
            # A reply need not match the background on the outgoing mic.
            return other if np.isfinite(other).all() and np.max(np.abs(other)) < .995 else pcm
        lag = Channel._detail_lag(pcm,other) if final_pair else None
        if settling and lag != 0:
            return pcm
        if lag:
            # Limit an acoustic correction to two continuous capture blocks.
            j = i+lag
            if j < n-1 or j >= len(items):
                return pcm
            span = items[min(i,j)-n+1:max(i,j)+1]
            if (any(r[2].size != 512 for r in span)
                    or any(y[0] != x[0]+1 or abs(y[1]-x[1]-512/SR) > .004
                           for x,y in zip(span,span[1:]))
                    or (live and not self.ac.sync_reliable(span[0][1]-512/SR,span[-1][1]))):
                return pcm
            other = np.concatenate([r[2] for r in items[j-n+1:j+1]])
        score = Channel._clearer_input(pcm, other, speech_detail=speech_detail,
                                       coherent=(lag is not None) if final_pair else None)
        if profile == "dual_cardioid" and gain < AC_SRC_GAIN_DB:
            if not Channel._same_cardioid_audio(pcm, other):
                return pcm
            def contrast(x):
                db = 10 * np.log10(np.mean(x.reshape(-1, 512)**2, axis=1) + 1e-12)
                return float(np.ptp(np.percentile(db, [85, 15])))
            if contrast(other) >= contrast(pcm) + 2.:
                return other
        if _DBG:
            dlg_log(f"asr clarity ({self.utt_id}): {side} {n} blocks delta={score:.1f}")
        if score >= (1.0 if profile == "dual_cardioid" else 6.0):
            return other
        if profile == "dual_cardioid" and current and not current[2]:
            # The entry threshold is deliberately stronger than the hold
            # threshold. Only an accepted read touching this span can carry
            # over. Recheck sync, SNR and shared speech on the new PCM.
            rec = getattr(self, "rec_blocks", 0)
            lang = getattr(self, "rec_lang", None)
            keep = (rec > 0 and hi-n <= rec <= hi and lang
                    and getattr(self, "_cardioid_read", None) == (side, rec, lang))
            strong = gain >= max(8., AC_SRC_GAIN_DB)
            if ((keep or strong)
                    and Channel._same_cardioid_audio(pcm, other, dense=strong and cpu_product_mode())):
                return other
        return pcm

    def _continuous_retry(self, pcm):
        """Read the same physical input once across a restored quiet turn."""
        if not getattr(self, "_cpu_restored", 0):
            return pcm
        stamps = getattr(self, "_buf_t", ())
        side = getattr(self, "_turn_blk_src", None)
        if not stamps or not stamps[-1] or side not in ("a", "b"):
            return pcm
        dt = 512 / SR
        first = next((i for i,t in enumerate(stamps) if t is not None), None)
        if first is None or first > LEADIN_BLOCKS:
            return pcm
        lo, hi = stamps[first] - first*dt, stamps[-1]
        if not 0 < hi-lo <= AUX_SEG_MAX_S - dt:
            return pcm
        current = getattr(self, "_claim_rid", None)
        # A handed-off microphone may start in the middle of the first word.
        # Restore at most the normal lead-in, stopping at any earlier claim.
        edge = max(lo-LEADIN_BLOCKS*dt, hi-AUX_SEG_MAX_S+dt)
        for claim in getattr(self, "_claims", ()):
            a,b,_,rid = self._claim_row(claim)
            if rid != current:
                if min(hi,b) - max(lo,a) > dt:
                    return pcm
                if b <= lo:
                    edge = max(edge,b+dt)
        with self._alock:
            ring = self._apcm if side == "b" else self._ppcm
            rows = [r for r in ring if min(lo,edge)-.004 <= r[1] <= hi+dt/2]
        if (not rows or rows[0][1]-lo > dt/2 or abs(rows[-1][1]-hi) > .004
                or any(r[2].size != 512 for r in rows)
                or any(y[0] != x[0]+1 or abs(y[1]-x[1]-dt) > .004
                       for x,y in zip(rows, rows[1:]))):
            return pcm
        return np.concatenate([r[2] for r in rows])

    def _whole_input(self, pcm, nb):
        """Select only contiguous paired capture for the optional whole read."""
        restored = int(getattr(self, "_cpu_restored", 0))
        pre = int(getattr(self, "buf_pre", 0))
        omni = getattr(sess, "mic_profile", None) == "dual_omni"
        if not omni:
            return Channel._asr_input(self,pcm,nb,speech_detail=True)
        # A recovered empty turn can precede the current one with a pause.
        # Matching the combined length against the other ring shifts the
        # opening by that pause. Preserve recovery in the ordinary decoder.
        if restored and not (0 < restored <= pre <= nb and pre-restored <= LEADIN_BLOCKS
                             and (nb-restored)*512 >= 3*SR):
            return pcm
        segment = pcm[restored*512:] if restored else pcm
        chosen = Channel._asr_input(self,segment,nb,speech_detail=True)
        if chosen is segment:
            return pcm
        # Limit trimming to quiet pre-roll before the first VAD block.
        # Never remove the first audible block or shorten the captured tail.
        if pre-restored >= 2 and chosen.size >= 3*SR:
            power = np.mean(chosen.reshape(-1,512)**2,axis=1)
            quiet = min(1.e-5, float(np.percentile(power,90))*.001)
            onset = np.flatnonzero(power[:min(pre-restored,LEADIN_BLOCKS)] >= quiet)
            if onset.size and onset[0] > 1:
                chosen = chosen[(int(onset[0])-1)*512:]
        return chosen

    def _feed_preview(self):
        if not isinstance(asr, NemotronASR):
            return
        turn = getattr(self, "_hybrid", None)
        # A shared stream replaces repeated full reads. A past diarization
        # stall alone must not force it back to those expensive reads for 25s.
        busy = overloaded()
        if busy and getattr(asr, "preview_shared", False):
            q = getattr(self, "q", None)
            busy = turn is None and q is not None and q.qsize() > PARTIAL_MAX_Q
        if (not self.shared or self.vis_dead or not self.vis
                or not self.rec_lang or not self.rec_text or not self.rec_blocks
                or getattr(self, "_aux_owned", False) or busy):
            _end_preview(self)
            return
        if self.brk_i is not None:
            if turn is not None and not turn.hold_pause(self):
                _end_preview(self)
                if Channel._hybrid_resume_check(self, turn):
                    # No ownership or split decision here. The capture loop
                    # still requires speech and an available queue slot.
                    self.last_partial = 0.
            return
        if turn is None:
            if time.monotonic() < getattr(asr, "preview_cooldown", 0.):
                return
            if getattr(self, "_preview_tried", None) == self.utt_id:
                return
            bnd = self._chunk_bounds()
            if not bnd or len(self.buf) - bnd[0] < 10:
                return
            self._preview_tried = self.utt_id
            lo = 0 if (getattr(asr, "_preview_session", None) is not None
                       or getattr(asr, "preview_shared", False)) else bnd[0]
            turn = self._hybrid = _HybridTurn(self, asr, lo)
        try:
            if turn.advance(self):
                return
        except Exception as exc:
            dlg_log(f"hybrid fallback: {type(exc).__name__}")
        _end_preview(self)

    def _preview_partial(self, turn, aud, show, draft):
        # Language and source checks can outlast the concurrent GPU job. Don't
        # discard the stream because its previous snapshot was still too short.
        queued = turn.pending is not None
        if queued:
            if (turn.pause is not None or getattr(self, "brk_i", None) is not None
                    or not turn.continuous(self) or not turn._take_pending()):
                return False
        if not turn.result[0]:
            # Preserve the in-flight allowance even if the worker just completed blank.
            return queued or turn.seconds < 2.5
        result = turn.candidate(self, aud)
        if result is _HybridTurn.IN_FLIGHT:
            return None
        if not result:
            return False
        text, lang, prob = result
        if self._third_watch(lang, prob, text) or self.stop_evt.is_set():
            return True
        disp = strip_latin_intruders(text, (sess.staff_lang, sess.cust_lang))
        if not show or not disp or not self.vis or self.vis_dead:
            return True
        if WAIT_QUIET_STAFF and sess.dialog_state == "wait_client" and text_script_only(
                disp, sess.staff_lang):
            return True
        if getattr(self, "_partial_sig", None) != (disp, lang):
            self._partial_sig = (disp, lang)
            hub.broadcast({"type": "partial", "chan": self._live_chan(disp),
                           "id": self.utt_id, "text": disp,
                           "lang": lang, "lang_prob": prob})
            self.shown = True
        stable = turn.result[2]
        if (draft and stable and stable != turn.last_draft and turn.result[0].startswith(stable)
                and not text_garbage(stable) and text_lang_proof(stable, lang)):
            turn.last_draft = stable
            if turn.lo or len(stable) >= len(turn.base):
                self.maybe_draft(_merge_chunk(turn.base, stable) if turn.lo else stable, lang)
        return True

    def _cpu_caption_ready(self):
        """Display eligibility only. Never let a prefix vote on the final turn."""
        tiny = isinstance(asr, asr_tiny.TinyASR)
        return (cpu_product_mode() and getattr(self, "speaking", False)
                and self.shared and self.aux is not None and self.diar is None
                and self._own and not self._aux_owned
                and (tiny or not self.vis) and not self.vis_dead and not self.hidden
                and (tiny or not self._cpu_caption_role) and not self._cpu_restored
                and not self._skip_spans and self.brk_i is None
                and not (self.rec_lang or self.rec_text or self.rec_blocks)
                and (tiny or (sess.lang_mode == "manual" and sess.cust_lang)) and sess.staff_lang
                and sess.cust_lang != sess.staff_lang and self._owner_live()
                and self.utt_id not in sess.dropped)

    def _cpu_publish_caption(self, key, side, text, lang, prob):
        # Don't call _show: vis, shown, rec_* and live_text influence cuts,
        # language recovery and the empty-final fallback. This is UI only.
        prob = float(prob or 0.)
        tiny = isinstance(asr, asr_tiny.TinyASR)
        expected = key[1] if side == "staff" else key[2]
        if tiny and side == "client" and not expected and lang in tiny_languages.PACK and lang != key[1]:
            expected = lang
        if (not self._cpu_caption_ready()
                or key != (self.utt_id, sess.staff_lang, sess.cust_lang)
                or side not in ("staff", "client")
                or (side == "staff" and sess.dialog_state != "open")
                or lang != expected
                or (tiny and self._cpu_caption_role and self._cpu_caption_role != side)
                or not text or not (.20 if tiny else PIN_TEXT_TRUST) <= prob <= 1.
                or text_garbage(text)):
            return
        disp = strip_latin_intruders(text, (key[1], key[2] or lang))
        if tiny and disp == self._cpu_caption_text:
            return
        if (not text_lang_proof(disp, lang) or self._text_authority(side, disp) != side
                or (side == "staff" and not _staff_source_ok(disp, lang))):
            return
        first = not self._cpu_caption_role
        self._cpu_caption_role = side
        if tiny or getattr(asr, "cpu_hybrid", False):
            self._cpu_caption_text = disp
        tag = dict(chan=side, id=self.utt_id, session=self.epoch)
        if first:
            hub.broadcast(dict(type="listen", **tag, on=True))
        if tiny:
            tag["revision"] = True
        hub.broadcast(dict(type="partial", **tag, text=disp, lang=lang, lang_prob=prob))

    def _cpu_caption(self, side, *, warm=False):
        """At most one optional short CPU read. No draft MT or second model."""
        if (getattr(self, "_cpu_caption_attempt", False)
                or self.buf_n >= min(5.5, CM_CHUNK_S) * SR
                or not Channel._cpu_caption_ready(self)):
            return False
        if warm:
            self._cpu_warm_checked = True
        else:
            self._cpu_caption_attempt = True
        # On a one/two-worker ASR the prefix alone can cost its full audio
        # duration. Reuse real opening checks and normal chunks there.
        if 0 < getattr(asr, "threads", 0) < 3:
            return False
        now = time.monotonic()
        pressure = getattr(asr, "cpu_pressure", None)
        if getattr(asr, "cpu_hybrid", False) and pressure is not None and pressure.busy(now):
            return False
        # The general 25 s overload flag also covers one blocking full
        # decode in an 800 ms window. After catching up, only recent lag
        # or an actual backlog should suppress this cheap UI read.
        lag = overloaded() and (now - _sat_t < 3. or self._q_age_max >= AC_SRC_HEAD_S)
        if (lag or mt_busy.is_set() or not mtq.empty()
                or (self.q is not None and self.q.qsize())
                or now < getattr(self, "_cpu_caption_after", 0.)
                or self._part_itv >= CPU_PARTIAL_MAX or now - self._tref > .3
                or (sess.dialog_state == "wait_client" and self._pair_side_witness()[0] == "staff")):
            if (getattr(asr, "cpu_hybrid", False) and sess.dialog_state == "open"
                    and now >= getattr(self, "_cpu_caption_after", 0.)
                    and (lag or mt_busy.is_set() or not mtq.empty())):
                self._cpu_deferred_side = side
            return False
        # Include 128 ms of pre-roll. One short prefix even if a side
        # became reliable later. Leave the entire utterance for the final.
        lo = max(0, self.buf_pre - 4)
        hi = min(len(self.buf), lo + int(1.8 * SR / 512))
        if sum(self._buf_v[lo:hi]) * 512 < .85 * SR:
            return False
        pcm = _turn_pcm(self.buf, lo, hi)
        if self._is_quiet(pcm):
            return False
        key = (self.utt_id, sess.staff_lang, sess.cust_lang)
        pin = key[1] if side == "staff" else key[2]
        try:
            aud = self._asr_input(pcm, hi)
            # Quiet short windows can decode as silence even with clear VAD.
            # Only raise the ASR copy, after the noise and microphone checks.
            db = _rms_db(aud)
            if db < -32.:
                peak = float(np.max(np.abs(aud)))
                if peak <= 0. or not math.isfinite(peak):
                    return False
                gain = min(4., 10 ** ((-26. - db) / 20.), .96 / peak)
                if gain > 1.:
                    aud = aud * gain
            # A direct, unmodified prefix can start a stream instead of
            # spending a second CPU pass on this UI-only caption. The normal
            # read still owns every sample, role decision and language pin.
            if (getattr(asr, "cpu_hybrid", False) and aud is pcm
                    and not (pressure is not None and pressure.limit)
                    and getattr(asr, "threads", 0) >= 5
                    and getattr(asr, "cpu_opening_stream", True)
                    and not getattr(self, "_cpu_stream_attempt", False)
                    and now >= getattr(asr, "cpu_preview_after", 0.)
                    and self.buf_n <= 3.84 * SR):
                self._cpu_stream_attempt = self._cpu_caption_attempt = True
                self._cpu_stream = CpuStream(asr, _HybridTurn.identity(self), pin, side, 0, "")
                self._cpu_stream.warming = warm
                self._cpu_caption_after = now + 5.
                return True
            if warm:
                return False
            text, lang, prob = self._asr_pin(aud, pin)
        except Exception as exc:
            # A preview failure must not reach _step's whole-turn drop.
            self._cpu_caption_after = time.monotonic() + CM_OVERLOAD_COOL
            dlg_log(f"cpu preview skipped ({self.utt_id}): {type(exc).__name__}")
            return True
        end = time.monotonic()
        # Limit optional work across turns. Slow CPUs back off for longer.
        elapsed = end - now
        backoff = CM_OVERLOAD_COOL if elapsed > .8 else 0.
        self._cpu_caption_after = end + max(9 * elapsed, backoff)
        if backoff and getattr(asr, "cpu_hybrid", False):
            asr.cpu_preview_after = end + backoff
        Channel._cpu_publish_caption(self, key, side, text, lang, prob)
        return True

    def _cpu_opening_probe(self):
        """Test a provisional side on fresh PCM, without consuming any audio."""
        n = len(self.buf)
        restored = getattr(self, "_cpu_restored", 0)
        if (self.rec_lang or self.rec_text or self.rec_blocks
                or getattr(self, "_cpu_rejected_pin", None)
                or getattr(self, "_skip_spans", None)
                or not sess.cust_lang or not sess.staff_lang or sess.cust_lang == sess.staff_lang
                or getattr(self, "aux", None) is None or getattr(self, "_aux_owned", False)
                or getattr(self, "brk_i", None) is not None
                or getattr(self, "_opening_attempt", None) == self.utt_id
                or (self.q is not None and self.q.qsize() > 2)
                or not 2.4 * SR <= (n - restored) * 512 <= 9 * SR):
            return False
        if getattr(self, "_opening_check", None) == (self.utt_id, n // 16):
            return False
        self._opening_check = self.utt_id, n // 16
        side, source = self._cpu_side_evidence(turn=self.turn)
        if side not in ("staff", "client"):
            return False
        self._opening_attempt = self.utt_id
        # A short, quiet sample can be blank even in the right language.
        # Keep direct pair/stereo evidence on the normal full-context path.
        if source in ("pair", "stereo"):
            return Channel._cpu_caption(self, side)
        key = (self.utt_id, sess.staff_lang, sess.cust_lang)
        pin = key[1] if side == "staff" else key[2]
        # At 16 kHz, 90 blocks of 512 samples cap the probe at 2.88 s.
        # The regular read owns the recovery cursor and all committed text.
        lo = max(restored, n - 90)
        aud = Channel._asr_input(self, _turn_pcm(self.buf, lo, n), n)
        started = time.monotonic()
        text, lang, prob = self._asr_pin(aud, pin)
        ended = time.monotonic()
        if self.stop_evt.is_set() or key != (self.utt_id, sess.staff_lang, sess.cust_lang):
            return True
        reason, rejected, _ = asr_empty_reason()
        if (text and lang == pin and not text_garbage(text)
                and text_lang_proof(text, lang) and float(prob or 0.) >= .90):
            self._cpu_opening = (*key, lang, aud.size)
            # Reuse this existing check only when it includes the onset.
            if (getattr(self, "speaking", False) and lo <= self.buf_pre
                    and not self._is_quiet(aud)):
                Channel._cpu_publish_caption(self, key, side, text, lang, prob)
        elif (not text and rejected == pin
              and reason in ("no_speech", "script_veto", "conf_low")):
            self._cpu_rejected_pin = (*key, pin, aud.size)
        if _DBG:
            dlg_log(f"cpu opening ({self.utt_id}): {pin} {source} {aud.size/SR:.2f}s "
                    f"accepted={bool(self._cpu_opening)} rejected={bool(self._cpu_rejected_pin)} "
                    f"cost={ended-started:.2f}s")
        return True

    def do_partial(self, now):
        if getattr(getattr(self, "_hybrid", None), "pause", None) is not None:
            return
        if asr is None or asr.lock.locked() or self.buf_n < MIN_SPEECH * SR:
            return
        if self.vis_dead:
            return
        if sess.dialog_state == "wait_client" and self.role == "staff" \
                and not self.shared and self.diar is None:
            return

        cpu = asr.device not in ("cuda", "vulkan")
        live = (not cpu) or self._cpu_live()
        if isinstance(asr, asr_tiny.TinyASR):
            return  # TinyPreview owns partials independently of the MT queue.
        if cpu and cpu_product_mode() and self.shared and CM_ON and not CM_LIVE:
            # A pair cannot close on a short breath. Preview only active
            # speech, leaving the actual chunk boundaries and MT unchanged.
            if getattr(self, "live_probe", False) and getattr(self, "aux", None) is not None:
                return
            if (not live and sess.dialog_state == "wait_client"
                    and getattr(self, "voiced_n", 0) * 512 >= max(MIN_FIRST_S, 1.65) * SR
                    and Channel._cpu_caption(self, "client")):
                return
            if (getattr(self, "voiced_n", 0) * 512 >= 2.4 * SR
                    and getattr(self, "buf", None) and sess.dialog_state == "open"
                    and Channel._cpu_opening_probe(self)):
                return
            if not live:
                return
            # Do not let decode speed decide where the first language pin
            # lands. Until both positions are known, the next CPU chunk needs
            # one paired window of lookahead for an interrupted reply.
            pair = (sess.mic_profile == "dual_omni" and sess.lang_mode == "manual"
                    and getattr(self, "aux", None) is not None
                    and isinstance(getattr(self, "ac", None), PairEngine)
                    and not getattr(self, "_aux_owned", False))
            pair_opening = pair and len(self.ac._centers()) < 2
            if (pair and self.rec_blocks and self.rec_text and self._own
                    and self.rec_lang in (sess.staff_lang, sess.cust_lang)
                    and not self._skip_spans and self.buf_n < MAX_TURN * SR):
                # Count new speech from the last committed cursor. Otherwise
                # fast CPUs repeatedly read 1–2 s fragments of the same turn.
                # Keep the validated handoff and every final on their own clock.
                target = (ASR_CHUNK_S + self.ac.win_s if pair_opening
                          else min(ASR_CHUNK_S, CM_CHUNK_S))
                if ((len(self.buf)-self.rec_blocks)*512 < target*SR
                        and (pair_opening or not getattr(self, "_cpu_return", None))):
                    return
            if (self.rec_lang and self.rec_lang == sess.staff_lang
                    and self.rec_blocks and len(self.buf)-self.rec_blocks >= int(ASR_CHUNK_S*SR/512)
                    and getattr(self, "_cpu_recovery_at", None) != self.rec_blocks):
                # A long reply can fill the next chunk before a pause. Verify
                # the handoff before a rejected pin marks the entire turn foreign.
                if Channel._rotate_manual_suffix(self, final=False) is not None:
                    return
            if not self.rec_lang and not self.rec_text:
                # After calibration batch only under load. Shorter turns
                # always go through the normal final at the end of speech.
                if (sess.mic_profile == "dual_omni" and sess.lang_mode == "manual"
                        and getattr(self, "aux", None) is not None and self.buf_n < ASR_CHUNK_S * SR
                        and (sess.dialog_state == "wait_client" or pair_opening
                             or getattr(self, "_part_itv", 0.) >= CPU_PARTIAL_MAX
                             or getattr(self, "_q_age_max", 0.) >= AC_SRC_HEAD_S)):
                    return
                prior = getattr(self, "_cpu_probe_cursor", None)
                if (prior and prior[0] == self.utt_id
                        and 0 <= self.voiced_n - prior[1] < int(1.5 * SR / 512)):
                    return
                self._cpu_probe_cursor = self.utt_id, self.voiced_n

        stream = live and (not relief(show=True) or CM_LIVE

                           or cpu_product_mode())
        draft_stream = live and (not relief() or CM_LIVE)

        pre_quiet = getattr(self, "_quiet", 0.0)
        pre_free = self.q is None or self.q.empty()
        if cpu and not (live or self._need_lang(now)):

            return

        bnd = self._chunk_bounds() if live else None
        turn = getattr(self, "_hybrid", None)
        if live and turn is not None:
            # Keep language checks current even though the rollback cursor is frozen.
            bnd = max(turn.lo, len(self.buf) - int(ASR_CHUNK_S * SR / 512)), len(self.buf)
        if bnd is None and live:
            return
        if bnd is None:
            lo = hi = len(self.buf)
            aud = self._window()[-int(SPEAKER_WIN_S * SR):]
        else:
            lo, hi = bnd
            aud = _turn_pcm(self.buf, lo, hi)
        # The quiet threshold belongs to the capture device, not the ASR copy.
        capture_aud = aud
        if bnd is not None:
            aud = Channel._asr_input(self, aud, hi)
            # A pause probe from the quieter channel can otherwise use up the
            # next live slot before the selected microphone has finished a word.
            if (getattr(self, "live_probe", False) and getattr(self, "_cardioid_read", None)
                    and aud is capture_aud and self._is_quiet(aud)
                    and Channel._pending_cardioid_end(self, hi, False, "", None, 0.)):
                return

        det36 = None
        detected_window = None
        recovery_head = None
        if live and getattr(self, "shared", False) and hi > lo and not self.vis_dead:
            est0 = getattr(self, "rec_lang", None)
            cs0 = (hi - lo) * 512 / SR
            if est0 and cs0 >= THIRD_TRUST_S:
                cands = self._shared_cands() or None
                detected_window = det36 = self._det_lang(aud, cands)
                if (turn is not None and det36 == est0 and not cands and aud is capture_aud
                        and Channel._hybrid_opening_break(self, turn, lo, hi)):
                    return
                if (det36 != est0 and aud is capture_aud
                        and getattr(sess, "mic_profile", None) == "dual_cardioid"):
                    prior = Channel._cardioid_continuation(self, lo, hi, est0, cands)
                    if prior is not None:
                        aud = prior
                        detected_window = det36 = est0

                hn = round(DET_HEAD_S * SR)  # aud is flat PCM, indexed in samples
                if det36 and det36 != est0 and 0 < hn < len(aud):
                    if Channel._pair_language_break(self,lo,hi,est0,det36,cands):
                        return
                    head = aud[:hn]
                    search_lo = lo
                    if (getattr(sess, "mic_profile", None) == "dual_cardioid"
                            and aud is capture_aud):
                        # The winner for a mixed chunk may be the weaker mic
                        # at its beginning. Re-evaluate that interval alone.
                        blocks = (hn+511)//512
                        window = aud[:blocks*512]
                        selected = Channel._asr_input(self, window, lo+blocks)
                        head = selected[:hn]
                        if selected is window:
                            head,search_lo = Channel._cardioid_head(self,lo,blocks,est0,head)
                            if search_lo == lo:
                                head = Channel._cardioid_retry_head(
                                    self, lo, hi, est0, det36, cands, head)
                    if self._det_lang(head, cands) == est0:
                        if Channel._cardioid_handoff(self, search_lo, hi, est0, det36, cands):
                            return
                        if turn is None and not cands:
                            recovery_head = Channel._hybrid_recovery_head(
                                self, lo, hi, capture_aud, aud, est0, det36)
                            if recovery_head:
                                capture_aud, aud, hi = recovery_head
                                detected_window = est0
                        dlg_log(f"shared lang ({self.utt_id}): начало куска "
                                f"({hn / SR:.1f} с) говорит в {est0} — "
                                f"переворот по середине куска ({cs0:.1f} с) "
                                f"отклонён")
                        det36 = est0
                    elif lo == 0 and Channel._handoff_tail_matches(self, aud, hn, est0, det36, cands):
                        # Do not close an empty continuation on stale head
                        # evidence. The usual ASR pin and voice tests still run.
                        det36 = est0
                if det36 and det36 != est0:

                    self._mark_own(False, f"детектор {cs0:.1f} с читает в "
                                          f"{det36}, пузырь стоит в {est0}")
                    if self._speaker_change(
                            lo, det36,
                            f"аудио блоков {lo}-{hi} детектор читает в "
                            f"{det36} ({cs0:.1f} с), пузырь стоит в {est0}",
                            hard=True):
                        return

                    self._empty_adopt(det36, cs0)
        replacement = peer_started = None
        if turn is not None:
            if (live and aud is capture_aud and self.vis and not self.vis_dead
                    and turn.key == turn.identity(self)):
                status = self._preview_partial(turn, aud, stream, draft_stream)
                if status is None:
                    return  # try the completed job on the next eligible block
                if status:
                    self.last_partial = time.monotonic()
                    return
            _end_preview(self)
            if live and not cpu and aud is not capture_aud:
                peer_started = time.monotonic()
                peer_read = Channel._hybrid_staff_read(self, turn, lo, hi, aud, detected_window)
                if peer_read:
                    capture_aud, aud, replacement = peer_read
                    lo, hi = 0, aud.size // 512
            if not replacement:
                return self.do_partial(now)
        if (cpu and cpu_product_mode() and self.shared and getattr(self, "rec_lang", None)
                and sess.mic_profile == "dual_omni" and getattr(self, "aux", None) is not None
                and Channel._manual_middle(self, lo, hi, aud)):
            return
        self._aud_blocks = hi
        t0 = peer_started or time.monotonic()
        other_pin = early_end = late_onset = None
        try:
            if replacement:
                text, lang, prob = replacement
            else:
                forced = self._forced_lang()
                other_pin = Channel._cpu_retry_lang(self, forced, aud.size) if cpu and not lo else None
                evidence = _cpu_evidence(self, aud, lo) if cpu else None
                owner = (_cpu_probe_owner(self) if cpu and aud is capture_aud and lo < hi
                         and (sess.mic_profile == "dual_omni"
                              or (sess.mic_profile == "dual_cardioid" and lo > 0 and live
                                  and self.rec_blocks and hi == len(self.buf))) else None)
                if evidence or owner:
                    with capture_asr_tokens(True) as observed:
                        read = self._asr_pin(aud, other_pin or forced)
                    edit = _cpu_hybrid_choice(evidence, read, observed, aud.size) if evidence else None
                    text, lang, prob = edit or read
                    if owner and not edit and text and PIN_TEXT_TRUST <= (prob or 0.) <= 1.:
                        if sess.mic_profile == "dual_omni":
                            edge = spoken_end(observed, lo, hi)
                            if edge is not None:
                                early_end = (owner, self.utt_id, hi, lang, edge)
                        elif lang == self.rec_lang:
                            span = spoken_span(observed, lo, hi)
                            if span and span[0] > self.rec_blocks:
                                late_onset = (owner, self.utt_id, span[0])
                else:
                    text, lang, prob = self._asr_pin(aud, other_pin or forced)
        finally:

            self.last_partial = time.monotonic()
        self._pace(time.monotonic() - t0, gpu=not cpu)

        if text and getattr(self, "t_first_text", None) is None:
            self.t_first_text = time.monotonic()
        if _DBG:
            dlg_log(f"dbg asr ({self.utt_id}): кусок {(hi - lo) * 512 / SR:.1f}s "
                    f"блоков {lo}-{hi}/{len(self.buf)} "
                    f"за {time.monotonic() - t0:.2f}s live={int(live)} "
                    f"→ {len(text or '')} знаков (приватность .166)")
        if self.stop_evt.is_set():
            return
        lang = norm_lang(lang)

        chunk_s = (hi - lo) * 512 / SR
        plang = (sess.staff_lang, sess.cust_lang)
        cown, cforeign = phrase_script_votes(text, plang)
        own = cown >= _MIN_FOREIGN and cown > cforeign
        lang_ok = own or chunk_s >= THIRD_TRUST_S
        est = getattr(self, "rec_lang", None)
        lang_use = lang if (lang_ok or not est) else est
        if live and lang and est and lang != est:
            dlg_log(f"chunk lang drift ({self.utt_id}): {est} → {lang}/"
                    f"{prob or 0:.2f} на {chunk_s:.1f}s: {len(text)} зн. "
                    f"{'' if lang_ok else '(не доверяем)'} "
                    f"(приватность .166)")
        other_script = live and not self.vis_dead and chunk_is_other_language(text, est, lang)
        # A hidden third-language fragment is still provisional. Allow its
        # replacement when the first usable result arrives on the channel.
        established = (other_script and getattr(self, "shared", False)
                       and not getattr(self, "hidden", False)
                       and bool(getattr(self, "rec_text", "")))
        if established and chunk_s < THIRD_TRUST_S:
            # Leave the cursor in place until the next window has enough audio.
            return
        if not established:
            self.last_lang, self.last_prob = lang_use, float(prob or 0.0)
        if text_garbage(text):

            if not self.garbage_seen:
                self.garbage_seen = True
                dlg_log(f"asr garbage hidden ({self.utt_id}): {len(text)} знаков  (приватность .166)")
                hub.broadcast({"type": "hide", "id": self.utt_id})
            if live and hi > lo:
                self._chunk_stuck(lo, hi)
            return
        cw = (hi - lo) * 512 / SR
        ct = self._chunk_time(hi)
        quiet_capture = self._is_quiet(capture_aud)
        if (quiet_capture and live and aud is capture_aud
                and Channel._quiet_client_read(self, capture_aud, text, lang, prob, detected_window)):
            quiet_capture = False
        if (quiet_capture and live and aud is not capture_aud
                and Channel._cardioid_continues(self, aud, text, lang, prob)):
            quiet_capture = False
        if (quiet_capture and live
                and (getattr(self, "_cardioid_read", None) or getattr(self, "live_probe", False))
                and Channel._pending_cardioid_end(self, hi, aud is not capture_aud, text, lang, prob)):
            # No new text or ownership from a weak window. Keep the cursor
            # still so the final can select and verify the aligned channel.
            return
        if quiet_capture and Channel._capture_peer_heard(self, cw, ct):

            self._partner_marks()
        elif quiet_capture:

            self._mark_own(False, "далёкий фоновый разговор"
                           + ("" if self.aux is None else
                              f" ({self._mic_say(cw, ct)})"))
            if live and hi > lo:
                self._chunk_stuck(lo, hi)
            return
        # The old pin can catch a background voice even while the other
        # party is speaking. Require a sustained physical handoff before
        # the first old-language word, plus a verified reply on its own PCM.
        if (late_onset and not quiet_capture and late_onset[:2] == (_cpu_probe_owner(self), self.utt_id)
                and Channel._cpu_cardioid_boundary(self, lo, hi, onset=late_onset[2])):
            return
        if live and not (text or "").strip() and hi > lo:

            _ec, rejected_lang, _ = asr_empty_reason()
            if (cpu and cpu_product_mode() and self.shared and not est and not other_pin
                    and sess.mic_profile == "dual_omni" and sess.lang_mode == "manual"
                    and sess.dialog_state == "wait_client" and sess.cust_lang
                    and sess.cust_lang != sess.staff_lang and rejected_lang == sess.cust_lang
                    and _ec in ("conf_low", "script_veto", "no_speech")
                    and not lo and not self.rec_text and chunk_s >= ASR_CHUNK_S - 512/SR):
                # A staff-language probe cannot open a manual client turn.
                # Keep the original prefix for the final pass at the real pause.
                return
            if (cpu and cpu_product_mode() and self.shared and not est and not other_pin
                    and lo == 0 and not self.rec_text and chunk_s >= 2.
                    and (_ec in ("conf_low", "script_veto")
                         or (_ec == "no_speech" and self.voiced_n * 512 >= 2 * SR))
                    and sess.staff_lang and sess.cust_lang and sess.staff_lang != sess.cust_lang
                    and getattr(self, "_side_prov", "none") != "none"):
                self._cpu_rejected_pin = (self.utt_id, sess.staff_lang, sess.cust_lang,
                                          rejected_lang, aud.size)
                # Keep the rejected opening unread. Advancing the stuck
                # cursor here would force another recovery of the same PCM.
                return
            if _ec in ("script_veto", "conf_low", "no_lang", "engine"):
                self._log_empty_final("live", (lo, hi), chunk_s,
                                      chunk_s, est, self.last_prob, est,
                                      getattr(self, "_own", None),
                                      getattr(self, "turn", 0))

                if not (_ec == "conf_low" and getattr(self, "aux", None) is not None
                        and chunk_s < ASR_CHUNK_S and not self.rec_text):
                    self._stuck_win = (lo, hi)
                    self._stuck_hits = STUCK_ATTEMPTS
                self._chunk_stuck(lo, hi)
                return
            # A single RNNT blank can be caused by the input boundary even
            # during continuous speech. A matching LID may defer a negative
            # verdict once. It cannot confirm identity or reset any voice gate.
            aux = getattr(self, "aux", None)
            same_language = bool(est and det36 == est and _ec == "no_speech")
            if (not cpu and same_language and detected_window and detected_window != est
                    and Channel._hybrid_pause_break(self, lo, hi, est, detected_window)):
                return
            if (not cpu and getattr(self, "live_probe", False) and _ec == "no_speech"
                    and sess.mic_profile == "dual_omni" and self.shared and self.rec_text
                    and sess.cust_lang and est and est in (sess.staff_lang, sess.cust_lang)
                    and not getattr(self, "_hybrid", None) and hi == len(self.buf)
                    and (hi-lo)*512 >= DET_HEAD_S*SR and getattr(asr, "hybrid_enabled", False)
                    and self._quiet >= SENT_SPLIT_PAUSE_S > 0 and self.rec_blocks < hi):
                self._hybrid_silent_edge = (Channel._hybrid_mark(self), lo, hi)
            if (cpu and _ec == "no_speech" and sess.mic_profile == "dual_cardioid"
                    and self.rec_text and self.rec_blocks
                    and Channel._cpu_cardioid_boundary(self, lo, hi)):
                return
            defer_blank = False
            if (same_language and detected_window == est
                    and aux is None and sess.mic_profile == "single"
                    and getattr(self, "_own", False) and self.rec_text and self.rec_blocks
                    and chunk_s >= THIRD_TRUST_S
                    and sess.cust_lang and sess.cust_lang != sess.staff_lang
                    and ((self.resolved == "client" and est == sess.cust_lang)
                         or (self.resolved == "staff" and est == sess.staff_lang))
                    and getattr(self, "_blank_at_cursor", None) != self.rec_blocks):
                self._blank_at_cursor = self.rec_blocks
                defer_blank = True
            if (est and (self.rec_text or "") and chunk_s >= THIRD_TRUST_S
                    and not defer_blank and not (aux is not None and same_language)):

                self._mark_own(False, f"окно {chunk_s:.1f} с молчит в пине "
                                      f"{est}, текст пузыря уже есть "
                                      f"(cause={_ec or 'none'})")
            self._chunk_stuck(lo, hi)
            if not cpu and getattr(self, "_hybrid_mixed", None) is not None:
                Channel._hybrid_blank(self, lo, hi, _ec)
            return
        if other_script and chunk_s >= THIRD_TRUST_S:

            self._mark_own(False, f"кусок {chunk_s:.1f} с написан в {lang}, "
                                  f"пузырь стоит в {est}")

            cvotes = script_pair_votes(text, est, lang)
            if self._speaker_change(
                    lo, lang,
                    f"кусок блоков {lo}-{hi} написан в {lang} "
                    f"({cvotes[1]} букв против {cvotes[0]} в {est})") or established:
                # A refused split does not authorize a merge into the old turn.
                return

        disp = text
        if text:
            if live:
                rt = "" if replacement else getattr(self, "rec_text", "")
                merged = _merge_chunk(rt, text) if text.strip() else rt

                _sp = getattr(self, "split_prev", None)
                if _sp and text.strip() and \
                        time.monotonic() - _sp[2] <= TAIL_MERGE_GAP_S:
                    _cov = _seam_cover(rt, text)
                    if _cov is not None:
                        merged = _cov

                town, tforeign = phrase_script_votes(merged, plang)
                if town >= _MIN_FOREIGN and town > tforeign:
                    merged = strip_bubble_foreign(merged, lang_use or est, plang)
                # Keep the last real overlap, without retaining another transcript.
                self._hybrid_join = None
                if (rt and not cpu and getattr(asr, "hybrid_enabled", False)
                        and sess.mic_profile == "dual_omni" and merged.startswith(rt)
                        and lo < self.rec_blocks < hi and self.rec_blocks-lo >= 10):
                    self._hybrid_join = (self.utt_id, hi, len(rt), lo, self.rec_blocks)
                self.rec_text = merged
                self.rec_blocks = hi
                if cpu:
                    self._cpu_spoken_end = early_end
                if recovery_head and merged and text.strip() and lang == est:
                    # The other language is already buffered. Recheck at the
                    # next eligible block, still respecting VAD and queue load.
                    self.last_partial = 0.
                if lang and (lang_ok or not est):
                    if not est:
                        self._lang_hyp = bool(getattr(self, "_lang_hyp_src", False))
                    elif detected_window == lang:
                        self._lang_hyp = False
                    self.rec_lang = lang
                if (not cpu and est and lang == est == det36 and detected_window
                        and detected_window != est and sess.cust_lang
                        and {est, detected_window} == {sess.staff_lang, sess.cust_lang}
                        and sess.mic_profile == "dual_omni" and self.shared
                        and getattr(self, "_preview_tried", None) == self.utt_id
                        and (getattr(asr, "_preview_session", None) is not None
                             or getattr(asr, "preview_shared", False))):
                    self._hybrid_mixed = Channel._hybrid_mark(self)
                # A preview, a detector pass or an empty decode cannot pin a mic.
                self._cardioid_read = (
                    (self._turn_blk_src, hi, lang)
                    if aud is not capture_aud and merged and lang and lang == self.rec_lang
                    and getattr(sess, "mic_profile", None) == "dual_cardioid" else None)
                self.live_text = merged

                tref = getattr(self, "_tref", now)
                self._stage_mark("partial1", tref)
                if merged != getattr(self, "_partial_txt", ""):
                    self._stable_t = tref
                self._partial_txt = merged
                text = merged
                disp = strip_latin_intruders(text, plang)

                if own or (lang_use and lang_use == est):
                    self._mark_own(True)

            if SENT_SPLIT and self.brk_i is None and not self.vis_dead and live:
                ci = _last_sentence_end(self.live_text, SENT_PUNCT)
                vs = self.voiced_n * 512 / SR
                rec = int(getattr(self, "rec_blocks", 0))
                cool = now - getattr(self, "last_split", 0.0)

                rest_blk = len(self.buf) - rec
                silent_rest = rest_blk <= 4 or self._is_quiet(
                    _turn_pcm(self.buf, max(0, rec)))
                if ci is not None and not self.live_text[ci + 1:].strip() and pre_free:
                    if _DBG:

                        _ost = max(0.0, self._sentence_cool() - cool)
                        dlg_log(f"dbg close ({self.utt_id}): пауза {pre_quiet:.2f}s "
                                f"rec {rec}/{len(self.buf)} остаток "
                                f"{'тишина' if silent_rest else 'речь'} речь {vs:.1f}s "
                                f"остывание {_ost:.2f}s/{self._sentence_cool():.2f}s")

                    close_pause = SENT_SPLIT_PAUSE_S
                    if self.shared and getattr(self, "aux", None) is not None:
                        close_pause = max(close_pause, SILENCE_END)
                    if pre_quiet >= close_pause and silent_rest \
                            and vs >= VIS_EMB_MIN + 0.5 \
                            and cool >= self._sentence_cool():
                        self.last_split = now
                        dlg_log(f"bubble close on thought end ({self.utt_id}): "
                                f"{vs:.1f}s речи {len(self.live_text)} знаков, "
                                f"пауза {pre_quiet:.2f}s — звук весь прочитан")
                        self._pause_end = self.utt_id
                        self.do_final()
                        return
        if self._third_watch(lang, float(prob or 0.0), text):
            return
        if self.diar is not None:

            if WAIT_QUIET_STAFF and text \
                    and sess.dialog_state == "wait_client" \
                    and text_script_only(disp, sess.staff_lang):

                return
            prob = max(float(prob or 0.0), text_lang_proof(disp, lang_use))
            if self._gate(lang_use, prob):
                self._show()
            chan = self._live_chan(disp) or "pending"
            if text and stream:
                hub.broadcast({"type": "partial", "chan": chan,
                               "id": self.utt_id, "text": disp,
                               "lang": lang_use, "lang_prob": prob})
                self.shown = True
            if live and not cpu_product_mode():
                self.maybe_segment()

            if draft_stream:
                self.maybe_draft(disp, lang_use)
            return
        if not self.vis:
            self.resolved = self._resolve_role(lang_use)
            self.last_role = self.resolved
            if text and stream:

                self.pend = {"text": disp, "lang": lang_use, "lang_prob": prob}
            if self._gate(lang_use, prob):
                self._show()
            return
        if not stream or not text:
            return

        _sig = (disp, lang_use)
        if getattr(self, "_partial_sig", None) != _sig:
            self._partial_sig = _sig
            hub.broadcast({"type": "partial", "chan": self._live_chan(disp),
                           "id": self.utt_id, "text": disp,
                           "lang": lang_use, "lang_prob": prob})
        self.shown = True
        if not cpu_product_mode():
            self.maybe_segment()
        if draft_stream:
            self.maybe_draft(disp, lang_use)

    def _mt_pair(self, lang):
        ""
        role = getattr(self, "resolved", None) or self.role
        if role == "staff":
            dst, src = sess.cust_lang, sess.staff_lang
        else:
            dst, src = sess.staff_lang, sess.cust_lang or (
                norm_lang(lang) if lang else None)

        if mt_pair_conflict(src, dst,
                            (getattr(self, "live_text", "")
                             or getattr(self, "rec_text", "") or ""),
                            getattr(self, "rec_lang", None) or lang):
            if not getattr(self, "_pair_swapped", False):
                self._pair_swapped = True
                dlg_log(f"mt pair ({self.utt_id}): роль дала {src}\u2192{dst}, "
                        f"а пузырь написан в {dst} \u2014 переводим "
                        f"{dst}\u2192{src}")
            return dst, src
        return src, dst

    def _seg_state(self) -> tuple:
        ""
        acc_src, acc_tr = "", ""
        for chunk, box in getattr(self, "seg_items", None) or []:
            tr = box.get("tr")
            if not tr:
                break
            acc_src += chunk
            acc_tr = _join_trans(acc_tr, tr)
        return acc_src, acc_tr

    def _seg_prev(self):
        ""
        last = None
        for s, b in getattr(self, "seg_items", None) or []:
            if not b.get("tr"):
                break
            last = (s, b["tr"])
        return last

    def _seg_ready_cut(self, rest: str, ci: int) -> int | None:
        ""
        cut = ci
        while cut is not None:
            seg = rest[:cut + 1].strip()
            if seg and _letters(seg) >= SEG_MIN_LETTERS \
                    and not self._dangling_end(seg):
                return cut

            cut = _last_sentence_end(rest[:cut], SENT_PUNCT)
        return None

    def _seg_dbg(self, why: str) -> None:
        ""
        if not _DBG:
            return
        now = time.monotonic()
        if now - getattr(self, "_seg_dbg_t", 0.0) < 2.0:
            return
        self._seg_dbg_t = now
        rest = len(self.live_text or "") - len(getattr(self, "done_text", ""))
        dlg_log(f"dbg seg skip ({self.utt_id}): {why} "
                f"[остаток {rest} знаков, речи {max(0, int(getattr(self, 'rec_blocks', 0)) - int(getattr(self, 'done_blocks', 0))) * 512 / SR:.1f}s]")

    def maybe_segment(self):
        ""
        if not SEG_COMMIT:
            self._seg_dbg("конвейер выключен (segment_commit=false)")
            return

        if cpu_product_mode():
            self._seg_dbg("CPU mode: ранний перевод выключен "
                          "(partial-политика: живой источник)")
            return
        if not (mt and mt.state == "ok"):
            self._seg_dbg(f"переводчик не готов ({getattr(mt, 'state', '?')})")
            return
        if not mtq.empty():
            self._seg_dbg("очередь переводчика занята")
            return

        if self.hidden or getattr(self, "vis_dead", False) \
                or getattr(self, "brk_i", None) is not None:
            self._seg_dbg("пузырь спрятан, умер или судится")
            return
        full = self.live_text or ""
        sent = getattr(self, "done_text", "")
        if not full.startswith(sent):

            self.done_text = ""
            self.seg_items = []
            sent = ""
        rest = full[len(sent):]
        ci = _last_sentence_end(rest, SENT_PUNCT)
        if ci is None:
            self._seg_dbg("в остатке нет знака конца предложения")
            return

        ci = self._seg_ready_cut(rest, ci)
        if ci is None:
            self._seg_dbg("последний clause оборван — коммит ждёт эндпоинта")
            return

        pend_s = max(0, int(getattr(self, "rec_blocks", 0))
                     - int(getattr(self, "done_blocks", 0))) * 512 / SR
        if getattr(self, "_quiet", 0.0) < SENT_SPLIT_PAUSE_S \
                and pend_s < SEG_LONG_S:
            self._seg_dbg(f"думать рано: пауза {getattr(self, '_quiet', 0.0):.2f}s, "
                          f"остаток речи {pend_s:.1f}s (планка {SEG_LONG_S:.1f}s)")
            return
        seg = rest[:ci + 1].strip()
        if _letters(seg) < SEG_MIN_LETTERS:
            self._seg_dbg(f"кусок короткий: {_letters(seg)} букв")
            return
        src, dst = self._mt_pair(getattr(self, "rec_lang", None))
        role = getattr(self, "resolved", None) or getattr(self, "role", None)
        if ((role == "staff" or src == sess.staff_lang)
                and not _staff_source_ok(seg, getattr(self, "rec_lang", None))):
            return
        if not src or not dst or src == dst:
            self._seg_dbg(f"языковая пара не готова ({src}→{dst})")
            return
        prev_pair = self._seg_prev()

        own = [(s, src) for s, b in
               (getattr(self, "seg_items", None) or [])[-2:] if b.get("tr")]
        box = {"tr": None}
        self.seg_items.append((rest[:ci + 1], box))
        self.done_text = full[:len(sent) + ci + 1]

        _rb = int(getattr(self, "rec_blocks", 0))
        self.done_blocks = int(_rb * min(1.0, len(self.done_text)
                                         / max(1, len(full))))
        stub = {"id": self.utt_id, "seg": box,
                "draft": True, "t0": time.monotonic(),
                "mt_prev": prev_pair, "mt_ctx": own}

        job = _mt_job(stub, seg, src, dst, "segment")
        with sess.lock:
            if getattr(self, "epoch", sess.epoch) != sess.epoch or not _job_alive(stub, job[5]):
                return
            MT_CH[self.utt_id] = self
            mtq.put(job)

        self._draft_len = 0
        dlg_log(f"segment commit ({self.utt_id}): предложение {len(seg)} знаков "
                f"ушло переводчику, {len(full) - len(self.done_text)} знаков "
                f"остатка ждёт")

    def _continuation_diar(self, entry):
        """Read only this turn's posteriors. Never bind a channel or train a voice here."""
        rows = getattr(self, "drows", None)
        if not rows or getattr(self, "diar", None) is None:
            return None
        current = Channel._current_diar(self, 1201)
        if current is None or not 25 <= len(current) <= 1200:
            return None
        ch, confidence = self.bus.dominant(current, min_run_s=DIAR_MIN_RUN_S)
        if (ch is None or confidence < max(.65, DIAR_BIND_MIN)
                or v2core.overlap_share(current) >= DIAR_OVER_SHARE):
            return None
        role = entry["role"]
        bound = self.bus.bind.get(ch)
        if bound is not None and bound != role:
            return None
        snap = getattr(self, "_side_snap_pre", None) or {}
        localized = False
        if snap.get("turn") == self.turn:
            yes, no = (("for", "against") if role == "staff" else ("against", "for"))
            if snap.get("disputed") or snap.get(no):
                return None
            localized = any(item.get("tier") in ("pair", "stereo") and
                            item.get("conf", 0.) >= (SIDE_TRANSLATE_CONF
                            if item["tier"] == "pair" else BAL_WITNESS_W)
                            for item in snap.get(yes, ()))
        return ch, bound == role, localized

    def _note_continuation(self, entry, vector, sp_info=None):
        """Keep at most one short-lived, already computed voice vector locally.
        The worker receives only entry identifiers and text, never voice data.
        """
        prev = getattr(self, "_resume_prev", None)
        self._resume_prev = self._resume_plan = None
        # A hesitation can leave an unresolved pause marker when the other
        # speaker has not enrolled yet. It is not a positive speaker change.
        suspect = self.brk_i is not None and getattr(self, "brk_src", None) != "pause"
        if (not _resume_enabled() or not sess.active
                or getattr(self, "_pause_end", None) != entry["id"]
                or self.sent_chain or suspect or self.quiet_rescued
                or not getattr(self, "_own", True)
                or getattr(self, "_aux_owned", False) or getattr(self, "_flip", None)
                or getattr(self, "_skip_spans", None) or not entry.get("lang")):
            return
        begin, end = self.turn_cap, self.last_voice
        if not 0 < begin < end or end - begin > 8. or len(entry["orig"]) > 156:
            return
        role = entry["role"]
        src, dst = ((sess.staff_lang, sess.cust_lang) if role == "staff" else
                    (sess.cust_lang, sess.staff_lang))
        if not src or not dst or src == dst or entry["lang"] != src:
            return
        v = None
        if vector is not None:
            v = np.asarray(vector, dtype=np.float32).reshape(-1)
            mag = float(np.linalg.norm(v))
            if not np.isfinite(mag) or mag <= 1.e-6:
                return
            v = v / mag
        elif ((sp_info or {}).get("reason") != "too_short"
              or end - begin > 2.5 or entry.get("prob", 0.) < LANG_GATE):
            # Do not turn a rejected/mixed recording into a positive match.
            return
        diar = self._continuation_diar(entry)
        if v is None and diar is None:
            return
        identity = (sess.epoch, sess.lang_rev, sess.currency, role, src, dst,
                    getattr(self, "_gap_n", 0), getattr(self, "_src_gen", 0))
        self._resume_prev = dict(uid=entry["id"], voice=v, diar=diar, identity=identity,
                                 start=begin, end=end, turn=self.turn,
                                 made=time.monotonic(), raw=entry["orig"])
        if (not prev or prev["turn"] + 1 != self.turn or prev["identity"] != identity
                or not .12 <= begin - prev["end"] <= RESUME_GAP
                or end - prev["start"] > 11. or min(end-begin, prev["end"]-prev["start"]) > 4.5
                or len(sess.entries) < 2 or sess.entries[-2].get("id") != prev["uid"]):
            return
        old_voice = prev["voice"]
        close_voice = False
        if v is not None and old_voice is not None:
            similarity = float(v @ old_voice) if v.shape == old_voice.shape else -1.
            if similarity < max(.52, SPEAKER_THR):
                return
            # A missing punctuation mark alone is weak evidence. Only use it
            # with two matching voice vectors and a short capture-time gap.
            old = prev["diar"]
            close_voice = (similarity >= .62 and begin - prev["end"] <= 2.
                           and not (old and diar and old[0] != diar[0]))
        else:
            # Same clean diarization channel plus an established binding or
            # independently localized speech at both ends. No language-only joins.
            old = prev["diar"]
            if not old or not diar or old[0] != diar[0]:
                return
            if not (diar[1] or (diar[2] and old[2])):
                return
            if v is None and old_voice is None and not (diar[1] and diar[2] and old[2]):
                return
        merged = combine_continuation(prev["raw"], entry["orig"], Channel._dangling_end,
                                      close_voice=close_voice)
        if merged:
            merged = sess.spell_terms(merged, src)
            self._resume_plan = (entry["id"], prev["uid"], prev["raw"], merged, src, dst)

    def _mt_final(self, entry, text, src, dst):
        ""
        with sess.lock:
            if getattr(self, "epoch", sess.epoch) != sess.epoch or entry.get("rev_dead"):
                return
            if getattr(self, "seg_items", None):
                MT_CH[entry["id"]] = self
            entry["state"] = "pending"
            entry["mt_rev"] = entry.get("mt_rev", 0) + 1

        job = _mt_job(entry, text, src, dst, "final")
        plan = getattr(self, "_resume_plan", None)
        if plan and plan[0] == entry["id"] and plan[-2:] == (src, dst):
            job[5]["resume"] = plan
            self._resume_plan = None
        if getattr(self, "epoch", sess.epoch) == job[5]["ep"]:
            mtq.put(job)

    def maybe_draft(self, text, lang):
        ""

        # speech — the contract table (§1). Forward happens once, on an
        # accepted finalized revision.
        if cpu_product_mode():
            return
        # (.216, P1-A) don't spend MT on phrases the opening guard will
        # reject: while wait_client in auto mode, a draft is only for a
        # phrase that has already passed the minimum duration and could
        # plausibly open the conversation. In manual mode the language is
        # known — the draft is useful.
        if (sess.dialog_state == "wait_client"
                and getattr(sess, "lang_mode", "auto") != "manual"
                and self.buf_n < MIN_FIRST_S * SR):
            return
        if not (DRAFT and mt and mt.state == "ok" and mtq.empty()
                and not draft_busy.is_set()):
            return

        if getattr(mt, "backend", "") == "cpu" and not DRAFT_ON_CPU:
            return

        if overloaded() and not (asr_on_card() and mtq.empty()):
            return

        src, dst = self._mt_pair(lang)
        role = getattr(self, "resolved", None) or getattr(self, "role", None)
        if (role == "staff" or src == sess.staff_lang) and not _staff_source_ok(text, lang):
            return
        if not src or not dst or src == dst:
            return
        now = time.monotonic()
        if self.buf_n > DRAFT_MAX_S * SR:
            return

        acc_src, acc_tr = self._seg_state()
        prefix = ""
        rest = _cut_translated(text, acc_src)
        if acc_tr and rest is not None:
            text = rest
            prefix = acc_tr
        if len(text) <= getattr(self, "_draft_len", 0):
            return
        if now - self.last_draft < DRAFT_EVERY:
            return
        self.last_draft = now
        self._draft_len = len(text)

        stub = {"id": self.utt_id, "draft": True, "t0": time.monotonic(),
                "prefix": prefix}

        job = _mt_job(stub, text, src, dst, "draft")
        if getattr(self, "epoch", sess.epoch) == job[5]["ep"]:
            mtq.put(job)

    def _manual_middle(self, lo, hi, audio):
        """Recover a missed reply on a backlogged CPU without running a second stream."""
        cut = self.rec_blocks
        pair = sess.staff_lang, sess.cust_lang
        if (sess.mic_profile != "dual_omni" or sess.lang_mode != "manual"
                or not all(pair) or pair[0] == pair[1] or self.rec_lang not in pair
                or not isinstance(self.ac, PairEngine) or self._aux_owned or self.hidden
                or self.vis_dead or not self._own or self._skip_spans
                or getattr(self, "_cpu_recovery_at", None) == cut
                or not self.buf_pre < cut or not lo <= cut < hi <= len(self.buf)
                or (hi-cut)*512 < 4*SR
                or not self.rec_text or not self._owner_live() or self.utt_id in sess.dropped):
            return False
        idx = pair.index(self.rec_lang)
        original, other = pair[idx], pair[1-idx]
        ts = self._buf_t
        start = self.buf_pre
        if (len(ts) != len(self.buf) or any(t is None for t in ts[start:])
                or any(abs(y-x-512/SR) > .004 for x,y in zip(ts[start:],ts[start+1:]))
                or not text_lang_proof(self.rec_text, original)
                or text_lang_proof(self.rec_text, other)):
            return False
        at = self.ac.interruption_end(ts[start],ts[cut-1],ts[hi-1],ts[-1])
        if at is None:
            return False
        end = int(np.searchsorted(ts[start:hi], at, side="right")) + start
        if not cut < end <= hi:
            return False
        self._cpu_recovery_at = cut
        # The acoustic transition marks dominance, not a word boundary.
        # Context can extend across it, but the cursor, claim and any voice
        # evidence must always stay on the original non-overlapping interval.
        spare = int(ASR_CHUNK_S * SR / 512) - (end-cut)
        pad = max(0, min(int(2.5*self.ac.win_s*SR/512), spare//2))
        left = max(start, cut-pad)
        right = min(len(self.buf), end+pad)
        if left >= lo and right <= hi:
            piece = audio[(left-lo)*512:(right-lo)*512]
        else:
            piece = Channel._asr_input(self, _turn_pcm(self.buf, left, right), right)
        hi = end
        text, lang, prob = self._asr_pin(piece, other)
        if (lang != other or not text or (prob or 0.) < PIN_TEXT_TRUST
                or text_garbage(text) or not text_lang_proof(text, other)
                or text_lang_proof(text, original) or not self._owner_live()
                or self.utt_id in sess.dropped or pair != (sess.staff_lang,sess.cust_lang)
                or not self._sentence_break(cut, text=self.rec_text, hard=True)):
            return False
        self.rec_lang = self.last_lang = lang
        self.rec_text, self.rec_blocks, self.last_prob = text, hi-cut, prob
        self._cpu_return = (hi-cut, pair)
        return True

    def _manual_suffix(self):
        """Recover a reply hidden by the CPU chunk's language pin, before claiming time."""
        if (not cpu_product_mode() or getattr(sess, "mic_profile", None) != "dual_omni"
                or not getattr(self, "shared", False) or not isinstance(self.ac, PairEngine)
                or not self._own or self.hidden or self.vis_dead or self._aux_owned
                or not self.rec_blocks or not self.rec_text or self._skip_spans
                or not self._owner_live() or self.utt_id in sess.dropped):
            return None
        langs = (sess.staff_lang, sess.cust_lang)
        if (not all(langs) or langs[0] == langs[1] or self.rec_lang not in langs
                or not text_lang_proof(self.rec_text, self.rec_lang)):
            return None
        idx = langs.index(self.rec_lang)
        previous = ("staff", "client")[idx]
        if self.resolved and self.resolved != previous:
            return None
        ts, start = self._buf_t, self.buf_pre
        if (len(ts) != len(self.buf) or not 0 <= start < len(ts)
                or any(t is None for t in ts[start:])
                or any(abs(y-x-512/SR) > .004 for x,y in zip(ts[start:],ts[start+1:]))):
            return None
        if getattr(self, "_cpu_return", None) == (self.rec_blocks, langs):
            return Channel._read_manual_suffix(self, self.rec_blocks, langs, idx)
        span = self.ac.paired_handoff(ts[start], ts[-1], previous)
        if span is None:
            # A high-confidence result can cover only the first speaker.
            # A timed gap is a reason to inspect both mics, never a role vote.
            stamp = getattr(self, "_cpu_spoken_end", None)
            if (stamp and stamp[:4] == (_cpu_probe_owner(self), self.utt_id, self.rec_blocks, self.rec_lang)
                    and self.resolved == previous and not text_lang_proof(self.rec_text, langs[1-idx])
                    and getattr(self, "_cpu_recovery_at", None) != self.rec_blocks):
                cut = calibrated_pause(self.ac, previous, ts, self.buf, start, stamp[4], self._turn_blk_src)
                if (cut and cut <= self.rec_blocks and cut*512 >= THIRD_TRUST_S*SR
                        and 2.*SR <= (len(ts)-cut)*512 <= ASR_CHUNK_S*SR):
                    reply = Channel._read_manual_suffix(self, cut, langs, idx)
                    if (reply and not text_lang_proof(reply[1], self.rec_lang)
                            and stamp[0] == _cpu_probe_owner(self) and stamp[1] == self.utt_id):
                        return reply
                    return None
            # One known client position. Do not decode a long customer's
            # return using the staff pin just because the voices overlapped.
            cut = self.rec_blocks
            if (previous != "staff" or not start < cut < len(ts)
                    or not 3. <= (len(ts)-cut)*512/SR <= 2*ASR_CHUNK_S
                    or text_lang_proof(self.rec_text, langs[1])
                    or not self.ac.returned_to_client(ts[start], ts[cut-1], ts[-1])):
                return None
            return Channel._read_manual_suffix(self, cut, langs, idx)
        # The relative levels bracket the change. Split only inside a real pause
        # in the audio ASR actually received, with room for the new initial sound.
        lo, hi = np.searchsorted(ts[start:], span) + start
        if lo < 40 or hi+43 > len(ts) or hi-lo < 3:
            return None
        power = np.mean(np.stack(self.buf)**2, axis=1)
        k = lo + int(np.argmin(np.convolve(power[lo:hi], np.ones(3), "valid")))
        cut = int(k)-2
        if (10*np.mean(power[k:k+3]) >= min(np.mean(power[k-40:k]),np.mean(power[k+3:k+43]))
                or not 0 <= (self.rec_blocks-cut)*512/SR <= 2.6
                or not 2. <= (len(ts)-cut)*512/SR <= ASR_CHUNK_S):
            return None
        return Channel._read_manual_suffix(self, cut, langs, idx)

    def _read_manual_suffix(self, cut, langs, idx):
        other = langs[1-idx]
        limit = int(ASR_CHUNK_S * SR / 512)
        pcm = _turn_pcm(self.buf, cut, min(len(self.buf), cut + limit))
        self._cpu_recovery_at = self.rec_blocks
        result, lang, prob = self._asr_pin(pcm, other)
        if (lang != other or not result or text_garbage(result) or prob < PIN_TEXT_TRUST
                or not text_lang_proof(result, lang) or not self._owner_live()
                or self.utt_id in sess.dropped or langs != (sess.staff_lang, sess.cust_lang)):
            return None
        return cut, result, lang, prob

    def _rotate_manual_suffix(self, *, final):
        """Transfer the verified prefix of the next speaker exactly once."""
        try:
            handoff = Channel._manual_suffix(self)
        except Exception as exc:
            dlg_log(f"manual boundary unavailable: {type(exc).__name__}")
            return None
        if not handoff:
            return None
        cut, text, lang, prob = handoff
        if not self._sentence_break(cut, text=self.rec_text, hard=True):
            return None
        self.rec_lang = self.last_lang = lang
        self.last_prob = prob
        if final:
            self._pause_end = self.utt_id
        limit = int(ASR_CHUNK_S * SR / 512)
        if not final or len(self.buf) > limit:
            # Feed only the unread tail into the usual overlapping chunk loop.
            self.rec_text, self.rec_blocks = text, min(len(self.buf), limit)
            text = None
        return text, lang, prob

    def _staff_suffix(self):
        """Validate a possible distant preamble before changing any turn state."""
        if (getattr(sess, "mic_profile", None) != "dual_omni"
                or not getattr(self, "shared", False) or self._aux_owned
                or self.hidden or self.vis_dead or not self._own
                or not isinstance(self.ac, PairEngine) or speaker is None
                or not asr_on_card() or overloaded() or not self._owner_live()
                or sess.staff_confirmed or not sess.cust_lang or not sess.staff_lang
                or sess.staff_lang == sess.cust_lang or self.resolved == "client"
                or self.rec_lang != sess.staff_lang or self.utt_id in sess.dropped):
            return None
        ts = self._buf_t
        # Pre-roll has no hardware timestamps. Never extrapolate over holes
        # in the captured portion or shift the block index into the pre-roll.
        start = getattr(self, "buf_pre", 0)
        if (len(ts) != len(self.buf) or not 0 <= start < len(ts)
                or any(t is None for t in ts[start:])
                or any(abs(b-a-512/SR) > .004 for a,b in zip(ts[start:],ts[start+1:]))):
            return None
        # Compare the same capture interval on the physical inputs even
        # when the recognizer has switched its source during the session.
        levels = (tuple(getattr(self, "_pq", ())), tuple(getattr(self, "_aq", ())))
        at = self.ac.staff_onset(ts[start], ts[-1], levels)
        if at is None:
            return None
        # Resolve a half-second window into a capture block in the quiet
        # valley. Retain short pre-roll on the new side of the boundary.
        peak = min(range(start,len(ts)), key=lambda i: abs(ts[i]-at))
        if min(peak, len(ts)-peak) < 2*SR//512:
            return None
        pcm = _turn_pcm(self.buf)
        power = np.mean(pcm.reshape(-1,512)**2, axis=1)
        k = peak-12+int(np.argmin(np.convolve(power[peak-12:peak+13],np.ones(3),'valid')))
        if np.mean(power[k:k+3])*10 >= min(np.mean(power[k-40:k]),np.mean(power[k+3:k+43])):
            return None
        cut = k-2
        a = pcm[max(0,cut*512-3*SR):cut*512]
        b = pcm[cut*512:]
        langs = [sess.staff_lang,sess.cust_lang]
        if any(self._det_lang(x,langs) != langs[0] for x in (a,b[:3*SR])):
            return None
        # Location by itself is insufficient. Protect a quiet start from
        # the same speaker and require a valid independent decode.
        left, right = speaker.embed(a), speaker.embed(b[:3*SR])
        if left is None or right is None or not float(left @ right) < SPEAKER_THR - .1:
            return None
        for v in sess.voice.values():
            ref = v.get("emb")
            if ref is not None and float(left @ ref) >= SPEAKER_THR:
                return None
        # Separate and verify voices on the original capture. Compare the
        # two recordings of just the validated suffix for the final decode.
        chosen = Channel._asr_input(self, b, len(ts), speech_detail=True)
        result, lang, prob = self._asr_pin(chosen,langs[0])
        if (lang != langs[0] or not result or text_garbage(result)
                or not self._pin_agrees(chosen,lang,prob) or not self._owner_live()
                or self.utt_id in sess.dropped or langs != [sess.staff_lang,sess.cust_lang]):
            return None
        return cut,result,lang,prob

    def _separate_staff(self):
        try:
            match = self._staff_suffix()
        except Exception as exc:
            dlg_log(f"staff boundary unavailable: {type(exc).__name__}")
            return None
        if match is None:
            return None
        cut, text, lang, prob = match
        # Retire the old preview and all associated work. The clean suffix
        # must pass normal speaker and translation gates under a fresh ID.
        with sess.lock:
            if not self._owner_live() or self.utt_id in sess.dropped or sess.staff_confirmed:
                return None
            sess.dropped.add(self.utt_id)
            self._pend_voice = self._bind_cand = None
            hub.broadcast({"type":"dropped","id":self.utt_id})
        keep = list(self.buf[cut:])
        clocks = self._split_clocks(cut)
        # _begin_turn clears attribution as well as the waveform. Carry
        # only the suffix, keeping disputed blocks and late cuts quarantined.
        _, suffix_spans = self._sp_split(cut)
        pending = getattr(self, "brk_i", None)
        # The rejected prefix must not return through the auxiliary queue.
        self._claim(self.turn_cap, clocks[2], "background")
        self._begin_turn(time.monotonic(), tref=clocks[2], blk=self._turn_blk_src)
        self._restore_split(keep, clocks)
        self._sp_install(suffix_spans)
        # The independently validated onset supersedes a boundary in the
        # rejected prefix. A later boundary is still inside this turn.
        if pending is not None and pending > cut:
            self.brk_i = pending - cut
        self._pause_end = self.utt_id
        self.last_lang, self.last_prob = lang, prob
        dlg_log(f"staff boundary ({self.utt_id}): discarded {cut*512/SR:.2f}s before reply")
        return text,lang

    def do_final(self, text=None, lang=None):
        ""
        self._t_final0 = time.monotonic()
        _end_tiny(self)
        if (text is None and self.buf_n >= 6*SR and getattr(self, "_pause_end", None)
                and self._pause_end == self.utt_id):
            separated = None
            if cpu_product_mode():
                handoff = Channel._rotate_manual_suffix(self, final=True)
                if handoff is not None:
                    text, lang, prob = handoff
            else:
                separated = Channel._separate_staff(self)
            if separated:
                text, lang = separated
        self._catchup_after_final = self.buf_n >= LONG_SEARCH * SR

        _iv0 = getattr(self, "turn_cap", 0.0) or getattr(self, "turn_start", 0.0)
        _iv1 = getattr(self, "last_voice", 0.0)

        _bt0 = getattr(self, "_buf_t", None)
        if _bt0:
            _tb = _bt0[-1]
            if _tb is not None and float(_tb) > _iv1:
                _iv1 = float(_tb)
        self._claim_iv = (_iv0, _iv1)

        self._claim_rid = self._claim(_iv0, _iv1, "primary")

        nb = len(self.buf)

        self._sp_snap = self._sp_snapshot(nb)
        self._diar_n = max(0, self.buf_n - 512*getattr(self, 'buf_pre', 0)) // 160
        recb = int(getattr(self, "rec_blocks", 0))
        cut = max(0, recb - int(ASR_CHUNK_OVERLAP_S * SR / 512))
        audio, tail = Channel._final_windows(self, nb, cut)
        voiced_s = self.voiced_n * 512 / SR
        tail_unread = False
        self.speaking = False
        self.turn_end = time.monotonic()

        # _window() holds at most 18 s. Never pass a truncated window as a full turn.
        whole_pcm = original_pcm = None
        if (text is None and isinstance(asr, NemotronASR)
                and (recb or nb * 512 > ASR_CHUNK_S * SR)
                and 2 * SR <= nb * 512 <= ASR_WHOLE_S * SR
                and asr_on_card() and not overloaded()):
            original_pcm = audio if audio.size == nb * 512 else _turn_pcm(self.buf)
            whole_pcm = Channel._whole_input(self, original_pcm, nb)
        asr_tail = tail
        if text is None and tail.size >= SR:
            # Keep the ASR tail on the selected recording, not a second mix.
            if whole_pcm is not None and whole_pcm.size >= tail.size:
                asr_tail = whole_pcm[-tail.size:]
            else:
                asr_tail = Channel._asr_input(self, tail, nb)
        cpu_evidence = _cpu_evidence(self, asr_tail, cut)
        hybrid_result = live_tokens = None
        turn = getattr(self, "_hybrid", None)
        paired_read = (whole_pcm is not None and whole_pcm is not original_pcm
                       and sess.mic_profile == "dual_omni"
                       and not getattr(self, "_cpu_restored", 0))
        if turn is not None:
            try:
                # A full replay can compete with a clearer aligned reread.
                # Check each language pin on the audio that produced its text.
                same_pcm = (whole_pcm is not None and whole_pcm is original_pcm and not turn.lo
                            and not getattr(self, "_cpu_restored", 0)
                            and hasattr(_audio_rs, "hybrid_gap"))
                with capture_asr_tokens(same_pcm) as live_tokens:
                    if (text is None and ((paired_read and turn.lo == 0)
                            or asr_tail is tail or np.array_equal(asr_tail, tail))
                            and turn.advance(self, final=True)):
                        hybrid_result = turn.candidate(
                            self, original_pcm if turn.lo == 0 and original_pcm is not None else tail,
                            final=True)
                dlg_log(f"hybrid final ({self.utt_id}): accepted={bool(hybrid_result)} "
                        f"audio={turn.seconds:.2f}s work={turn.cost:.2f}s")
            except Exception as exc:
                dlg_log(f"hybrid final fallback: {type(exc).__name__}")
            finally:
                _end_preview(self)
        skipped_audio = tuple(self.buf) if getattr(self, "_skip_spans", None) else ()
        self.buf.clear()
        self.buf_n = 0
        if self.diar is not None:
            self._push_scores()
        lv = self._quiet_level(audio)
        if lv is not None and lv[0] < lv[1] + self._quiet_margin():

            speak = self._voiced_level()
            if speak is not None and speak >= lv[1] + min(  # (.116)
                    self._quiet_margin(), RESCUE_MARGIN_DB) \
                    and voiced_s >= RESCUE_MIN_VOICED_S:

                self.quiet_rescued = True
                dlg_log(f"quiet gate: rescued ({self.utt_id}): {voiced_s:.1f}s, "
                        f"говорящие кадры {speak:.0f} dB против шума "
                        f"{lv[1]:.0f} dB (окно {lv[0]:.0f} dB)")
            elif voiced_s >= RESCUE_MIN_VOICED_S and Channel._capture_peer_heard(self):

                self.quiet_rescued = True
                self.partner_backed = True
                dlg_log(f"quiet gate: rescued by partner mic ({self.utt_id}): "
                        f"{voiced_s:.1f}s at {lv[0]:.0f} dB vs noise "
                        f"{lv[1]:.0f} dB, второй микрофон слышит речь")
            elif voiced_s >= RESCUE_MIN_VOICED_S \
                              and self._text_proof(text):

                self.quiet_rescued = True
                dlg_log(f"quiet gate: rescued by text ({self.utt_id}): "
                        f"{voiced_s:.1f}s at {lv[0]:.0f} dB vs noise "
                        f"{lv[1]:.0f} dB, прочитано "
                        f"{len((getattr(self, 'rec_text', '') or '').strip())} "
                        f"знаков своим алфавитом")
            else:
                dlg_log(f"quiet gate: {voiced_s:.1f}s at {lv[0]:.0f} dB vs noise "
                        f"{lv[1]:.0f} dB — background voice dropped "
                        f"({self.utt_id})")
                self.vis_dead = True
                hub.broadcast({"type": "dropped", "id": self.utt_id})
                hub.broadcast({"type": "listen", "chan": self.role,
                               "id": self.utt_id, "on": False})
                return
        if getattr(self, "hidden", False):

            pl = lang_family(sess.staff_lang, sess.cust_lang)
            own, foreign = phrase_script_votes(getattr(self, "rec_text", ""),
                                               pl)
            if own >= _MIN_FOREIGN and own > foreign and \
                    norm_lang(self.last_lang) in pl:
                self.hidden = False

                self.rec_text = strip_latin_intruders(
                    strip_foreign_words(
                        getattr(self, "rec_text", ""), pl), pl)
                dlg_log(f"third-lang glitch cleared at final "
                        f"({self.utt_id}): det={self.last_lang}/"
                        f"{self.last_prob:.2f}, своих букв {own} против "
                        f"чужих {foreign} — пузырь назад")
            else:
                dlg_log(f"third-language utterance dropped silently "
                        f"({self.utt_id}): det={self.last_lang}/"
                        f"{self.last_prob:.2f}, {voiced_s:.1f}s")
                hub.broadcast({"type": "listen", "chan": self.role,
                               "id": self.utt_id, "on": False})
                hub.broadcast({"type": "dropped", "id": self.utt_id})
                return
        if self.vis_dead:

            hub.broadcast({"type": "listen", "chan": self.role,
                           "id": self.utt_id, "on": False})
            return
        if voiced_s < MIN_SPEECH or asr is None:

            have = (self.rec_text or "").strip()
            if asr is not None and have:
                dlg_log(f"voiced gate: rescued ({self.utt_id}): речи "
                        f"{voiced_s:.1f}s, но пузырь прочитан {len(have)} знаков "
                        f"(rec_blocks {recb}/{nb}) — финал не выбрасываем")
                if recb >= nb - 4:

                    text = have
                    lang = norm_lang(self.rec_lang or self.last_lang)
                    prob = self.last_prob
            else:
                hub.broadcast({"type": "dropped", "id": self.utt_id})
                hub.broadcast({"type": "listen", "chan": self.role,
                               "id": self.utt_id, "on": False})
                return

        if sess.dialog_state == "wait_client" and self.role == "staff" \
                and not self.shared and self.diar is None:
            self._mute_staff_wait(audio, voiced_s, spans=self._sp_snap)
            return
        if text is None:

            tail_real = (tail.size >= int(0.4 * SR) and recb < nb
                         and not self._is_quiet(tail))
            skipped_end = any(hi >= recb for _, hi in getattr(self, "_skip_spans", ()) or ())
            covered = (bool(getattr(self, "rec_text", "")) and recb >= nb - 4
                       and not skipped_end and not tail_real)
            # A short isolated tail on a noisy microphone pair can
            # produce a spurious number. Check one continuous read against
            # the accepted prefix first. A mismatch still gets the normal tail.
            prefix_read = tail_tokens = None
            split_at = 0
            if (not hybrid_result and tail_real and not skipped_audio
                    and whole_pcm is not None and whole_pcm is original_pcm
                    and sess.mic_profile == "dual_omni" and getattr(turn, "handoff", None)):
                prefix_read = Channel._hybrid_edge_read(self, turn, whole_pcm, nb)
            elif (not hybrid_result and tail_real and not skipped_audio
                    and whole_pcm is not None and whole_pcm is not original_pcm
                    and sess.mic_profile == "dual_cardioid" and recb * 2 >= nb
                    and self.rec_text and Channel._turn_language_matches(self, self.rec_lang)
                    and getattr(self, "_cardioid_read", None) == (
                        self._turn_blk_src, recb, self.rec_lang)):
                prefix_read = Channel._context_end(
                    self, whole_pcm, self.rec_text, self.rec_lang, self.last_prob,
                    whole=True, rescue=False, paired_prefix=True)
            if hybrid_result:
                text, lang, prob = hybrid_result
            elif prefix_read:
                text, lang, prob = prefix_read
            elif covered:

                text = self.rec_text
                lang = norm_lang(self.rec_lang or self.last_lang)
                prob = self.last_prob
                if _DBG:
                    dlg_log(f"dbg final covered ({self.utt_id}): берём rec_text "
                            f"{len(text)} знаков, rec_blocks {recb}/{nb}")
            else:

                rt_before = (getattr(self, "rec_text", "") or "").strip()
                watch_tail = (paired_read and tail_real and rt_before and asr_tail.size == (nb-cut)*512
                              and _hybrid_overlap_ready(self, nb, cut, recb))
                verify_first = (not sess.cust_lang and rt_before and whole_pcm is not None
                                and not skipped_audio and asr_tail.size == (nb-cut)*512
                                and _hybrid_same_turn(self, whole_pcm.size))
                with capture_asr_tokens(watch_tail or verify_first) as tail_tokens:
                    if cpu_evidence:
                        text, lang, prob = self._finish_tail(asr_tail, audio, evidence=cpu_evidence)
                    else:
                        text, lang, prob = self._finish_tail(asr_tail, audio)
                if rt_before and text and text.startswith(rt_before) and len(text) > len(rt_before):
                    split_at = len(rt_before)
                tail_unread = bool(
                    (tail_real or skipped_end)
                    and len((text or "").strip()) <= len(rt_before))
                lang = norm_lang(lang)
                # _finish_tail already replaced rec_text. Compare against the
                # saved prefix so a single token cannot mask seconds of speech.
                if (whole_pcm is not None and tail_real and not tail_unread and not skipped_audio
                        and Channel._sparse_opening_end(self, rt_before, text, lang, recb, nb)):
                    tail_unread = True
                if _DBG:
                    dlg_log(f"dbg final tail ({self.utt_id}): rec_blocks "
                            f"{recb}/{nb} → {len(text or '')} знаков "
                            f"(приватность .166)")
            rescue = bool(recb and (tail_unread or skipped_audio) and audio.size > tail.size)
            whole = whole_pcm is not None and bool(text)
            if (whole and hybrid_result and not rescue and not turn.lo
                    and prob >= .95 and turn.cost > .25 * turn.seconds
                    and getattr(self, "q", None) is not None and self.q.qsize() > PARTIAL_MAX_Q):
                whole = False
            if (whole or rescue) and not prefix_read:
                compare = bool(whole and not rescue and hybrid_result and live_tokens)
                check_overlap = bool(tail_tokens and whole and (not rescue or not sess.cust_lang))
                joined = getattr(self, "_hybrid_join", None)
                check_join = (joined and whole and not rescue and not hybrid_result
                              and joined[:2] == (self.utt_id, recb) and self.rec_text == text
                              and _hybrid_same_turn(self, whole_pcm.size)
                              and _hybrid_duplicate_at(text, joined[2]))
                with capture_asr_tokens(compare or check_overlap or check_join) as full_tokens:
                    overlap = (_HybridOverlap(rt_before, (nb-cut)*32, (recb-cut)*32,
                                              tail_tokens, full_tokens) if check_overlap else None)
                    if check_join and not overlap:
                        _, _, pos, start, cursor = joined
                        overlap = _HybridOverlap(text[:pos], (nb-start)*32, (cursor-start)*32,
                                                 None, full_tokens)
                    recovered = Channel._context_end(
                        self, whole_pcm if whole else audio, text, lang, prob,
                        whole=whole, rescue=rescue, overlap=overlap, split_at=split_at)
                if (recovered and whole and getattr(self, "_cpu_restored", 0)
                        and whole_pcm.size < nb*512):
                    # The carried fragment was absent from this second read.
                    # Do not discard words already recovered from its start.
                    before, after = _norm_cmp(text), _norm_cmp(recovered[0])
                    if (not after.startswith(before[:12]) or len(after) < len(before)
                            or not _hybrid_preserves(text,recovered[0])):
                        recovered = None
                if recovered and hybrid_result and not _hybrid_preserves(text, recovered[0]):
                    if not (paired_read and whole and not turn.lo
                            and _confirm_pair_price(self, hybrid_result, recovered, whole_pcm)):
                        dlg_log(f"hybrid final ({self.utt_id}): kept stream after fact conflict")
                        recovered = None
                if (recovered and hybrid_result and whole and not turn.lo
                        and _hybrid_word_conflict(hybrid_result, recovered, turn.base)):
                    dlg_log(f"hybrid final ({self.utt_id}): kept stream after word conflict")
                    recovered = None
                if recovered and compare and full_tokens:
                    repair = _hybrid_gap(hybrid_result, recovered, live_tokens, full_tokens,
                                         whole_pcm.size, self)
                    if repair:
                        dlg_log(f"hybrid final ({self.utt_id}): restored time-aligned omission")
                        recovered = None if repair == hybrid_result else repair
                if recovered:
                    text, lang, prob = recovered
                    self._skip_spans = []
                    tail_unread = False
                elif (whole and not rescue and not hybrid_result and not skipped_audio and live_tokens
                        and whole_pcm is original_pcm and getattr(turn, 'fact_conflict', False)
                        and not turn.handoff and turn.lang == lang):
                    try:
                        checked = _hybrid_confirm_edge(self, turn, live_tokens, whole_pcm, text)
                        if checked:
                            text = checked
                            dlg_log(f"hybrid final ({self.utt_id}): confirmed measurement at cut")
                    except Exception as exc:
                        dlg_log(f"hybrid edge fallback: {type(exc).__name__}")
        else:

            lang = norm_lang(lang or getattr(self, "rec_lang", None)
                             or self.last_lang)
            prob = self.last_prob
        if (not text and not recb and not getattr(self, "rec_text", "")
                and whole_pcm is not None and sess.mic_profile == "dual_cardioid"
                and ASR_CHUNK_S * SR < whole_pcm.size <= AUX_SEG_MAX_S * SR
                and self._own and self.resolved in ("client", "staff")
                and sess.cust_lang and sess.staff_lang and not self._extra_reads
                and not overloaded() and _rms_db(whole_pcm) < -32.):
            # An empty chunk plus an empty short ending can still form a
            # readable utterance. Reuse the one end-repair pass on the GPU.
            pin = sess.cust_lang if self.resolved == "client" else sess.staff_lang
            continuous = Channel._continuous_retry(self, whole_pcm)
            retry = self._context_end(continuous, "", pin, 0., whole=True)
            if retry and retry[2] >= PIN_TEXT_TRUST:
                text, lang, prob = retry
        # One bounded RNN-T flush on short, voiced turns. Preserve the
        # normal language checks and never open an automatic session here.

        if (not (text or "").strip() and not getattr(self, "rec_text", "")
                and sess.cust_lang and (sess.dialog_state == "open" or sess.lang_mode == "manual")
                and max(MIN_SPEECH, 0.60) <= voiced_s <= 2.0
                and SR // 2 <= audio.size <= SR * 3 and asr_on_card() and not overloaded()
                and not getattr(self, "quiet_rescued", False)
                and int(getattr(self, "_extra_reads", 0)) < 1):
            self._extra_reads = int(getattr(self, "_extra_reads", 0)) + 1
            retry, iso, score = self._asr_pin(np.pad(audio, (0, SR // 2)), self._forced_lang())
            if (retry and iso in (sess.cust_lang, sess.staff_lang)
                    and text_lang_proof(retry, iso) and not text_garbage(retry)):
                text, lang, prob = retry, iso, score
                dlg_log(f"short flush ({self.utt_id}): {voiced_s:.2f}s")
        if not (text or "").strip():

            rt = (getattr(self, "rec_text", "") or "").strip()
            if rt and recb >= int(nb * 0.7):
                dlg_log(f"final head fallback ({self.utt_id}): вызов пустой, "
                        f"берём живой текст {len(rt)} знаков "
                        f"({recb}/{nb} блоков)")
                text = rt
                lang = norm_lang(self.rec_lang or self.last_lang)
                prob = self.last_prob

        if text and getattr(self, "_skip_spans", None):

            self._skip_spans = [(lo, hi) for lo, hi in self._skip_spans
                                if tail_unread and hi >= recb]
        if getattr(self, "_skip_spans", None):
            text = self._reread_spans(text or "", skipped_audio)
        self._cpu_probe = None
        if self.diar is not None:

            role = self.resolved or self._resolve_role(lang)
        else:
            role = self._resolve_role(lang)

        role = self._pair_role() or role
        if self.diar is not None and sess.dialog_state == "wait_client" \
                and role == "staff":
            self._mute_staff_wait(audio, voiced_s, spans=self._sp_snap)
            return
        self.last_role = role
        hub.broadcast({"type": "listen", "chan": role,
                       "id": self.utt_id, "on": False})
        text = text.strip()

        clean = strip_bubble_foreign(text, lang,
                                     (sess.staff_lang, sess.cust_lang))
        if clean != text:
            dlg_log(f"retext ({self.utt_id}): чужие слова убраны по языку "
                    f"{lang or '?'}: {len(text)} → {len(clean)} знаков "
                    f"(приватность .166)")
            text = clean.strip()
        if not text:

            rt = (getattr(self, "rec_text", "") or "").strip()
            if rt and self.shown and not text_garbage(rt):
                dlg_log(f"final empty rescued ({self.utt_id}): "
                        f"{voiced_s:.1f}s речи, финал пустой — держим "
                        f"живой текст {len(rt)} знаков")
                text = rt
                lang = norm_lang(self.rec_lang or self.last_lang or lang)
                prob = self.last_prob
            else:

                dlg_log(f"final empty drop ({self.utt_id}): "
                        f"{voiced_s:.1f}s речи, текст пустой — пузырь закрыт")

                iv_d = getattr(self, "_claim_iv", None)

                src_d = str(getattr(self, "_turn_blk_src", None)
                            or getattr(self, "_asr_src", "a"))

                rid_d = int(getattr(self, "_claim_rid", 0) or 0)
                if (voiced_s >= DROP_TAIL_MIN_S and iv_d is not None
                        and audio is not None
                        and audio.size >= int(DROP_TAIL_MIN_S * SR)):
                    nmax = int(DROP_TAIL_MAX_S * SR / 512)
                    bl = [audio[i:i + 512]
                          for i in range(0, int(audio.size) - 511, 512)][-nmax:]

                    bt_d = list(getattr(self, "_buf_t", None) or [])
                    ts_d = (bt_d[-len(bl):] if len(bt_d) >= len(bl)
                            else [None] * (len(bl) - len(bt_d)) + bt_d)
                    self._drop_tail = DropTail(
                        bl, float(iv_d[1]), src_d, ts_d, float(iv_d[0]),
                        float(iv_d[1]), int(getattr(self, "rec_blocks", 0)),
                        int(getattr(self, "_turn_gen", 0) or 0),
                        int(getattr(self, "_sess_epoch", 0) or 0),
                        int(getattr(self, "turn", 0) or 0),
                        str(self.utt_id), True, float(voiced_s),
                        str(asr_empty_reason()[0] or "none"))
                    free = self._claims_release_rid(rid_d)
                    self._claim_rid = 0
                    dlg_log(f"drop tail kept ({self.utt_id}): {voiced_s:.1f}s "
                            f"речи без текста — {len(bl) * 512 / SR:.1f}s звука "
                            f"в подводку, время "
                            f"{'свободно' if free else 'НЕ снято (заявка цела)'}")
                else:

                    free = self._claims_release_rid(rid_d)
                    self._claim_rid = 0
                    if free:
                        dlg_log(f"drop tail short ({self.utt_id}): "
                                f"{voiced_s:.1f}s речи без текста — хвост короче "
                                f"{DROP_TAIL_MIN_S}s, заявка снята, время свободно")
                hub.broadcast({"type": "dropped", "id": self.utt_id})
                return

        if text_garbage(text):

            dlg_log(f"asr garbage final ({self.utt_id}): {len(text)} знаков  (приватность .166)")

            if self._claims_release_rid(int(getattr(self, "_claim_rid", 0) or 0)):
                self._claim_rid = 0
            hub.broadcast({"type": "dropped", "id": self.utt_id})
            return

        prob = max(float(prob or 0.0), text_lang_proof(text, lang))
        # Streaming decoders sometimes end at a preposition. Recheck only
        # the endpoint, once, with silence for decoder flush and a fixed pin.

        if (lang and sess.cust_lang and lang in (sess.cust_lang, sess.staff_lang)
                and (Channel._dangling_end(text) or tail_unread)
                and _letters(text) >= 7
                and asr_on_card() and not overloaded() and audio.size >= SR
                and int(getattr(self, "_extra_reads", 0)) < 1):
            self._extra_reads = int(getattr(self, "_extra_reads", 0)) + 1
            end_audio = np.pad(audio[-int(min(ASR_CHUNK_S, 5.0) * SR):], (0, SR // 2))
            tail_text, iso, _ = self._asr_pin(end_audio, lang)
            if tail_text and norm_lang(iso) == norm_lang(lang):
                extended = _extend_endpoint(text, tail_text)
                if extended != text and not text_garbage(extended):
                    dlg_log(f"tail extension ({self.utt_id}): +{len(extended)-len(text)}")
                    text = extended
        # On a hard split the channel has already seen the next speaker.
        # Use the head's actual end for all final decisions and restore the
        # processing cursor before installing the tail.
        cursor = getattr(self, "_tref", 0.)
        if _iv1 > _iv0 and cursor > _iv1:
            self._tref = _iv1
        try:
            self.finish_utt(text, lang, prob, role, audio, voiced_s,
                            spans=self._sp_snap)
        finally:
            self._tref = cursor

    @staticmethod
    def _staff_learn_ok() -> bool:
        ""
        if not voice_client_on():

            with sess.lock:
                return sess.dialog_state == "open" and bool(sess.cust_lang)
        with sess.lock:
            return (sess.cust_lang is not None
                    and sess.voice["client"]["emb"] is not None)

    @staticmethod
    def _staff_lesson_ok(lang, prob: float) -> bool:
        ""
        if not lang or prob < 0.55:
            return True
        if not sess.staff_lang:
            return True
        if lang == sess.staff_lang or confused(lang, sess.staff_lang):
            return True
        if sess.cust_lang:
            return lang != sess.cust_lang
        return False

    # ------------------------------------------------------------------

    #

    # ------------------------------------------------------------------
    SPAN_GAP_B = 32

    def _sp_close_open(self):
        sp = getattr(self, "_sp_open", None)
        if sp is not None:
            if sp["b1"] > sp["b0"]:
                self.spans.append(sp)
            self._sp_open = None

    def _sp_break(self, why: str = ""):
        ""
        self._sp_close_open()
        self._sp_paused = True
        self._sp_same_ev = False

    def _track_span(self, voiced: bool, tref: float):
        ""
        if getattr(self, "spans", None) is None:

            self.spans = []
            self._sp_open = None
            self._sp_paused = False
            self._sp_same_ev = False
            self._own_b = -1
            self._pend_b = -1
            self._sil_n = 0
        b = len(self.buf) - 1
        if b < 0:
            return
        if not voiced:
            self._sil_n = int(getattr(self, "_sil_n", 0)) + 1

            if self._sil_n >= self.SPAN_GAP_B \
                    and getattr(self, "_sp_open", None) is not None:
                self._sp_break("pause")
            return
        self._sil_n = 0
        disputed = (b < int(getattr(self, "buf_pre", 0))
                    or (getattr(self, "brk_i", None) is not None
                        and b >= self.brk_i))
        if disputed or not getattr(self, "_own", True) \
                or (getattr(self, "_sp_paused", False)
                    and not getattr(self, "_sp_same_ev", False)):
            attr = "pend"
        else:
            attr = "self"
        sp = getattr(self, "_sp_open", None)
        if sp is None:
            self._sp_open = {"b0": b, "b1": b + 1, "t0": tref,
                             "t1": tref, "attr": attr}
        elif sp["attr"] != attr or sp["b1"] != b:
            # Keep brief VAD gaps out of the evidence count. _span_info
            # can still retain the natural breath in a continuous sample.
            self._sp_close_open()
            self._sp_open = {"b0": b, "b1": b + 1, "t0": tref,
                             "t1": tref, "attr": attr}
        else:
            sp["b1"] = b + 1
            sp["t1"] = tref
        if attr == "self":
            self._own_b = b
        else:
            self._pend_b = b

    def _sp_snapshot(self, nb: int) -> dict:
        ""
        self._sp_close_open()
        spans = getattr(self, "spans", None) or []
        cuts = (getattr(self, "brk_i", None), getattr(self, "_diar_ambiguous_at", None))
        return {"spans": [dict(sp) for sp in spans], "nb": int(nb),
                "pending_cut": min((i for i in cuts if i is not None), default=None),
                "buf_pre": int(getattr(self, "buf_pre", 0))}

    def _sp_split(self, cut: int):
        ""
        self._sp_close_open()
        cut = max(0, min(int(cut), len(self.buf)))
        head, tail = [], []
        for sp in (getattr(self, "spans", None) or []):
            if sp["b1"] <= cut:
                head.append(sp)
            elif sp["b0"] >= cut:
                tail.append({"b0": sp["b0"] - cut, "b1": sp["b1"] - cut,
                             "t0": sp["t0"], "t1": sp["t1"],
                             "attr": sp["attr"]})
            else:
                times = list(getattr(self, "_buf_t", ()) or ())
                left, right = sp["t1"], sp["t0"]
                if len(times) == len(self.buf):
                    left = next((t for t in reversed(times[sp["b0"]:cut])
                                 if t is not None), left)
                    right = next((t for t in times[cut:sp["b1"]]
                                  if t is not None), right)
                head.append(dict(sp, b1=cut, t1=left))
                tail.append(dict(sp, b0=0, b1=sp["b1"] - cut, t0=right))
        self.spans = head
        return head, tail

    def _sp_install(self, spans, attr: str | None = None):
        ""
        out = []
        for sp in spans:
            d = dict(sp)
            if attr is not None:
                d["attr"] = attr
            out.append(d)
        self.spans = out
        self._sp_open = None
        self._own_b = max([sp["b1"] - 1 for sp in out
                           if sp["attr"] == "self"], default=-1)
        self._pend_b = max([sp["b1"] - 1 for sp in out
                            if sp["attr"] == "pend"], default=-1)

    def _sp_reattr(self, b_from: int, attr: str):
        ""
        for sp in (getattr(self, "spans", None) or []):
            if sp["b1"] > b_from:
                sp["attr"] = attr
        sp = getattr(self, "_sp_open", None)
        if sp is not None and sp["b1"] > b_from:
            sp["attr"] = attr

    def _sp_resolve_same(self):
        ""
        changed = False
        spans = getattr(self, "spans", None) or []
        for sp in reversed(spans):
            if sp["attr"] == "pend":
                sp["attr"] = "self"
                changed = True
            else:
                break
        sp = getattr(self, "_sp_open", None)
        if sp is not None and sp["attr"] == "pend":
            sp["attr"] = "self"
            changed = True
        if changed:
            self._own_b = max(getattr(self, "_own_b", -1), max(
                (s["b1"] - 1 for s in spans if s["attr"] == "self"),
                default=-1))

    @staticmethod
    def _span_info(snap, samples=None):
        """Best retained interval for voice checks and duration-only evidence."""
        info = {"src": "spans", "ok": False, "reason": "no_clean_span",
                "blocks": [], "secs": 0.0}
        spans = snap.get("spans") or ()
        nb = int(snap.get("nb") or 0)
        if samples is None:
            samples = min(nb, int(18 * SR / 512)) * 512
        win_b = min(nb, samples // 512, int(18 * SR / 512))
        off_blk = nb - win_b
        if win_b <= 0 or win_b * 512 != samples:
            info.update(src="spans", ok=False, reason="outside_window")
            return info
        # Intersect with the retained PCM first. Blocked ranges always win
        # over overlapping self labels, regardless of their order.
        pre = int(snap.get("buf_pre") or 0)
        owned = np.zeros(win_b, dtype=bool)
        blocked = np.zeros(win_b, dtype=bool)
        # A late diarization or pair boundary can point back into an
        # existing run. Unverified speech beyond it cannot teach the lock.
        cut = snap.get("pending_cut")
        if cut is not None:
            blocked[max(0, int(cut)-off_blk):] = True
        for sp in spans:
            lo = max(off_blk, pre, sp["b0"])
            hi = min(nb, sp["b1"])
            if lo < hi:
                mask = owned if sp["attr"] == "self" else blocked
                mask[lo-off_blk:hi-off_blk] = True
        # Silence may connect two breaths. Disputed audio always starts a
        # new candidate, including when it cuts through a longer interval.
        runs = []
        for pos in np.flatnonzero(owned & ~blocked).tolist():
            if (runs and pos - runs[-1][1] < Channel.SPAN_GAP_B
                    and (pos == runs[-1][1] or not blocked[runs[-1][1]:pos].any())):
                runs[-1][1] = pos + 1
            else:
                runs.append([pos, pos+1])
        if not runs:
            return info
        # An unvoiced gap between spans may stay in the PCM, but cannot
        # supply missing evidence. Prefer the most attributed blocks.
        cap = int(SPEAKER_WIN_S * SR / 512)
        count, lo, hi = max(
            ((int(owned[max(a,b-cap):b].sum()),max(a,b-cap),b) for a,b in runs),
            key=lambda item: item[0])
        secs = count * 512 / SR
        ok = secs >= SPEAKER_MIN_UTT
        info.update(ok=ok, reason="clean" if ok else "too_short",
                    blocks=[(lo+off_blk,hi+off_blk)], secs=round(secs, 3))
        return info

    def _enroll_sample(self, audio, snap, role, lang, prob):
        ""
        info = {"src": "legacy_tail", "ok": True, "reason": "",
                "blocks": [], "secs": 0.0}
        if audio is None or len(audio) == 0:
            info.update(ok=False, reason="no_audio")
            return None, info
        if snap is None:
            # Only direct callers without a snapshot use the legacy sample.
            info["reason"] = "no_spans"
            return audio[int(-SPEAKER_WIN_S * SR):], info
        info = Channel._span_info(snap, len(audio))
        if not info["ok"]:
            return None, info

        rl = (sess.staff_lang if role == "staff"
              else sess.cust_lang if role == "client" else None)
        if lang is not None and prob is not None and prob >= LANG_GATE \
                and rl and norm_lang(lang) != norm_lang(rl):
            info.update(src="spans", ok=False, reason="lang_conflict")
            return None, info
        start, end = info["blocks"][0]
        off_blk = int(snap["nb"]) - len(audio)//512
        return audio[(start-off_blk)*512:(end-off_blk)*512], info

    def _sp_trace(self):
        ""
        return {"spans": list(self.spans), "snap": self._sp_snap,
                "info": self._sp_last_info, "own_b": self._own_b,
                "pend_b": self._pend_b}

    def _mute_staff_wait(self, audio, voiced_s, spans=None):
        ""
        learn = speaker is not None and audio is not None \
            and self._staff_learn_ok()
        dlg_log(f"wait_client: staff speech ignored ({voiced_s:.1f} s)"
                + (", voice learned" if learn else ", voice not learned yet"))
        if learn:

            lang0 = norm_lang(getattr(self, "rec_lang", None)
                              or getattr(self, "last_lang", None))
            aud, sp_info = self._enroll_sample(audio, spans, "staff",
                                               lang0, 1.0)
            self._sp_last_info = sp_info
            if aud is None:
                dlg_log(f"wait_client: staff lesson deferred "
                        f"({self.utt_id}): {sp_info['reason']}")
            else:

                e0 = self._vc_embed(aud, True)
                if e0 is not None:
                    dur = len(aud) / SR
                    with sess.lock:
                        poison = self._lesson_poison("staff", e0)
                    if not poison:
                        Channel._enroll_voice(sess.voice["staff"], e0, dur,
                                              "staff")
                        self._push_enroll("staff", dur >= SPEAKER_MIN_UTT,
                                          dur)
        if self.shown:

            hub.broadcast({"type": "dropped", "id": self.utt_id})
        hub.broadcast({"type": "listen", "chan": "staff",
                       "id": self.utt_id, "on": False})

    @staticmethod
    def _bucket_of(v, e):
        ""
        gi, gs = -1, VOICE_ENROLL_SELF
        for k, c in enumerate(v.get("cent") or []):
            try:
                s = float(e @ c)
            except Exception:
                continue
            if s >= gs:
                gi, gs = k, s
        return gi

    @staticmethod
    def _enroll_voice(v, e, dur, role=None, *, vp_input=None):
        ""
        if dur < SPEAKER_MIN_UTT:
            return
        w = min(dur, 4.0)
        v.setdefault("grp", [])
        v.setdefault("cent", [])
        v.setdefault("bs", [])
        gi = Channel._bucket_of(v, e)
        if gi < 0:
            if role and v["cent"]:
                best = max((float(e @ c) for c in v["cent"]), default=0.0)
                dlg_log(f"voice: {role} lesson opens a new voice group "
                        f"(best sim={best:.2f} < "
                        f"{VOICE_ENROLL_SELF:.2f})")
            gi = len(v["cent"])
            nn = float(np.linalg.norm(e))
            v["cent"].append(e / nn if nn > 1e-9 else e)
            v["bs"].append(0.0)
        if role == "staff":

            if not v["acc"]:
                v["vp_input"] = vp_input
            elif v.get("vp_input") != vp_input:
                v["vp_input"] = None
        v["acc"].append(e * w)
        v["grp"].append(gi)
        v["bs"][gi] += dur
        v["s"] += dur
        v["w"] = float(v.get("w", 0.0)) + w
        if not v["bs"]:
            return
        win = max(range(len(v["bs"])),
                  key=lambda k: (v["bs"][k],
                                 sum(float(np.linalg.norm(x))
                                     for x, g in zip(v["acc"], v["grp"])
                                     if g == k)))
        if v["bs"][win] >= SPEAKER_ENROLL_S and v["w"] > 0:

            vecs = [x for x, g in zip(v["acc"], v["grp"]) if g == win]
            mean = _cluster_mean(vecs)
            if mean is None:
                tot = sum(float(np.linalg.norm(x)) for x in vecs)
                mean = np.sum(vecs, axis=0) / max(tot, 1e-9)
            nrm = float(np.linalg.norm(mean))
            if nrm > 1e-9:
                v["emb"] = mean / nrm
            if role and len(v["bs"]) > 1:
                secs = float(v["bs"][win])
                ngr = len(v["bs"])
                dlg_log(f"voice: {role} signature built from the loudest "
                        f"voice group ({secs:.1f} s of {ngr} groups)")
            v["acc"] = []
            v["grp"] = []
            v["cent"] = []
            v["bs"] = []
            v["s"] = 0.0
            v["w"] = 0.0

    @staticmethod
    def _blend_voice(v, e, w: float = 0.25, *, vp_input=None):
        ""
        if v.get("emb") is None:
            return
        try:
            if float(v["emb"] @ e) < VOICE_CLUSTER_SIM:
                return
        except Exception:
            pass
        m = (1.0 - w) * v["emb"] + w * e
        n = float(np.linalg.norm(m))
        if n > 1e-9:
            v["emb"] = m / n
            if v.get("vp_input") and v["vp_input"] != vp_input:
                v["vp_input"] = None

    @staticmethod
    def _voice_gate_ok(role, sim: float, dur: float = None,
                       soften: float = 0.0) -> bool:
        ""
        if dur is not None and dur < 1.0:
            return True
        n_known = sum(1 for rr in ("staff", "client")
                      if sess.voice[rr]["emb"] is not None)
        hard = (voice_gate.cap
                if n_known >= 2 and dur is not None
                and dur >= CONFIRM_MIN_S else None)
        ok, thr = voice_gate.allows(role, sim + float(soften), hard)
        if not ok:
            voice_gate.reject(role)
            dlg_log(f"voice gate: {role} rejected "
                    f"(sim={sim:.2f} thr={thr:.2f})")
        return ok

    def _release_rejected_silence(self, origin):
        """Rejected speech remains fenced. Its trailing VAD silence may
        already contain the client's answer on the opposite microphone.
        Trim only the matching primary reservation, never an accepted turn.
        """
        ac = getattr(self, "ac", None)
        rid = getattr(self, "_claim_rid", 0)
        span = getattr(self, "_claim_iv", None)
        if (not origin or origin.get("reason") != "too_short" or not rid or not span
                or not self.shared or self._aux_owned or not sess.staff_confirmed
                or not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or not sess.cust_lang or not asr_on_card()):
            return
        start, end = span
        last = self.last_voice
        here = self._turn_blk_src
        peer = "a" if here == "b" else "b"
        if (not start < last < end or end - last < SILENCE_END
                or ac.role_for_side(here) != "staff" or ac.role_for_side(peer) != "client"
                or not ac.sync_reliable(last, end)):
            return
        quality = ac.quality(last, end)
        near, other = quality[peer], quality[here]
        if (quality["best"] != peer or not near["ok"] or not other["ok"]
                or near["clipped"] or other["clipped"] or near["voiced"] < AC_SRC_MIN_FR
                or near["snr_db"] - near["penalty_db"] - other["snr_db"] < AC_SRC_GAIN_DB):
            return
        for i, row in enumerate(self._claims):
            if Channel._claim_row(row) == (start, end, "primary", rid):
                self._claims[i] = (start, last, "primary", rid)
                return

    def _verify_restored_staff(self, audio, snap, side, eng, lang, prob):
        """A whole short answer may be in the newly selected input's head.
        The head is never an enrollment span. Only compare one dense speech
        run with an existing lock, with independent pair and language support.
        """
        origin = getattr(self, "_onset_span", None)
        if (not origin or origin[0] != self.turn or not snap or not side or eng is None
                or not sess.active or not sess.staff_confirmed or sess.dialog_state != "open"
                or not self.shared or self._aux_owned or self.hidden or self.vis_dead
                or not sess.cust_lang or lang != sess.staff_lang or lang == sess.cust_lang
                or prob is None or prob < max(.85, LANG_GATE)
                or side.get("turn") != self.turn or side.get("tier") != "pair"
                or side.get("side") != "staff" or side.get("pair_side") != "staff"
                or (side.get("pair_conf") or 0.) < SIDE_TRANSLATE_CONF
                or any(side.get(k) for k in ("veto", "disputed", "pair_clock", "mixed_voice",
                                              "distant_staff", "inpspk_stale"))
                or snap.get("spans") or snap.get("pending_cut") is not None
                or snap.get("buf_pre") != origin[1] or audio is None
                or not (snap["nb"] == len(self._buf_v) == len(self._buf_t))
                or len(audio) != snap["nb"] * 512 or any(self._buf_v[origin[1]:])):
            return False
        flags = self._buf_v[:origin[1]]
        voiced = sum(flags)
        if not voiced or voiced * 512 < SR * max(SPEAKER_MIN_UTT, RESCUE_MIN_VOICED_S):
            return False
        lo, hi = flags.index(1), flags.rindex(1) + 1
        if voiced < .8 * (hi - lo) or bytes(Channel.SPAN_GAP_B) in flags[lo:hi]:
            return False
        proof, _ = Channel._embed_slices(audio[lo*512:hi*512], {}, eng.embed, SPEAKER_THR)
        with sess.lock:
            ref = sess.voice["staff"]["emb"]
            if ref is None or proof is None or not sess.active or not sess.staff_confirmed:
                return False
            return float(proof @ ref) >= max(SPEAKER_THR, voice_gate.threshold("staff") or 0.)

    def _staff_flip_ok(self, e, dur: float = None) -> bool:
        ""
        v = sess.voice["staff"]
        if v["emb"] is None:
            return True
        if e is None:
            return False
        if dur is not None and dur < 1.0:
            return True
        sim = float(e @ v["emb"])
        hard = (voice_gate.cap
                if dur is not None and dur >= CONFIRM_MIN_S
                and sess.voice["client"]["emb"] is not None else None)
        ok, thr = voice_gate.allows("staff", sim, hard)
        if not ok:
            voice_gate.reject("staff")
            dlg_log(f"voice gate: staff rejected on language flip "
                    f"(sim={sim:.2f} thr={thr:.2f})")
            if self._pend_voice is not None:
                self._pend_voice["voice_ok"] = False
        return ok

    def _follow_voice_on_drop(self, role):
        ""
        p = self._pend_voice
        self._pend_voice = None
        if not p or p["role"] != role or not p["voice_ok"]:
            return
        if p.get("utt") not in (None, self.utt_id):
            return
        if p.get("allow") is False:

            dlg_log(f"voice follow on drop refused: {role} allow=False — "
                    f"signature untouched")
            return
        v = sess.voice[role]
        if v["emb"] is None:
            return
        sim = float(p["e"] @ v["emb"])
        if sim < SPEAKER_BLEND_MIN:
            return
        self._blend_voice(v, p["e"], w=SPEAKER_BLEND_W)
        dlg_log(f"voice follow on drop: {role} (sim={sim:.2f})")

    def _lesson_poison(self, role, e):
        ""
        other = "client" if role == "staff" else "staff"
        v = sess.voice[other]["emb"]

        probes = [v] if v is not None else list(
            sess.voice[other].get("cent") or [])
        if not probes:
            return False
        xs = max(float(e @ c) for c in probes)
        if SPEAKER_ENROLL_X <= xs < SPEAKER_ENROLL_SAME:

            own = sess.voice[role]["emb"]
            role_lang = sess.staff_lang if role == "staff" else sess.cust_lang
            backs = (own is not None and float(own @ e) >= SPEAKER_THR
                     and role_lang and self.last_lang == role_lang
                     and self.last_prob >= LANG_GATE)
            if backs:
                dlg_log(f"voice lesson kept for {role}: resembles {other} "
                        f"(sim={xs:.2f}) but phrase is confidently {role}'s "
                        f"language and its own signature backs it")
                return False
            still = "" if v is not None else " (still learning)"
            dlg_log(f"voice lesson refused for {role}: phrase resembles "
                    f"{other}{still} but not identical (sim={xs:.2f}) "
                    f"— signature untouched")
            return True
        return False

    def _voice_evidence(self, role: str, dur: float, lang, prob: float) -> float:
        ""
        w = max(0.15, min(1.0, dur / max(1.0, SPEAKER_ENROLL_S)))
        if lang == sess.staff_lang and prob >= LANG_GATE:
            w += 0.15
        elif sess.cust_lang and lang == sess.cust_lang:
            w -= 0.15
        if self._witness_backs(role):
            w += 0.20
        elif self._rescue_soften() or getattr(self, "quiet_rescued", False):
            w -= 0.10
        return max(0.05, min(1.0, w))

    def _bump_conf(self, role: str, p: dict) -> None:
        ""
        v = sess.voice[role]
        w = 1.0 if role == "client" else self._voice_evidence(
            role, p.get("dur", 0.0), p.get("lang"), p.get("prob", 0.0))
        if v["n"] == 0:
            w *= VOICE_CONF_FIRST
        v["n"] += 1
        rate = (VOICE_CONF_RATE_C if role == "client"
                  else VOICE_CONF_RATE)
        v["conf"] = min(1.0, v["conf"] + (1.0 - v["conf"]) * w * rate)
        voice_gate.set_conf(role, v["conf"])

    def _apply_pend_voice(self, role):
        ""
        p = self._pend_voice
        self._pend_voice = None
        if not p or p["role"] != role:
            return
        if p.get("utt") not in (None, self.utt_id):
            return
        if p.get("allow") is False:

            dlg_log(f"voice apply refused: {role} allow=False — "
                    f"signature untouched")
            self._push_enroll(role, False, p["dur"], "lang_veto")
            return
        if role == "client" and not voice_client_on():

            self._push_enroll(role, False, p["dur"], "client_mem_off")
            return
        v = sess.voice[role]

        if getattr(self, "quiet_rescued", False):
            dlg_log(f"voice: {role} quiet-rescued — signature not moved")
            self._push_enroll(role, False, p["dur"], "quiet_rescued")
            return
        if getattr(self, "loud_rescued", False):

            dlg_log(f"voice: {role} loud-rescued — signature not moved")
            self._push_enroll(role, False, p["dur"], "loud_rescued")
            return

        if role == "staff" and not self._staff_learn_ok():
            self._push_enroll(role, False, p["dur"], "client_first")
            return
        if p["voice_ok"] and v["emb"] is not None:
            sim = float(p["e"] @ v["emb"])
            if sim >= SPEAKER_BLEND_MIN:
                self._blend_voice(v, p["e"], w=SPEAKER_BLEND_W, vp_input=p.get("vp_input"))

                self._bump_conf(role, p)
            else:

                self._bump_conf(role, p)
                dlg_log(f"voice: {role} accepted but only close "
                        f"(sim={sim:.2f}) — signature held")
            self._push_enroll(role, False, p["dur"])
        elif v["emb"] is None and p["allow"]:
            poison = self._lesson_poison(role, p["e"])
            if not poison:
                self._enroll_voice(v, p["e"], p["dur"], role, vp_input=p.get("vp_input"))
                self._bump_conf(role, p)
            self._push_enroll(role, p["dur"] >= SPEAKER_MIN_UTT
                              and not poison, p["dur"],
                              "lesson_poisoned" if poison else None)
        else:
            self._push_enroll(role, False, p["dur"], "not_confirmed")

    def _bind_commit(self):
        ""
        cand = getattr(self, "_bind_cand", None)
        self._bind_cand = None
        if not cand:
            return
        ch, role, conf = cand
        if self.bus.bind_from(ch, role, conf, DIAR_BIND_MIN):
            dlg_log(f"diar ch{ch} bound to {role} (conf={conf:.2f})")

    # ------------------------------------------------------------------
    def _split_tail(self, text: str, role: str, dur: float,
                    now: float) -> dict | None:
        ""
        ref = getattr(self, "split_prev", None)
        if not ref or self.sent_chain < 1:
            return None
        eid, _erole, when = ref
        if now - when > TAIL_MERGE_GAP_S:
            self.split_prev = None
            return None
        if _letters(text) > TAIL_MERGE_CHARS or dur > TAIL_MERGE_S:
            return None
        for e in reversed(list(sess.entries)[-4:]):
            if e.get("id") == eid:

                return e if e.get("role") == role else None
        return None

    @staticmethod
    def _staff_candidate_conflict(snap, voice, sample):
        """A short accepted turn may confirm the column before enrollment is complete."""
        if not snap or sample is None or voice.get("emb") is not None:
            return False
        centers = voice.get("cent") or ()
        if not centers or max(float(sample @ c) for c in centers) >= VOICE_CLUSTER_SIM:
            return False
        return not (snap.get("side") == "staff" and not snap.get("disputed")
                    and not snap.get("veto") and (snap.get("conf") or 0.) >= SIDE_TRANSLATE_CONF)

    def _distant_cardioid(self, snap):
        """Before enrollment, guard the gap after a translated staff reply."""
        ac = getattr(self, "ac", None)
        if (not snap or not isinstance(ac, PairEngine) or ac.profile != "dual_cardioid"
                or not sess.active or sess.dialog_state != "open" or not sess.cust_lang
                or speaker is None or sess.staff_confirmed or sess.voice["staff"]["emb"] is not None
                or getattr(self, "_aux_owned", False) or getattr(self, "quiet_rescued", False)
                or snap.get("disputed") or snap.get("pair_clock")
                or snap.get("turn") != self.turn or snap.get("t0") is None
                or not snap.get("t1") or snap["t1"] <= snap["t0"]):
            return False
        if not any(x.get("role") == "staff" and x.get("trans") and not x.get("no_xlate")
                   and not x.get("rev_dead") and str(x.get("id")) not in sess.dropped
                   for x in reversed(sess.entries)):
            return False
        return ac.between_cardioids(snap["t0"], snap["t1"])

    def _check_provisional_voice(self, snap, info, sample, *, store=None):
        """Short-lived contradiction check. Never routes, enrolls or confirms a voice.

        The first clearly located answer can be translated before the lock has a
        reference. A distant second voice must not become that reference merely
        because the first answer has now calibrated the microphones.
        """
        if snap and store is None:
            snap.pop("provisional_mismatch", None)
        ac = getattr(self, "ac", None)
        if (not snap or sample is None or not isinstance(ac, PairEngine)
                or ac.profile != "dual_omni" or not (info or {}).get("ok")
                or info.get("src") != "spans" or not sess.active or sess.staff_confirmed
                or sess.voice["staff"]["emb"] is not None or getattr(self,"_aux_iv",None)
                or getattr(self,"quiet_rescued",False) or snap.get("mixed_voice")
                or snap.get("disputed") or snap.get("veto") or snap.get("pair_clock")):
            return False
        ref = sess._staff_check
        if store is None and ref is None:
            return False
        t0, t1 = snap["t0"], snap["t1"]
        if store is not None:
            if (info.get("secs",0.) < max(2., SPEAKER_MIN_UTT)
                    or not ac.position_change(t0, t1, require_rise=True)):
                return False
            levels = ac.comparable_levels(t0, t1)
            if levels is not None:
                sess._staff_check = (store, t1, levels, sample.copy())
            return False
        uid, end, levels, other = ref
        if t0 < end or t0 - end > AUX_WIN_S or str(uid) in sess.dropped:
            if t0 >= end:
                sess._staff_check = None
            return False
        if (not float(sample @ other) < min(VOICE_CLUSTER_SIM, SPEAKER_THR - VIS_REJECT_MARGIN)
                or not any(x.get("id") == uid and x.get("trans") and x.get("prov")
                           and not x.get("rev_dead") and not x.get("no_xlate")
                           for x in reversed(sess.entries))):
            return False
        # This is a contradiction with a clean, recent answer. Even when
        # distance is uncertain the new voice cannot become the staff lock.
        # Keep the mark local to this turn. It cannot positively assign a role.
        snap["provisional_mismatch"] = True
        now = ac.comparable_levels(t0, t1)
        if now is None:
            return False
        # Both inputs must show attenuation. A small room reflection at
        # just one mic must not flip the result at the 5 dB boundary.
        drops = [a - b for a, b in zip(levels, now)]
        return len(drops) == 2 and min(drops) >= 3. and sum(drops) >= 10.

    def _first_staff_verdict(self, sp_info, lang, prob, e, snap=None):
        ""
        ev = []
        st = getattr(self, "stereo", None)
        if snap is None:

            snap = self._side_snapshot(
                float(getattr(self, "turn_cap", 0.0) or 0.0),
                time.monotonic(),
                int(getattr(self, "turn", 0) or 0))
        if snap.get("reply_only"):
            return False, ["reply-only"]

        w_role, w_wt = snap["stereo_role"], float(snap["stereo_w"] or 0.0)
        if w_role == "client" and w_wt >= float(BAL_WITNESS_W):

            dlg_log(f"first staff refuse ({self.role}): "
                    f"contrast-against w={w_wt:.3f} "
                    f"bar={float(BAL_WITNESS_W):.3f} t{snap['turn']} "
                    f"t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
            return False, ["contrast-against"]
        if w_role == "client" and w_wt > 0:
            dlg_log(f"first staff hint ({self.role}): contrast-weak "
                    f"w={w_wt:.3f} bar={float(BAL_WITNESS_W):.3f} "
                    f"t{snap['turn']}")
            ev.append("contrast-weak")
        if w_role == "staff" and (w_wt or 0.0) > 0:
            ev.append("contrast")
        if (lang is not None and prob is not None
                and norm_lang(lang) == norm_lang(sess.staff_lang)
                and prob >= LANG_GATE):
            ev.append("lang")

        _client_side = False
        if self.aux is not None:
            turn0 = getattr(self, "turn", 0)

            side, prov = snap["side"], snap["tier"]

            if snap.get("disputed"):
                dlg_log(f"first staff refuse ({self.role}): side-disputed "
                        f"for={len(snap.get('for') or [])} "
                        f"against={len(snap.get('against') or [])} "
                        f"t{turn0} t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
                return False, ["side-disputed"]

            if snap["veto"] is not None:
                _v = snap["veto"]
                dlg_log(f"first staff refuse ({self.role}): side-client "
                        f"tier={_v['tier']} conf={_v['conf']:.2f} "
                        f"t{turn0} t0={snap['t0']:.2f} t1={snap['t1']:.2f}")

                return False, [str(_v.get("code") or "side-client")]
            if side == "client":
                dlg_log(f"first staff hint ({self.role}): side-client-hint "
                        f"tier={prov} conf={float(snap['conf']):.2f} "
                        f"stale={snap['inpspk_stale']} t{turn0} "
                        f"t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
                ev.append("side-client-hint")

                _client_side = True
            if side == "staff":

                ev.append(f"cpu-side:{prov}/t{turn0}")

            base_pv = (prov or "none").split("+")[0]
            if (side == "staff" and base_pv in ("stereo", "level", "cold")
                    and lang is not None and prob is not None
                    and norm_lang(lang) == norm_lang(sess.staff_lang)
                    and float(prob or 0.0) >= LANG_GATE):
                ev.append("cpu-side")
        with sess.lock:
            vcl = sess.voice["client"]["emb"]
            vst = sess.voice["staff"]["emb"]
        is_client = False
        if e is None:

            ev.append("no-vp")
        else:
            if vst is not None and float(e @ vst) >= SPEAKER_THR:
                ev.append("voice-staff")
            if vcl is None:

                ev.append("no-vcl")
            elif float(e @ vcl) >= SPEAKER_THR:
                is_client = True
            else:
                ev.append("not-client")
        # Stereo.learn needs committed turns. Before the first one, use
        # the speech-level contrast against the session baseline on the
        # clean recent span. Silence at endpoint can reset stereo.witness().

        _bn = int(snap.get("bal_n", -1))
        if _bn < 0:
            _bn = int(getattr(self, "_bal_n", 0))
        if (st is not None and e is not None and not is_client
                and "lang" in ev and "contrast" not in ev
                and getattr(self, "aux", None) is not None
                and _bn >= 2
                and (sp_info or {}).get("ok") and sp_info.get("src") == "spans"):
            end = self._tref
            start = max(self.turn_cap, end - min(BAL_RECENT_S, float(sp_info.get("secs") or 0)))
            if end - start >= SPEAKER_MIN_UTT:
                side, weight = self._balance(
                    start, end, center=snap.get("bal"),
                    center_n=snap.get("bal_n"))
                if side == "staff" and weight >= BAL_WITNESS_W:
                    ev.append("contrast")
        sp = sp_info or {}
        if sp.get("ok") and float(sp.get("secs") or 0.0) >= SPEAKER_MIN_UTT:
            ev.append("sustained")

        need_sustained = sp.get("src") == "spans"
        has_voice = "lang" in ev or "voice-staff" in ev

        cpu_side = "cpu-side" in ev
        # Independent pair calibration + clean speech + language. Picking
        # the input with higher ASR quality never establishes identity.
        if (snap.get("two_positions") and snap.get("pair_side") == "staff"
                and e is not None and "sustained" in ev and "lang" in ev
                and not _client_side and not is_client and "contrast" not in ev):
            ev.append("contrast")
        if st is not None:

            strong = (has_voice
                      and ("contrast" in ev or "voice-staff" in ev
                           or "not-client" in ev or cpu_side)
                      and (not need_sustained or "sustained" in ev
                           or cpu_side)
                      and not is_client
                      and not _client_side)
        else:

            strong = (has_voice
                      and (not need_sustained or "sustained" in ev
                           or cpu_side)
                      and not is_client
                      and not _client_side)
        # A physical onset can locate a short answer for translation. With an
        # active voice lock it cannot replace a missing first voice sample.
        # An instantaneous level comparison can route a provisional translation
        # on bad clocks. It cannot authenticate the first speaker at that desk.
        if (strong and self.aux is not None and speaker is not None
                and snap.get("pair_clock") and "voice-staff" not in ev):
            return False, ev + ["pair-clock"]
        if (strong and self.aux is not None and need_sustained
                and speaker is not None and (e is None or "sustained" not in ev)):
            return False, ev + ["sample-pending"]
        return strong, ev

    def _clock_staff_voice(self, prior, uid, snap, info, det, prob, text, e):
        """Verify repeated, independent answers when clock scatter alone vetoed learning.

        Called under sess.lock after the ordinary identity and translation checks.
        Pending vectors cannot route, bind, advance the meter or reject speech.
        """
        v = sess.voice["staff"]
        p = self._pend_voice
        if (not snap or snap.get("pair_clock") != "unsync" or not snap.get("clock_voice")
                or not sess.active or sess.staff_confirmed or v["emb"] is not None or v["acc"]
                or sess.mic_profile != "dual_omni" or cpu_product_mode()
                or not self._staff_learn_ok() or sess.dialog_state != "open"
                or self.epoch != sess.epoch or not sess.cust_lang or sess.cust_lang == sess.staff_lang
                or det != sess.staff_lang or not (prob and prob >= max(.90, LANG_GATE))
                or not text_speaks(text, sess.staff_lang, sess.cust_lang)
                or not p or not p.get("allow") or p.get("role") != "staff"
                or p.get("utt") != uid or uid != self.utt_id or str(uid) in sess.dropped
                or e is None or p.get("e") is not e or p.get("lang") != det
                or not info or not info.get("ok") or info.get("src") != "spans"
                or info.get("reason") != "clean" or self.sent_chain
                or self.quiet_rescued or getattr(self, "loud_rescued", False)
                or getattr(self, "_aux_iv", None) or getattr(self, "_aux_owned", False)
                or snap["turn"] != self.turn or snap["side"] != "staff"
                or any(snap.get(k) for k in ("veto", "hint", "disputed", "mixed_voice",
                    "shift_only", "reply_only", "inpspk_stale", "provisional_mismatch"))):
            return None
        proof = snap["clock_voice"]
        mic = info.get("vp_input")
        t0, t1 = snap["t0"], snap["t1"]
        secs = min(info.get("secs", 0.), p["dur"], t1 - t0)
        if mic not in proof.inputs or not secs >= SPEAKER_MIN_UTT:
            return None
        key = (sess.epoch, sess.lang_rev, sess.staff_lang, sess.cust_lang,
               proof.near, mic, proof.generation, self._gap_n)
        sample = _ClockSample(uid, self.turn, t0, t1, key, proof, secs, e.copy())
        if prior and (key != prior[-1].key or t1 - prior[0].start > AUX_WIN_S
                      or self.turn <= prior[-1].turn or t0 <= prior[-1].end
                      or any(z.uid == uid or str(z.uid) in sess.dropped for z in prior)):
            prior = ()
        # Do not bootstrap from a nearby second speaker or a different position.
        if any(not float(e @ z.vector) >= max(VOICE_ENROLL_SELF, SPEAKER_THR)
               or abs(z.proof.delta - proof.delta) > 2 * self.ac.rel_db for z in prior):
            dlg_log("voice: clock sequence interrupted by voice or position change")
            return None
        samples = prior + (sample,)
        client = sess.voice["client"]
        refs = list(client["cent"])
        if client["emb"] is not None:
            refs.append(client["emb"])
        if any(not float(z.vector @ c) < SPEAKER_THR for c in refs for z in samples):
            return None
        total = sum(z.secs for z in samples)
        if not prior or total < SPEAKER_ENROLL_S:
            v["clock_pending"] = samples
            dlg_log(f"voice: clock verification pending ({len(samples)} answers)")
            return None
        merged = np.sum([z.vector * min(z.secs, 4.) for z in samples], axis=0)
        norm = float(np.linalg.norm(merged))
        if not np.isfinite(norm) or norm < 1e-9:
            return None
        merged /= norm
        if any(float(merged @ c) >= SPEAKER_THR for c in refs):
            return None
        dlg_log(f"voice: clock verification passed ({len(samples)} answers)")
        ref = proof._replace(delta=min(z.proof.delta for z in samples),
                             near_db=min(z.proof.near_db for z in samples))
        return dict(p, e=merged, dur=total, vp_input=mic, clock_ref=ref)

    def _clock_background(self, snap, info, e):
        """With a jitter-verified lock, recheck only borderline, unlocated voices."""
        v = sess.voice["staff"]
        ref = v.get("clock_ref")
        if (ref is None or v["emb"] is None or e is None or not info
                or snap.get("pair_clock") != "unsync" or snap.get("side")
                or snap.get("pair_side") or snap.get("turn") != self.turn
                or info.get("vp_input") != v.get("vp_input") or not v.get("vp_input")
                or not info.get("ok") or info.get("secs", 0.) < CONFIRM_MIN_S
                or float(e @ v["emb"]) >= min(VOICE_ENROLL_SELF, SPEAKER_THR + VIS_REJECT_MARGIN)):
            return False
        return self.ac.clock_background(snap["t0"], snap["t1"], ref)

    def _staff_translate_gate(self, sp_info, lang, prob, e, snap=None):
        ""
        ev = []

        if getattr(self, "aux", None) is None:
            return False, ev
        turn0 = getattr(self, "turn", 0)
        if snap is None:
            snap = self._side_snapshot(
                float(getattr(self, "turn_cap", 0.0) or 0.0),
                time.monotonic(),
                int(turn0 or 0))

        side, prov = snap["side"], snap["tier"]
        base = (prov or "none").split("+")[0]

        if snap.get("disputed"):
            dlg_log(f"tx refuse ({self.role}): t{turn0} side-disputed "
                    f"for={len(snap.get('for') or [])} "
                    f"against={len(snap.get('against') or [])} "
                    f"t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
            self._tx_refuse(["side-disputed"])
            return False, ["side-disputed"]
        if snap["veto"] is not None:
            _v = snap["veto"]
            _code = str(_v.get("code") or "side-client")
            dlg_log(f"tx refuse ({self.role}): t{turn0} {_code} "
                    f"tier={_v['tier']} conf={_v['conf']:.2f} "
                    f"t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
            self._tx_refuse([_code])
            return False, [_code]
        if base == "shift" and not snap.get("staff_text"):
            return False, ["unverified-shift"]
        if side == "client":
            dlg_log(f"tx hint ({self.role}): t{turn0} side-client-hint "
                    f"tier={base} conf={float(snap['conf']):.2f} "
                    f"stale={snap['inpspk_stale']} "
                    f"t0={snap['t0']:.2f} t1={snap['t1']:.2f}")
        conf = float(snap["conf"] or 0.0)
        if conf <= 0.0:
            conf = {"stereo": 0.6, "pair": 0.6, "level": 0.6,
                    "calib": 0.5, "cold": 0.6}.get(base, 0.0)
        summed = False
        if side != "staff":

            ps, pc = snap["pair_side"], float(snap["pair_conf"] or 0.0)
            if ps is not None:

                tside, tconf, treason, tbase = ps, pc, "pair", "pair"
            else:
                if isinstance(getattr(self, "ac", None), PairEngine):
                    tside, tconf, treason = self._cpu_turn_evidence(turn0, snap["t0"], snap["t1"])
                else:
                    tside, tconf, treason = self._cpu_turn_evidence(turn0)
                tbase = "turn"
            if tside == "staff" and tconf >= SIDE_TRANSLATE_CONF:
                side, conf, base = "staff", tconf, tbase

                self._side_record("staff", tbase, tconf, turn0)
            elif tside == "client" and tconf >= SIDE_TRANSLATE_CONF:

                self._tx_refuse([f"side-turn:{treason}"])
                return False, ev + [f"side-turn:{treason}"]
            elif (snap.get("position_change") and snap.get("staff_text")
                  and (e is None or snap.get("shift_only"))):
                # Enough speech for translation, no safe voice sample for enrollment.
                side, conf, base, summed = "staff", 1.0, "shift", True
                ev.append("position-only")
            elif self._tx_positive_grounds(sp_info, lang, prob):

                side, conf, base, summed = "staff", 1.0, "sum", True
            else:
                self._tx_refuse([f"side-silent:{treason}"])
                return False, ev + [f"side-silent:{treason}"]
        if summed and snap.get("distant_staff"):
            self._tx_refuse(["distant-staff"])
            return False, ["distant-staff"]
        if conf < SIDE_TRANSLATE_CONF and not summed:

            if snap.get("reply_only") == "pause" and side == "staff":
                ev.append("same-voice-across-pause")
            elif self._tx_positive_grounds(sp_info, lang, prob):
                side, conf, base, summed = "staff", 1.0, "sum", True
            else:
                self._tx_refuse([f"side-weak:{base}/t{turn0}"])
                return False, [f"side-weak:{base}/t{turn0}"]
        if not (lang is not None and prob is not None
                and norm_lang(lang) == norm_lang(sess.staff_lang)
                and float(prob or 0.0) >= LANG_GATE):
            self._tx_refuse(["lang"])
            return False, ["lang"]
        with sess.lock:
            vcl = sess.voice["client"]["emb"]
        if e is not None and vcl is not None \
                and float(e @ vcl) >= SPEAKER_THR:
            self._tx_refuse(["voice-client"])
            return False, ["voice-client"]
        st = getattr(self, "stereo", None)
        if st is not None:

            w_role, w_wt = snap["stereo_role"], float(snap["stereo_w"] or 0.0)
            if w_role == "client" and w_wt >= float(BAL_WITNESS_W):
                dlg_log(f"tx refuse ({self.role}): t{turn0} contrast-against "
                        f"w={w_wt:.3f} bar={float(BAL_WITNESS_W):.3f}")
                self._tx_refuse(["contrast-against"])
                return False, ["contrast-against"]
            if w_role == "client" and w_wt > 0:
                dlg_log(f"tx hint ({self.role}): t{turn0} contrast-weak "
                        f"w={w_wt:.3f} bar={float(BAL_WITNESS_W):.3f}")

        _dif_dbg = {} if AC_DIFFUSE_DEBUG else None
        if self._pair_diffuse(_dif_dbg):
            if AC_DIFFUSE_DEBUG:
                dlg_log(f"diffuse: {_dif_dbg} -> 1")
            self._tx_refuse(["side-diffuse"])
            ev.append("side-diffuse")
            return False, ev
        if AC_DIFFUSE_DEBUG:
            dlg_log(f"diffuse: {_dif_dbg} -> 0")
        ev.append(f"side:{base}/t{turn0}")
        return True, ev

    def _prov_register(self, entry_id, text, role, lang, prob, ev=None):
        ""
        entry = {"id": entry_id, "role": role, "orig": text,
                 "seq": _next_turn_seq(), "lang": lang,
                 "prob": float(prob or 0.0),
                 "trans": None, "trans_lang": None, "draft": False,
                 "prov": True,
                 "prov_ev": [str(x) for x in (ev or [])][:8]}

        aux_iv = getattr(self, "_aux_iv", None)
        _ivp = aux_iv or getattr(self, "_claim_iv", None)
        if (isinstance(_ivp, (tuple, list)) and len(_ivp) == 2
                and float(_ivp[1]) > float(_ivp[0])):
            entry["src"] = "aux" if aux_iv else "asr"
            entry["interval"] = (float(_ivp[0]), float(_ivp[1]))
        sess.entries.append(entry)
        try:
            sess.prov_refs.append((entry_id, text, lang))
        except Exception:                       # noqa: BLE001
            pass
        self._last_entry = entry
        return entry

    # ------------------------------------------------------------------
    def finish_utt(self, text, lang, prob, role=None, audio=None,
                   dur: float = 0.0, spans=None):
        role = role or self.role
        entry_id = self.utt_id

        self._stage_mark("asr_done", getattr(self, "_tref", None)
                         or time.monotonic())
        if text and text.strip():

            hist = getattr(self, "_own_done", None)
            if hist is not None:
                hist.append(text)

        lang_rev0 = sess.lang_rev
        self._pend_voice = None

        self._bind_cand = None

        self._flip = None
        if getattr(self, "closed_id", None) == entry_id:

            self.closed_id = None
            dlg_log(f"final: bubble {entry_id} closed by hand — dropped")
            hub.broadcast({"type": "dropped", "id": entry_id})
            hub.broadcast({"type": "listen", "chan": self.role,
                           "id": entry_id, "on": False})
            return

        if getattr(self, "_sess_epoch", sess.epoch) != sess.epoch:
            dlg_log(f"final: сессия сменилась — пузырь {entry_id} не "
                    f"коммитим")
            return
        e = None
        sp_info = None

        #

        #

        #

        if sess.dialog_state == "wait_client":

            if getattr(sess, "lang_mode", "auto") == "manual" \
                    and sess.cust_lang:
                if sess.lang_rev != lang_rev0:

                    dlg_log(f"wait_client: язык сменился во время фразы "
                            f"{entry_id} — коммит устарел")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                ok = _manual_opening(text, lang, prob, dur)
                if not ok:
                    dlg_log(f"wait_client manual: drop ({dur:.1f} s, "
                            f"det={lang}, prob={prob:.2f}, "
                            f"pin={sess.cust_lang})")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                with sess.lock:
                    sess.dialog_state = "open"
                    sess.short_drops = 0
                role = "client"

                pin = getattr(self, "rec_lang", None)
                if pin and norm_lang(pin) != sess.cust_lang:
                    self.rec_lang = None
                dlg_log(f"wait_client manual: {sess.cust_lang} подтверждён "
                        f"({dur:.1f} s, prob={prob:.2f}) — диалог открыт, "
                        f"язык не меняется")
                hub.broadcast({"type": "dialog", "state": "open"})
            else:
                good = (dur >= MIN_FIRST_S and lang in supported_langs()
                        and prob >= MIN_FIRST_CONF
                        and (lang != sess.staff_lang or lang == sess.cust_lang)

                        and not (confused(lang, sess.staff_lang)
                                 and prob < LANG_GATE)

                        and self._auto_lock_ok(lang, prob, dur, text))
                if not good:
                    dlg_log(f"wait_client: drop ({dur:.1f} s, det={lang}, "
                            f"prob={prob:.2f})")

                    if (isinstance(asr, asr_tiny.TinyASR) and dur >= MIN_FIRST_S
                            and lang and lang != sess.staff_lang):
                        self._offer_tiny_languages(lang_rev0, audio, dur)
                    short_only = self._short_only_drop(lang, prob, dur, text)
                    if short_only and not getattr(self, "_tiny_asked", False):
                        sess.short_drops += 1
                        dlg_log(f"wait_client: короткая фраза #{sess.short_drops} "
                                f"({dur:.1f} с) — подсказка «говори длиннее»")
                        if sess.short_drops >= 2:
                            notice("speak_longer")
                    hub.broadcast({"type": "dropped", "id": entry_id,
                                   **({"reason": "short"} if short_only else {})})
                    return
                with sess.lock:

                    if sess.lang_rev != lang_rev0 or getattr(self, "_sess_epoch", sess.epoch) != sess.epoch:
                        dlg_log(f"wait_client: язык сменился во время фразы "
                                f"{entry_id} — коммит устарел")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return
                    sess.cust_lang = lang
                    sess.lang_suggestions = ()
                    sess.tiny_opening = None
                    sess.lang_rev += 1
                    sess.short_drops = 0
                hint_save(lang)
                _asr_currency_words()
                sess.dialog_state = "open"
                role = "client"
                pinned = getattr(self, "rec_lang", None)
                if pinned and pinned != lang:

                    dlg_log(f"lock pin ({self.utt_id}): пузырь был в пине "
                            f"{pinned} \u2192 читаем в {lang}")
                    self.rec_lang = lang
                dlg_log(f"unlocked: client language locked to {lang} "
                        f"({dur:.1f} s, prob={prob:.2f})")
                hub.broadcast({"type": "dialog", "state": "open"})
                hub.broadcast({"type": "lang", "lang": lang, "auto": True,
                               "session": getattr(self, "_sess_epoch", sess.epoch),
                               "rev": sess.lang_rev, "locked": _language_locked()})

        db = None
        if STAFF_LOUD and self.shared and sess.cust_lang is not None:
            db = _seg_db(audio)
            if db is not None and lang == sess.staff_lang \
                    and dur >= STAFF_LOUD_MIN_S:
                cls = sess.mic_class_eff
                thr, margin, why = _loud_gate_state(cls)
                if thr is not None and db < thr:

                    tilt = tilt_db(audio)
                    v = loud_verdict(db, thr, tilt, TILT_RESCUE_DB.get(cls))
                    t_s = "нет" if tilt is None else f"{tilt:+.1f} дБ"
                    if v == "drop":
                        _loud_bg_add(db)
                        with _LVL_LOCK:
                            bg = _STAFF_LVL["bg"]
                        dlg_log(f"loud gate: {db:.1f} dB тише порога "
                                f"{thr:.1f} ({why}, запас {margin:.1f} dB, "
                                f"фон {bg:.1f} dB, наклон {t_s}, профиль "
                                f"{cls}) — drop {entry_id}")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return
                    dlg_log(f"loud gate: {db:.1f} dB тише порога {thr:.1f} "
                            f"({why}, запас {margin:.1f} dB), но наклон "
                            f"{t_s} — тембр близкий, пускаем "
                            f"без выброса ({entry_id})")

        pair = (norm_lang(sess.staff_lang), norm_lang(sess.cust_lang))
        third = lang is not None and norm_lang(lang) not in pair
        relisten_ran = False
        latin_case = (lang is None
                      or norm_lang(lang) == norm_lang(pair[1])) \
            and latin_intrusion(text, pair)
        if (sess.cust_lang is not None and (third or latin_case)
                and audio is not None and asr is not None
                and getattr(asr, "available", True)

                and len(audio) / SR <= RELISTEN_MAX_S):
            det0, p0 = lang, prob
            got = None
            relisten_ran = True

            strict = norm_lang(lang) in (norm_lang(pair[0]), norm_lang(pair[1]))
            try_langs = list(dict.fromkeys(
                ([norm_lang(lang)] if strict else [])
                + [norm_lang(pair[0]), norm_lang(pair[1])]))
            for iso in try_langs:
                alt = next((x for x in try_langs if x != iso), None)
                t2, i2, _p2 = _asr_tr(audio, iso, getattr(self, "cap", None))

                if not ((t2 or "").strip() and (i2 is None or i2 == iso)
                        and not text_lang_conflict(
                            t2, (sess.staff_lang, sess.cust_lang))
                        and not text_garbage(t2)):
                    continue
                if strict and alt and not text_speaks(t2, iso, alt):
                    dlg_log(f"hard lang gate: {iso} переслушал текст НЕ своим "
                            f"алфавитом — не принимаем ({entry_id})")
                    continue
                got = (t2.strip(), norm_lang(iso))
                break
            if got:
                dlg_log(f"hard lang gate: det={det0}/{p0:.2f} -> "
                        f"relistened as {got[1]}")
                text, lang, prob = got[0], got[1], 1.0

                if (STAFF_LOUD and self.shared and sess.cust_lang is not None
                        and got[1] == sess.staff_lang
                        and dur >= STAFF_LOUD_MIN_S):
                    if db is None:
                        db = _seg_db(audio)
                    if db is not None:
                        cls = sess.mic_class_eff
                        thr, margin, why = _loud_gate_state(cls)
                        if thr is not None and db < thr:

                            tilt = tilt_db(audio)
                            v = loud_verdict(db, thr, tilt,
                                             TILT_RESCUE_DB.get(cls))
                            t_s = "нет" if tilt is None else f"{tilt:+.1f} дБ"
                            if v == "drop":
                                _loud_bg_add(db)
                                with _LVL_LOCK:
                                    bg = _STAFF_LVL["bg"]
                                dlg_log(f"loud gate (relisten): {db:.1f} dB "
                                        f"тише порога {thr:.1f} ({why}, "
                                        f"запас {margin:.1f} dB, фон "
                                        f"{bg:.1f} dB, наклон {t_s}, профиль "
                                        f"{cls}) — drop {entry_id}")
                                hub.broadcast({"type": "dropped",
                                               "id": entry_id})
                                return
                            dlg_log(f"loud gate (relisten): {db:.1f} dB "
                                    f"тише порога {thr:.1f}, но наклон {t_s} "
                                    f"— пускаем вместо выброса ({entry_id})")
            else:
                dlg_log(f"hard lang gate drop: det={det0}/{p0:.2f} "
                        f"({dur:.1f} s) — на двух языках не слышно ничего")
                hub.broadcast({"type": "dropped", "id": entry_id})
                return

        voice_ok = False
        eng = speaker

        _snap_pre = None
        flip_probe = None
        # CPU has no voice model. Its final and its translation gate must
        # still use the same capture interval, even if decoding ran late.
        if (getattr(self, "aux", None) is not None and sess.active
                and ((eng is not None and audio is not None)
                     or (cpu_product_mode() and sess.mic_profile == "dual_omni"))):

            _t0s, _t1s = getattr(self, "_aux_iv", None) or (
                float(getattr(self, "turn_cap", 0.0) or 0.0),
                float(self._chunk_time(len(getattr(self, "buf", ())))
                      or getattr(self, "_tref", 0.0) or time.monotonic()))
            _snap_pre = self._side_snapshot(
                _t0s, _t1s,
                int(getattr(self, "turn", 0) or 0),
                bal=getattr(self, "_bal", None),
                bal_n=getattr(self, "_bal_n", None))
        self._side_snap_pre = _snap_pre
        # A relative displacement from a single client position cannot override
        # an independently routed staff turn. Otherwise enrollment sees a false
        # language conflict before the provisional staff policy can verify it.
        if (role == "client" and _snap_pre and _snap_pre.get("tier") == "shift"
                and getattr(self, "resolved", None) == "staff"
                and lang == sess.staff_lang and sess.cust_lang and lang != sess.cust_lang
                and prob is not None and prob >= max(.85, LANG_GATE)
                and text_speaks(text, sess.staff_lang, sess.cust_lang)):
            role = "staff"
        if (eng is not None and audio is not None
                and sess.active):

            aud, sp_info = self._enroll_sample(audio, spans, role, lang, prob)
            # Re-select only the trusted interval, even if the whole phrase
            # exceeds the PCM ring. Never promote quarantined or mixed audio.
            # If the source suggests a customer but its language is staff,
            # _enroll_sample correctly forbids a customer lesson. A later
            # language flip must still verify an existing staff lock. Use
            # only a clean span and keep the check out of training/routing.
            probe_only = (aud is None and role == "client" and sess.cust_lang and self.shared
                          and sp_info.get("reason") == "lang_conflict"
                          and lang == sess.staff_lang and lang != sess.cust_lang
                          and sess.voice["staff"]["emb"] is not None)
            if probe_only:
                aud, check_info = self._enroll_sample(audio, spans, "staff", lang, prob)
            else:
                check_info = sp_info
            if (aud is not None and check_info.get("ok") and check_info.get("blocks")
                    and check_info.get("src") == "spans" and spans
                    and len(getattr(self, "_buf_t", ()) or ()) == spans.get("nb")):
                end_block = check_info["blocks"][-1][1]
                alt = Channel._asr_input(self, aud, end_block)
                mic = getattr(self, "_turn_blk_src", None)
                if (mic in ("a", "b") and getattr(sess, "mic_profile", None) == "dual_omni"
                        and getattr(self, "aux", None) is not None
                        and not getattr(self, "_aux_owned", False)
                        and not getattr(self, "_aux_iv", None)):

                    check_info["vp_input"] = mic if alt is aud else ("b" if mic == "a" else "a")
                if alt is not aud:
                    aud = alt
                    dlg_log(f"voice aligned ({entry_id}): clean span on clearer input")
            self._sp_last_info = sp_info
            if aud is None:
                e = None
                if (role == "staff" and sp_info.get("reason") == "too_short"
                        and Channel._opening_staff(self, lang, prob, text)
                        and Channel._paused_reply_matches(self, audio, spans, _snap_pre, eng)):
                    self._side_snap_pre = dict(_snap_pre, reply_only="pause")
                    dlg_log(f"first reply ({entry_id}): consistent voice across pause")
                dlg_log(f"voice sample deferred ({entry_id}): "
                        f"{sp_info['reason']} — урок не записан, "
                        f"верификация по смешанному звуку не делалась")
            else:
                _embs = {r: v["emb"] for r, v in sess.voice.items()
                         if v["emb"] is not None}
                e, _ = self._embed_slices(aud, _embs, eng.embed,
                                          SPEAKER_THR,
                                          deep=(sp_info["src"]
                                                == "legacy_tail"))
                if probe_only:
                    if e is not None and check_info.get("src") == "spans" and check_info.get("ok"):
                        flip_probe = (e, len(aud) / SR)
                    e = None
            if e is not None:
                dur = len(aud) / SR
                with sess.lock:
                    if self.diar is not None:
                        r = self._route_final_v2(e, lang, prob, dur,
                                                 text)
                        if r is None:
                            return
                        role, voice_ok = r
                    elif not self.shared:

                        v = sess.voice[role]

                        if role == "staff":
                            vcl = sess.voice["client"]
                            if vcl["emb"] is not None and \
                                    float(e @ vcl["emb"]) >= SPEAKER_THR:
                                dlg_log("staff mic heard the client "
                                        "(crosstalk) — dropped")
                                hub.broadcast({"type": "dropped",
                                               "id": entry_id})
                                return
                        if v["emb"] is None:
                            self._pend_voice = {"role": role, "e": e,
                                                "dur": dur,
                                                "voice_ok": False,
                                                "allow": True}
                        else:
                            sim = float(e @ v["emb"])
                            soften = self._rescue_soften()
                            if sim >= SPEAKER_THR and \
                                    self._voice_gate_ok(role, sim, dur,
                                                        soften):
                                voice_ok = True

                                self._pend_voice = {"role": role, "e": e,
                                                    "dur": dur,
                                                    "voice_ok": True,
                                                    "allow": True}
                            else:
                                dlg_log(f"final: {role} mic heard someone "
                                        f"else — dropped (sim={sim:.2f})")
                                hub.broadcast({"type": "dropped",
                                               "id": entry_id})
                                return
                    else:

                        vs, vc = sess.voice["staff"], sess.voice["client"]
                        sims = {}
                        if vs["emb"] is not None:
                            sims["staff"] = float(e @ vs["emb"])
                        if vc["emb"] is not None:
                            sims["client"] = float(e @ vc["emb"])

                        if (sims and max(sims.values()) < SPEAKER_THR
                                and lang is not None and prob >= LANG_GATE
                                and lang not in (sess.staff_lang,
                                                 sess.cust_lang)
                                and not confused(lang, sess.staff_lang)):
                            dlg_log(f"unknown voice + third language: "
                                    f"det={lang} prob={prob:.2f} "
                                    f"sim={max(sims.values()):.2f}")
                            hub.broadcast({"type": "dropped", "id": entry_id})
                            return
                        if len(sims) == 2:

                            best = self._voice_verdict(lang, prob, sims, dur)
                            if best is not None and \
                                    self._voice_gate_ok(best, sims[best],
                                                        dur,
                                                        self._rescue_soften()):
                                role, voice_ok = best, True

                                self._pend_voice = {"role": best, "e": e,
                                                    "dur": dur,
                                                    "voice_ok": True,
                                                    "allow": True}
                            else:

                                if (STAFF_LOUD and db is not None
                                        and lang == sess.staff_lang):
                                    _loud_bg_add(float(db))
                                dlg_log(f"final: neither known voice matches "
                                        f"— stranger dropped (det={lang}/"
                                        f"{prob:.2f}, sim="
                                        f"{max(sims.values()):.2f})")
                                hub.broadcast({"type": "dropped",
                                               "id": entry_id})
                                return
                        elif sims and max(sims.values()) >= SPEAKER_THR:

                            role = ("staff" if sims.get("staff", -1.0)
                                    >= sims.get("client", -1.0) else "client")
                            if self._voice_gate_ok(role, sims[role], dur,
                                                   self._rescue_soften()):
                                voice_ok = True
                                self._pend_voice = {"role": role, "e": e,
                                                    "dur": dur,
                                                    "voice_ok": True,
                                                    "allow": True}
                            else:
                                dlg_log(f"final: {role} voice failed strict "
                                        f"gate — dropped (det={lang}/"
                                        f"{prob:.2f})")
                                hub.broadcast({"type": "dropped",
                                               "id": entry_id})
                                return
                        elif staff_hint(lang, prob, sess.staff_lang):
                            role = "staff"

                        elif (sims and vc["emb"] is not None
                              and sims["client"] < SPEAKER_THR - SPEAKER_NOT):

                            role = "staff"
                        elif (time.monotonic() < sess.staff_tail_until
                              and lang != sess.cust_lang):

                            role = "staff"
                        else:
                            role = "client"

                        if self._pend_voice is None:
                            allow = bool(
                                (role == "staff"
                                 and not (lang is not None and prob >= 0.55
                                          and lang != sess.staff_lang
                                          and not confused(lang,
                                                           sess.staff_lang)))
                                or (role == "client"
                                    and (sess.cust_lang is None or not lang
                                         or lang == sess.cust_lang)))
                            self._pend_voice = {"role": role, "e": e,
                                                "dur": dur,
                                                "voice_ok": False,
                                                "allow": allow}

                vfin = sess.voice[role]
                if (vfin["emb"] is not None and not voice_ok
                        and not self._voice_gate_ok(
                                role, float(e @ vfin["emb"]), dur,
                                self._rescue_soften())):

                    if self._partner_voice_ok(role, float(e @ vfin["emb"]), dur):
                        self.quiet_rescued = True
                        self.partner_backed = True
                        dlg_log(f"final: {role} chosen without voice proof, "
                                f"strict gate said no — но второй микрофон "
                                f"слышит эту речь явно громче, пускаем, "
                                f"подпись не учим")
                    else:
                        self._pend_voice = None
                        dlg_log(f"final: {role} chosen without voice proof, "
                                f"strict gate said no — dropped")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return

        if (e is None and role == "staff"
                and sess.voice["staff"]["emb"] is not None
                and sess.active):
            self._pend_voice = self._bind_cand = None
            if not (sp_info and sp_info.get("reason") == "no_clean_span"
                    and Channel._verify_restored_staff(self, audio, spans, _snap_pre,
                                                       eng, lang, prob)):
                Channel._release_rejected_silence(self, sp_info)
                dlg_log(f"final: staff enrolled but voice verification missing "
                        f"({entry_id}) — staff column not authorized, dropped")
                hub.broadcast({"type": "dropped", "id": entry_id})
                return

        if (not self.shared and sess.cust_lang is not None
                and prob >= LANG_GATE):
            col = self._col_of_lang(lang)
            if col is not None and col != role and not self._witness_backs(self.role):
                dlg_log(f"final: {lang} на канале {self.role} — чужой язык "
                        f"не попадает в колонку (свидетель: "
                        f"{self._witness()[0] or 'молчит'})")
                if role == "staff":
                    self._pend_voice = self._bind_cand = None
                else:
                    self._follow_voice_on_drop(role)
                hub.broadcast({"type": "dropped", "id": entry_id})
                return

        detected = None
        det = lang

        def wrong_lang_drop(own):
            ""
            dlg_log(f"wrong language: role={role} det={lang} "
                    f"prob={prob:.2f} own={own}")
            if (self._pend_voice and role == "client" and lang
                    and prob >= LANG_GATE and lang == sess.staff_lang):
                self._pend_voice["voice_ok"] = False

            self._follow_voice_on_drop(role)
            hub.broadcast({"type": "dropped", "id": entry_id})
        with sess.lock:
            # Voice inference may finish after the operator pressed X or Stop.
            # Recheck before updating history, speaker identity or diarization.
            if (str(entry_id) in sess.dropped
                    or getattr(self, "_sess_epoch", sess.epoch) != sess.epoch):
                self._pend_voice = None
                self._bind_cand = None
                return
            if role == "staff":
                # Keep the ASR tag until the source check, even at low confidence.
                if (lang and prob >= 0.90 and lang != sess.staff_lang
                        and lang != sess.cust_lang
                        and not confused(lang, sess.staff_lang)
                        and not confused(lang, sess.cust_lang)):
                    dlg_log(f"staff third-language drop: det={lang} "
                            f"prob={prob:.2f}")
                    # Only a speaker already verified by voice can be followed
                    # here. The guest language is excluded by the condition above.
                    self._follow_voice_on_drop(role)
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
            elif sess.cust_lang is None:

                if (lang in supported_langs() and prob >= LOCK_CONF and lang != sess.staff_lang
                        and self._auto_lock_ok(lang, prob, dur, text)):
                    sess.cust_lang = lang
                    sess.lang_suggestions = ()
                    sess.tiny_opening = None
                    hint_save(lang)
                    _asr_currency_words()
                    detected = lang
                elif lang == sess.staff_lang:

                    if e is None or self._staff_flip_ok(e, dur):
                        role = "staff"
                    else:
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return
            elif voice_ok:

                if (e is not None and self.shared
                        and sess.cust_lang != sess.staff_lang
                        and ((lang == sess.staff_lang
                              and prob >= LANG_GATE)
                             or (text and sess.cust_lang
                                 and text_speaks(text, sess.staff_lang,
                                                 sess.cust_lang)))
                        and self._staff_flip_ok(e, dur)):
                    dlg_log(f"final: voice said client, phrase is staff "
                            f"language — staff column (det={lang}/"
                            f"{prob:.2f})")
                    role, voice_ok = "staff", False
                    self._pend_voice = {"role": "staff", "e": e,
                                        "dur": dur, "voice_ok": False,
                                        "allow": True}

                    self._flip = det
                elif lang and lang != sess.cust_lang:
                    if prob >= LANG_GATE:
                        wrong_lang_drop(sess.cust_lang)
                    else:
                        dlg_log(f"low-conf drop: det={lang} "
                                f"prob={prob:.2f} cust={sess.cust_lang}")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                else:
                    lang = sess.cust_lang
            else:

                if lang and lang != sess.cust_lang:
                    if lang == sess.staff_lang:

                        check, seconds = flip_probe or (e, dur if e is not None else None)
                        if ((check is not None or sess.voice["staff"]["emb"] is not None)
                                and not self._staff_flip_ok(check, seconds)):
                            self._bind_cand = None
                            wrong_lang_drop(sess.cust_lang)
                            return
                        role = "staff"
                    elif prob < LANG_GATE:

                        dlg_log(f"low-conf drop: det={lang} "
                                f"prob={prob:.2f} cust={sess.cust_lang}")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return
                    else:

                        wrong_lang_drop(sess.cust_lang)
                        return
                else:
                    lang = sess.cust_lang

            if sess.cust_lang is not None and text_lang_conflict(
                    text, (sess.staff_lang, sess.cust_lang), FOREIGN_MIN):
                ok, why = self._foreign_proof(det, prob, e)
                if ok or not FOREIGN_EVIDENCE:
                    dlg_log(f"final text gate: drop {entry_id} — письмо чужое "
                            f"({why or 'det=' + str(det)}, "
                            f"{sess.staff_lang}/{sess.cust_lang}): "
                            f"{len(text)} знаков (приватность .166)")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                if role == "staff":
                    iso, alt = (norm_lang(sess.staff_lang),
                                norm_lang(sess.cust_lang))
                else:
                    iso, alt = (norm_lang(sess.cust_lang),
                                norm_lang(sess.staff_lang))

                fixed = None if relisten_ran else self._relisten_own(
                    audio, iso, alt)
                if fixed is None:
                    dlg_log(f"final text gate: drop {entry_id} — письмо чужое, "
                            f"свидетеля нет и перечитывание молчит "
                            f"({sess.staff_lang}/{sess.cust_lang}): "
                            f"{len(text)} знаков (приватность .166)")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                dlg_log(f"final text gate: письмо чужое, свидетеля нет — "
                        f"перечитано своим алфавитом ({entry_id}): "
                        f"{len(text)} -> {len(fixed[0])} знаков "
                        f"(приватность .166)")
                text, lang = fixed
                det = lang  # fresh decode of the same audio, not a role-based label

            cleaned = strip_latin_intruders(
                text, (sess.staff_lang, sess.cust_lang))
            if cleaned != text:
                dlg_log(f"latin intruder strip ({entry_id}): {len(text)} зн. "
                        f"\u2192 {len(cleaned)} зн. (приватность .166)")
                text = cleaned
                if not text:
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
            # The visible preview may be stale. Never stamp its role/language
            # onto the final utterance or carry its pending voice lesson across.
            if (getattr(self, "vis", False) and getattr(self, "resolved", None)
                    and role != self.resolved and self.diar is None):
                self._pend_voice = self._bind_cand = None
            if CUR_POST:
                text = post_fix(text, sess.currency)
            clock_lesson = None
            if role == "staff":
                clock_prior = sess.voice["staff"].pop("clock_pending", ())
                # Check *before* provisional registration, auxiliary extension,
                # echo history, continuation, training and translation.
                text = sess.spell_terms(text, sess.staff_lang)
                if not _staff_source_ok(text, det):
                    self._pend_voice = self._bind_cand = None
                    sess.dropped.add(str(entry_id))
                    MT_CH.pop(entry_id, None)
                    dlg_log(f"staff language rejected ({entry_id}): det={det} staff={sess.staff_lang}")
                    hub.broadcast({"type": "dropped", "id": entry_id})
                    return
                lang = sess.staff_lang
                sess.staff_tail_until = time.monotonic() + STAFF_TAIL_S
            sn = getattr(self, "_side_snap_pre", None) or {}
            mixed = bool(sn.get("mixed_voice"))
            conflict = (role == "staff" and Channel._staff_candidate_conflict(
                sn, sess.voice["staff"], e))
            far = sn.get("distant_staff", False)
            if (conflict and not far and sn.get("two_positions")
                    and isinstance(getattr(self, "ac", None), PairEngine)):
                far = self.ac.distant_from_staff(sn["t0"], sn["t1"], voice_conflict=True)
            # Never teach a distant preamble as the staff position. Check the
            # complete turn again here, before provisional display or training.
            remote = (role == "staff" and cpu_product_mode() and sn.get("two_positions")
                      and not sn.get("side") and not sn.get("pair_side")
                      and not sn.get("disputed") and not getattr(self, "quiet_rescued", False)
                      and not getattr(self, "_aux_owned", False)
                      and isinstance(getattr(self, "ac", None), PairEngine)
                      and self.ac.distant_from_staff(sn["t0"], sn["t1"], sustained=True))
            if mixed or conflict:
                self._pend_voice = self._bind_cand = None
            if (remote or (conflict and far)
                    or (role == "staff" and Channel._distant_cardioid(self, sn))
                    or (role == "staff" and Channel._clock_background(self, sn, sp_info, e))
                    or (role == "staff" and Channel._check_provisional_voice(self, sn, sp_info, e))
                    or Channel._replayed_tail(self, role, lang, text)
                    or Channel._aux_repeat(self, role, lang)
                    or Channel._aux_extension(self, role, lang, text)):
                self._pend_voice = self._bind_cand = None
                sess.dropped.add(str(entry_id))
                MT_CH.pop(entry_id, None)
                hub.broadcast({"type": "dropped", "id": entry_id})
                return

            if role == "staff" and sn.get("provisional_mismatch"):
                # Allow only the existing independent translation path.
                # No new reference, diarization binding or voice enrollment.
                conflict = True
                self._pend_voice = self._bind_cand = None
            now = time.monotonic()
            sess.recent = [(t0, s, k) for t0, s, k in sess.recent
                           if now - t0 < 6.0]
            cmp_t = _norm_cmp(text)
            span = self._pub_span()
            if len(cmp_t) >= 8:
                for _t0, s, k in sess.recent:
                    if _text_sim(cmp_t, s) < 0.8:
                        continue

                    if k is None or span is None or _spans_overlap(k, span):
                        dlg_log(f"mic echo: same capture published seconds "
                                f"ago — drop {entry_id}: {len(text)} знаков "
                                f"(приватность .166)")
                        hub.broadcast({"type": "dropped", "id": entry_id})
                        return
            sess.recent.append((now, cmp_t, span))

            if sp_info is None and spans is not None:

                sp_info = Channel._span_info(spans)
            if (role == "staff" and sess.active
                    and (mixed or conflict or not getattr(sess, "staff_confirmed", False))):

                _sn = getattr(self, "_side_snap_pre", None)
                strong, ev = self._first_staff_verdict(sp_info, lang, prob,
                                                       e, snap=_sn)
                if mixed or conflict:
                    strong = False
                    ev = list(ev) + ["mixed-voice" if mixed else "candidate-mismatch"]
                if not strong:

                    if _sn and _sn.get("position_change"):
                        _sn["staff_text"] = bool(
                            sess.cust_lang and sess.cust_lang != sess.staff_lang
                            and text_speaks(text, sess.staff_lang, sess.cust_lang)
                            and prob is not None and prob >= max(.85, LANG_GATE)
                            and not (mixed or conflict)
                            and sess.voice["staff"]["emb"] is None)
                    usable, uev = self._staff_translate_gate(
                        sp_info, lang, prob, e, snap=_sn)
                    if (usable and "pair-clock" in ev and "sustained" in ev
                            and not mixed and not conflict):
                        clock_lesson = self._clock_staff_voice(
                            clock_prior, entry_id, _sn, sp_info, det, prob, text, e)
                if not strong and clock_lesson is None:
                    ent = self._prov_register(entry_id, text, role, lang,
                                              prob, ev + uev)

                    self._pend_voice = None
                    self._bind_cand = None

                    keep = ((not usable)
                            and (self._flip is not None
                                 or "voice-client" in [str(x) for x in uev])
                            and cpu_product_mode()
                            and sess.lang_mode == "manual")
                    if keep:

                        ent["role"] = "client"
                        ent["prov"] = False
                    if not usable:
                        # Retract any speculative translation when the final role vetoes it.
                        ent["no_xlate"] = True
                    hub.broadcast({"type": "final", "entry": dict(ent),
                                   "session": sess.epoch})
                    if usable:
                        if (not mixed and not conflict and not (_sn or {}).get("reply_only")
                                and sess.staff_lang == lang
                                and sess.cust_lang and sess.cust_lang != lang
                                and prob is not None and prob >= max(.85, LANG_GATE)
                                and text_speaks(text, lang, sess.cust_lang)):
                            Channel._check_provisional_voice(self, _sn, sp_info, e, store=entry_id)

                        if (not mixed and not conflict and "position-only" not in uev
                                and not (_sn or {}).get("shift_only") and not (_sn or {}).get("reply_only")
                                and "sample-pending" not in ev and "pair-clock" not in ev):
                            self._soft_pair_teach("staff", lang, prob, sp_info)
                        src, dst = sess.staff_lang, sess.cust_lang
                        if mt_pair_conflict(src, dst, text, lang):
                            src, dst = dst, src
                        if src and dst and src != dst:
                            self._mt_final(ent, text, src, dst)
                        dlg_log(f"first staff TRANSLATE-ONLY ({entry_id}): "
                                f"{uev or ev} — перевод без обучения "
                                f"(голос/привязка/замок/язык не тронуты)")
                    elif keep:
                        dlg_log(f"first staff → голос клиента ({entry_id}): "
                                f"колонку выбрал голос, язык фразы = язык "
                                f"стафа — оставляем надиктованный текст в "
                                f"колонке клиента без перевода "
                                f"(det={self._flip or lang}); закрытие — "
                                f"крестиком")
                    else:
                        dlg_log(f"first staff PROVISIONAL ({entry_id}): "
                                f"улики {ev + uev or 'нет'} — без коммита, "
                                f"без обучения, без перевода; реплика видна "
                                f"и закрывается крестиком")
                    return

            glued = self._split_tail(text, role, dur, now)
            if glued is not None:
                merged = _join_tail(glued.get("orig") or "", text)
                merged = sess.spell_terms(merged, lang)
                if role == "staff" and not _staff_source_ok(merged, glued.get("lang")):
                    glued = None  # preserve the valid turn as a separate bubble
            if glued is not None:
                glued["orig"] = merged
                glued["trans"] = None
                glued["stale_requeued"] = False

                glued["mt_acc"] = None
                glued["mt_ctx"] = None
                glued["mt_prev"] = None
                MT_CH.pop(glued.get("id"), None)
                MT_CH.pop(entry_id, None)
                glued["mt_src"] = merged
                self.split_prev = None
                sess.recent.append((now, _norm_cmp(merged), span))
                dlg_log(f"split tail glued ({entry_id} \u2192 "
                        f"{glued.get('id')}): хвост {len(text)} зн. "
                        f"({_letters(text)} букв, {dur:.1f} s) доклеен, "
                        f"пузырь \u2192 {len(merged)} зн. "
                        f"(приватность .166)")
                hub.broadcast({"type": "retext", "id": glued.get("id"),
                               "orig": merged,

                               "session": sess.epoch})
                hub.broadcast({"type": "dropped", "id": entry_id})
                if role == "staff":
                    src, dst = sess.staff_lang, sess.cust_lang
                else:
                    src, dst = lang or sess.cust_lang, sess.staff_lang
                if mt_pair_conflict(src, dst, merged, lang):
                    src, dst = dst, src
                if src and dst and src != dst:

                    mtq.put(_mt_job(glued, merged, src, dst, "final"))
                if not glued.get("prov"):

                    self._bind_commit()
                return

            # _split_tail.

            # Only after language, role, speaker gates and split-tail decisions.
            if role != "staff":
                text = sess.spell_terms(text, lang)
            entry = {"id": entry_id, "role": role, "orig": text,

                     "seq": _next_turn_seq(),
                     "lang": lang,

                     "prob": float(prob or 0.0),
                     "trans": None, "trans_lang": None, "draft": False}

            _mt_track(entry, "final",
                      audio=round(float(len(audio)) / SR, 2)
                      if audio is not None else 0.0,
                      src=len(str(entry.get("orig") or "")))
            _ivf = getattr(self, "_claim_iv", None)

            if getattr(self, "_aux_iv", None):
                entry["src"] = "aux"
                entry["interval"] = self._aux_iv
            elif (_ivf is not None and float(_ivf[1]) > float(_ivf[0])
                    and not getattr(self, "_aux_owned", False)):
                entry["src"] = "asr"
                entry["interval"] = (float(_ivf[0]), float(_ivf[1]))
            sess.entries.append(entry)
            self._last_entry = entry
            if _resume_enabled():
                try:
                    Channel._note_continuation(self, entry, e, sp_info)
                except Exception as exc:
                    self._resume_prev = self._resume_plan = None
                    dlg_log(f"continuation unavailable: {type(exc).__name__}")

            if mixed:
                self._pend_voice = self._bind_cand = None
            elif clock_lesson is not None:
                # Only the verified voice may be learned from the jittery pair.
                self._pend_voice = clock_lesson
                self._bind_cand = None
            elif (role == "staff" and self._pend_voice and e is not None
                  and self._pend_voice.get("e") is e and sp_info):
                self._pend_voice["vp_input"] = sp_info.get("vp_input")
            self._apply_pend_voice(role)
            if clock_lesson is not None and sess.voice["staff"]["emb"] is not None:
                sess.voice["staff"]["clock_ref"] = clock_lesson["clock_ref"]
            self._bind_commit()
            voice_gate.confirm(role)
            if role == "staff":

                sess.staff_confirmed = True
                sess._staff_check = None
            assisted = getattr(self, "_tiny_assisted", False)
            if role == "client" and not assisted and not getattr(self, "quiet_rescued", False):

                self._tw_ref_add()
            ac = getattr(self, "ac", None)
            if ac is not None and clock_lesson is None and not getattr(self, "quiet_rescued", False):

                self._soft_pair_teach(role, lang, prob, sp_info)
            if self.stereo is not None and clock_lesson is None and not self.quiet_rescued and not assisted:

                self.stereo.learn(role)

            if (STAFF_LOUD and self.shared and role == "staff" and clock_lesson is None and not assisted
                    and db is not None):
                _thr, _margin, _why = _loud_gate_state(sess.mic_class_eff)
                with _LVL_LOCK:
                    cur = _STAFF_LVL["db"]
                    if cur is not None and db > cur + _LOUD_RELEARN_DB:
                        dlg_log(f"loudness: говорят на {db - cur:+.0f} dB "
                                f"громче эталона — переучиваем: "
                                f"{cur:.1f} → {db:.1f}")
                        _STAFF_LVL["db"] = db
                        _STAFF_LVL["n"] = 1
                    elif (cur is not None and _margin is not None
                            and db < cur - 0.5 * _margin):

                        dlg_log(f"loudness: {db:.1f} dB у дна допуска — "
                                f"эталон стоит на {cur:.1f} dB")
                    else:
                        _STAFF_LVL["db"] = (
                            db if cur is None
                            else round(_LOUD_KEEP * cur
                                       + (1 - _LOUD_KEEP) * db, 1))
                        _STAFF_LVL["n"] += 1
                    bg = _STAFF_LVL["bg"]
                if _STAFF_LVL["db"] != cur:
                    lg = (f", фон {bg:.1f} dB" if bg is not None else "")
                    dlg_log(f"loudness: эталон речи стафа "
                            f"{_STAFF_LVL['db']:.1f} dB "
                            f"(n={_STAFF_LVL['n']}{lg})")
        if detected:
            hub.broadcast({"type": "lang", "lang": detected, "auto": True,
                           "session": sess.epoch, "rev": sess.lang_rev, "locked": _language_locked()})
        t0 = getattr(self, "_t_final0", None)
        if t0 is not None:

            self._t_final0 = None
            dlg_log(f"[t] конец фразы → пузырёк "
                    f"{(time.monotonic() - t0) * 1000:.0f} мс ({entry_id})")

        self._stage_mark("final", time.monotonic())
        with sess.lock:
            if (entry.get("rev_dead") or str(entry_id) in sess.dropped
                    or getattr(self, "_sess_epoch", sess.epoch) != sess.epoch):
                return
            hub.broadcast({"type": "final", "entry": entry, "session": sess.epoch})

        self._arbiter_publish(entry)
        if detected:

            retranslate("auto_lang")
        elif role == "staff":
            src, dst = sess.staff_lang, sess.cust_lang
            if mt_pair_conflict(src, dst, text, lang):
                src, dst = dst, src
            if src and dst and src != dst:

                self._mt_final(entry, text, src, dst)
        else:
            src, dst = lang or sess.cust_lang, sess.staff_lang
            if mt_pair_conflict(src, dst, text, lang):
                src, dst = dst, src
            if src and dst and src != dst:
                self._mt_final(entry, text, src, dst)

def retranslate(reason: str):
    ""
    with sess.lock:
        todo = []
        for e in list(sess.entries)[-RETRANS_MAX:]:
            if text_garbage(e["orig"]):
                continue
            if e["role"] == "staff":
                src, dst = sess.staff_lang, sess.cust_lang
            else:

                src, dst = sess.cust_lang or e["lang"], sess.staff_lang
            if mt_pair_conflict(src, dst, e["orig"], e["lang"]):
                src, dst = dst, src
            if src and dst and src != dst:
                e["trans"] = None
                e["stale_requeued"] = False

                e["state"] = "pending"
                e["dl_requeued"] = False
                e["confab_requeued"] = False
                e["mt_rev"] = e.get("mt_rev", 0) + 1

                e["mt_acc"] = None
                e["mt_ctx"] = None
                e["mt_prev"] = None
                MT_CH.pop(e["id"], None)
                e["mt_src"] = None

                todo.append(_mt_job(e, e["orig"], src, dst, "final"))
    for job in todo:
        mtq.put(job)

# ---------------------------------------------------------------------------

MT_CTX_N     = int(PIPE.get("mt_ctx_entries",
                            CFG.get("mt_ctx_entries", 5)))
MT_CTX_N_CPU = int(PIPE.get("mt_ctx_entries_cpu",
                            CFG.get("mt_ctx_entries_cpu", 3)))

MT_CTX_ENTRY_CHARS = int(PIPE.get("mt_ctx_entry_chars",
                                  CFG.get("mt_ctx_entry_chars", 160)))
MT_CTX_CHARS       = int(PIPE.get("mt_ctx_chars",
                                  CFG.get("mt_ctx_chars", 700)))

MT_CTX_ENTRY_CHARS_CPU = int(PIPE.get("mt_ctx_entry_chars_cpu",
                                      CFG.get("mt_ctx_entry_chars_cpu", 160)))
MT_CTX_CHARS_CPU = int(PIPE.get("mt_ctx_chars_cpu",
                                CFG.get("mt_ctx_chars_cpu", 500)))

MT_STALE_SIM = float(PIPE.get("mt_stale_sim", CFG.get("mt_stale_sim", 0.60)))
MT_ECHO_SIM  = float(PIPE.get("mt_echo_sim", CFG.get("mt_echo_sim", 0.85)))
mt_light = False
diar_note = ""

def _plain(text: str) -> str:
    ""
    return re.sub(r"[^\w]+", "", (text or "").lower(), flags=re.UNICODE)

def _same_text(a: str, b: str) -> bool:
    ""
    pa, pb = _plain(a), _plain(b)
    if not pa or not pb or pa == pb:
        return True
    return difflib.SequenceMatcher(None, pa, pb).ratio() >= MT_STALE_SIM

def _cut_translated(text: str, done: str):
    ""
    if not text or not done:
        return None
    dl = [c.lower() for c in done if c.isalnum()]
    if not dl:
        return None
    i = 0
    pos = 0
    while pos < len(text):
        c = text[pos]
        pos += 1
        if not c.isalnum():
            continue
        if c.lower() != dl[i]:
            return None
        i += 1
        if i == len(dl):

            # prefix must not eat the remainder's sign, currency symbol or
            # decimal separator» — «-15000» → «-15000», «¥15000» →

            while pos < len(text):
                c = text[pos]
                if c.isalnum() or c in _CUT_PROTECT:
                    break
                if c in ".,":
                    pd = pos > 0 and text[pos - 1].isdigit()
                    nd = pos + 1 < len(text) and text[pos + 1].isdigit()
                    if pd and nd:
                        break
                if c in _CUT_SKIP or c.isspace():
                    pos += 1
                    continue
                break
            return text[pos:]
    return None

def _ctx_tail(t: str, cap: int) -> str:
    ""
    if cap <= 0 or len(t) <= cap:
        return t
    return t[-cap:]

def _next_turn_seq() -> int:
    ""
    with sess.lock:
        sess.turn_seq += 1
        return sess.turn_seq

def _ctx_eligible(e: dict, skip_id, seq) -> bool:
    ""
    if e.get("id") == skip_id:
        return False
    if e.get("rev_dead") or e.get("id") in sess.dropped:
        return False
    if seq is not None and int(e.get("seq", 0)) >= int(seq):
        return False

    if e.get("prov") or e.get("ctx_excl"):
        return False
    st = e.get("state")
    if st in ("failed", "cancelled", "pending"):
        return False
    if st == "accepted":
        return True

    return True

def recent_ctx(skip_id, seq=None):
    ""

    # accepted bubbles — CPU relief must not silently reduce the requested
    # policy to a different feature profile
    if cpu_product_mode():
        n = MT_CTX_N_CPU
    else:
        n = (min(MT_CTX_N_CPU, CM_CTX_ENTRIES) if relief()
             else (MT_CTX_N_CPU if mt_light else MT_CTX_N))
    if n <= 0:
        return []
    tail = MT_CTX_ENTRY_CHARS_CPU if mt_light else MT_CTX_ENTRY_CHARS
    budget = MT_CTX_CHARS_CPU if mt_light else MT_CTX_CHARS
    out = []
    with sess.lock:

        rows = [e for e in sess.entries
                if _ctx_eligible(e, skip_id, seq)
                and not text_garbage(e.get("orig_raw") or e["orig"])]
        rows = rows[-n:]
        for e in rows:
            l1 = e.get("lang") or (sess.staff_lang if e["role"] == "staff"
                                   else sess.cust_lang)
            t0 = e.get("orig_raw") or e["orig"]
            if t0 and l1:
                out.append((t0, l1))
    out = [(_ctx_tail(t, tail), l) for t, l in out]
    if budget <= 0:
        return out
    total = 0
    keep = []
    for t, l in reversed(out):
        total += len(t)
        if keep and total > budget:
            break
        keep.append((t, l))
    keep.reverse()
    return keep

def prev_trans(skip_id, seq=None):
    ""
    with sess.lock:
        for e in reversed(sess.entries):
            if not _ctx_eligible(e, skip_id, seq):
                continue
            p = e.get("pair")
            if p and p[1]:
                return (p[0], p[1])
            if e.get("trans"):
                return (e.get("orig_raw") or e["orig"] or "", e["trans"])
    return None

# ---------------------------------------------------------------------------
def _diar_dev_fields() -> dict:
    ""
    try:
        want, why = _diar_plan()
    except Exception:
        want, why = "cpu", ""
    try:
        for ch in (getattr(sess, "channels", None) or {}).values():
            d = getattr(ch, "diar", None)
            if d is None:
                continue
            dev = str(getattr(d, "device", "") or "")
            if dev in ("gpu", "cpu"):
                if dev != want:
                    why = ("план обещал "
                           + ("видеокарту" if want == "gpu" else "ядра")
                           + ", движок встал на "
                           + ("видеокарту" if dev == "gpu" else "ядра"))
                want = dev
            break
    except Exception:
        pass
    return {"device": want, "why": why, "requested": bool(diar_gpu)}

def diar_status() -> dict:
    ""

    if cpu_product_mode():
        return {"state": "disabled",
                "note": "CPU-режим: диаризация выключена намеренно",
                **_diar_dev_fields()}
    if diar_note:
        return {"state": "error", "note": diar_note, **_diar_dev_fields()}
    if not DIAR_DIR.is_dir():
        return {"state": "error", "note": "папка модели не найдена",
                **_diar_dev_fields()}
    return {"state": "ok", **_diar_dev_fields()}

# ---------------------------------------------------------------------------
def _set_orig(entry, fixed, prev, rt=False, ep0=None, stamp=None):
    ""
    if not fixed or fixed == prev:
        return False

    # state mutation/event enqueueing»)
    ok = False
    ses0 = sess.epoch
    with sess.lock:
        if entry.get("role") == "staff" and not _staff_source_ok(fixed, entry.get("lang")):
            return False
        if (not entry.get("rev_dead") and (ep0 is None or sess.epoch == ep0)
                and (stamp is None or _job_alive(entry, stamp))):

            entry.setdefault("orig_raw", entry.get("orig") or "")
            entry["orig"] = fixed
            if rt:
                entry["rt"] = True
            ok = True
            ses0 = sess.epoch
    if not ok:
        dlg_log(f"[t] retext не закоммичен: пузырь мёртв или штамп протух "
                f"({entry.get('id')})")
        return False
    hub.broadcast({"type": "retext", "id": entry.get("id"), "orig": fixed,
                   "rt": bool(rt),

                   "session": ses0})
    return True

def _fix_bubble(entry, text, src, dst=None, stamp=None):
    ""

    ep0 = sess.epoch
    eng0 = mt

    prob = 0.0
    try:
        prob = float(entry.get("prob") or 0.0)
    except (TypeError, ValueError, AttributeError):
        prob = 0.0
    if mt is None or not src or not mt.fix_worthy(text, src, prob):
        return text
    loose = 0.0 < prob < mt.FIX_TRUST_P
    t0 = time.monotonic()
    try:
        fixed = mt.fix_asr(text, src, LANG_NAMES, ctx=None, loose=loose)
    except Exception:
        return text
    dt = (time.monotonic() - t0) * 1000
    if sess.anglicisms.words:
        fixed = sess.anglicisms.apply(fixed, src)
        if not fixed or not sess.anglicisms.kept(text, fixed, src):
            return text
    if fixed == text:
        dlg_log(f"[t] починка расшифровки: не принята ({dt:.0f} мс, "
                f"{entry.get('id')})")
        return text

    if not _job_alive(entry, stamp, ep0=ep0, eng=eng0):
        dlg_log(f"[t] починка {entry.get('id')}: сессия/пузырь сменились "
                f"во время починки — не коммитим")
        return text
    if not _set_orig(entry, fixed, text, ep0=ep0, stamp=stamp):
        return text
    with sess.lock:
        if _job_alive(entry):
            entry["fixed_once"] = True
    dlg_log(f"[t] починка расшифровки {dt:.0f} мс ({entry.get('id')}): "
            f"{len(text)}→{len(fixed)} знаков (приватность .166)")

    if dst and dst != src and entry.get("trans"):

        # (audit: «On Stop, don't emit ... follow-up queue entries»)
        with sess.lock:
            if _job_alive(entry):
                mtq.put(_mt_job(entry, fixed, src, dst, "final"))
    return fixed

def _sess_alive(epoch0: int) -> bool:
    ""
    try:
        return sess.epoch == epoch0
    except Exception:
        return False

def _job_stamp(entry, eng=None) -> dict:
    ""
    return {"ep": sess.epoch,
            "eng": eng if eng is not None else mt,
            "lrev": sess.lang_rev,
            "id": entry.get("id"),
            "src0": entry.get("orig") or "",

            "lstaff": sess.staff_lang,
            "lcust": sess.cust_lang,
            "cur": sess.currency,

            "t0": time.monotonic(),

            "seq": int(entry.get("seq", len(sess.entries)))}

_ATTEMPT_N = 0

def _next_attempt() -> int:
    ""
    global _ATTEMPT_N
    with sess.lock:
        _ATTEMPT_N += 1
        return _ATTEMPT_N

MT_TRACK_MAX = 8
MT_TRACK_IDS = 64
_mt_tracks: dict = {}

def _mt_track(entry, ev, **kw):
    ""
    if not isinstance(entry, dict):
        return None
    eid = str(entry.get("id") or "")
    if not eid:
        return None
    tr = _mt_tracks.get(eid)
    if tr is None:
        while len(_mt_tracks) >= MT_TRACK_IDS:
            _mt_tracks.pop(next(iter(_mt_tracks)), None)
        tr = _mt_tracks[eid] = deque(maxlen=MT_TRACK_MAX)
    asks = 0
    try:
        asks = sum(int(v or 0)
                   for v in (entry.get("mt_asks") or {}).values())
    except Exception:
        asks = 0
    row = {"ev": str(ev), "rev": int(entry.get("mt_rev", 0) or 0),
           "asks": asks}
    for k, v in kw.items():
        if k != "asks":
            row[k] = v
    tr.append(row)
    dlg_log(f"mt track {eid}: {ev} rev={row['rev']} "
            + " ".join(f"{k}={v}" for k, v in kw.items() if k != "asks")
            + f" asks={asks}")
    return row

def _mt_track_get(eid) -> list:
    ""
    tr = _mt_tracks.get(str(eid or ""))
    return list(tr) if tr else []

def _mt_audio_s(eid) -> float:
    ""
    for r in reversed(_mt_track_get(eid)):
        if r.get("ev") == "final" and r.get("audio"):
            return float(r.get("audio") or 0.0)
    return 0.0

def _mt_budget(text, kind):
    """Conservative estimate in seconds, based on the loaded engine's speed."""
    try:
        rate = float(getattr(mt, "tok_s", 0.))
    except (TypeError, ValueError):
        rate = 0.
    if not rate > 0:
        rate = 8.  # unmeasured, e.g. CPU fallback
    tokens = min(256, 24 + sum(1.6 if ord(ch) >= 0x2e80 else .65 for ch in text or ""))
    estimate = 3. + 1.65 * tokens / max(2., rate)
    if kind == "draft":
        return min(MT_DL_DRAFT, max(2., estimate * .5))
    if kind == "segment":
        return min(MT_DL_FINAL, 15., max(5., estimate))
    if kind == "reverse":
        return min(RT_TIMEOUT, 15., max(4., estimate))
    return min(MT_DL_FINAL, max(10., estimate))

def _mt_limit(stamp, kind):
    limit = MT_DL_DRAFT if kind == "draft" else MT_DL_FINAL
    return min(limit, stamp.get("budget_s", limit))

def _mt_job(entry, text, src, dst, kind, mode: str = "auto"):
    ""
    st = _job_stamp(entry)
    st["mode"] = mode
    st["budget_s"] = _mt_budget(text, kind)
    st["attempt"] = _next_attempt()

    _mt_track(entry, "queued", kind=kind, mode=mode, src=len(str(text)),
              keep=len(str(entry.get("trans") or "")),
              audio=_mt_audio_s(entry.get("id")),
              att=int(st.get("attempt") or 0))
    return (entry, text, src, dst, kind, st, mode)

def _mt_rejob(entry, text, src, dst, kind, stamp, mode: str = None):
    ""
    prev = str((stamp or {}).get("mode") or "auto")
    md = mode or prev
    if prev in ("retry", "force") and md not in ("clean", prev):
        md = prev
    if stamp is not None:
        stamp["mode"] = md
        stamp.setdefault("attempt", _next_attempt())
    return (entry, text, src, dst, kind, stamp, md)

def _fix_job(entry, text, src, dst):
    ""
    return (entry, text, src, dst, _job_stamp(entry))

def _rt_job(entry, orig, trans, src, dst, key=None, seqi=0, yields=0):
    ""
    stamp = _job_stamp(entry)
    if key is not None:
        stamp.update(rt_guard=key, rt_trans=trans)
    return (entry, orig, trans, src, dst, stamp, key, seqi, yields)

def _job_alive(entry, stamp=None, ep0=None, eng=None) -> bool:
    ""
    try:
        if stamp is not None:
            if stamp.get("ep") != sess.epoch:
                return False
            e0 = stamp.get("eng")
            if e0 is not None and e0 is not mt:
                return False

            sid = stamp.get("id")
            if sid is not None and sid != entry.get("id"):
                return False
            if stamp["src0"] != (entry.get("orig") or ""):
                return False
            key = stamp.get("rt_guard")
            if key is not None:
                if (key != (sess.epoch, entry.get("id"), int(entry.get("rt_rev", 0)))
                        or stamp["rt_trans"] != entry.get("trans")
                        or ("rt_issue" in stamp and rt_refs.get(key) != stamp["rt_issue"])):
                    return False
            if stamp.get("lrev") != sess.lang_rev:
                return False

            if "lstaff" in stamp and stamp["lstaff"] != sess.staff_lang:
                return False
            if "lcust" in stamp and stamp["lcust"] != sess.cust_lang:
                return False
            if "cur" in stamp and stamp["cur"] != sess.currency:
                return False
        if ep0 is not None and sess.epoch != ep0:
            return False
        if eng is not None and eng is not mt:
            return False
        if entry.get("rev_dead"):
            return False
        return True
    except Exception:
        return False

def _mt_fail(entry, code, retryable, stamp=None, note="", eng_state="error",
             src=None):
    ""
    eid = entry.get("id")
    with sess.lock:
        if not _job_alive(entry, stamp):
            entry["state"] = "cancelled"
            MT_METRICS["terminal"]["cancelled"] += 1
            dlg_log(f"mt {eid}: терминальный исход подавлен — пузырь "
                    f"мёртв/удалён (code {code})")
            return False
        entry["state"] = "failed"
        entry["trans"] = None
        entry["draft"] = None

        if entry.get("mt_acc"):
            src = entry.get("orig_raw") or entry.get("orig") or src
        entry["mt_fail_src"] = (src if src is not None
                                else (entry.get("orig_raw")
                                      or entry.get("orig") or ""))
        entry["mt_fail_code"] = code
        entry["mt_fail_rev"] = int(entry.get("mt_rev", 0))

        _mt_track(entry, "failed", code=code,
                  retryable=int(bool(retryable)),
                  src=len(str(entry.get("mt_fail_src") or "")))
        ev = {"type": "mt_error", "id": eid, "session": sess.epoch,
              "revision": entry.get("mt_rev", 0), "code": code,
              "retryable": bool(retryable), "note": note, "state": eng_state}
        MT_METRICS["terminal"]["failed"] += 1
        MT_METRICS["failed_by_code"][code] = \
            MT_METRICS["failed_by_code"].get(code, 0) + 1
    hub.broadcast(ev)
    dlg_log(f"mt {eid}: терминальный исход {code} (retryable={retryable}) — "
            f"источник сохранён в пузыре")
    return True

def _dl_miss(entry, kind, stamp, text, src, dst) -> bool:
    ""
    eid = entry.get("id")
    dl = _mt_limit(stamp, kind)
    age = time.monotonic() - stamp["t0"]
    if kind == "final" and not entry.get("dl_requeued") and age < dl:
        with sess.lock:

            if _job_alive(entry) and not entry.get("dl_requeued"):
                entry["dl_requeued"] = True
                entry["mt_rev"] = entry.get("mt_rev", 0) + 1
                MT_STATS["dl_retry"] += 1
                dlg_log(f"mt final {eid}: дедлайн истёк — перезаказ с "
                        f"оригинальным штампом (всего {MT_STATS['dl_retry']})")
                mtq.put(_mt_rejob(entry, text, src, dst, "final", stamp))

                _mt_track(entry, "requeue", src=len(str(text)),
                          keep=len(str(entry.get("trans") or "")),
                          mode="deadline")
                return True
    if kind == "draft":
        MT_STATS["dl_shed"] += 1
        dlg_log(f"mt draft {eid}: дедлайн истёк — подавлен, живая "
                f"расшифровка не тронута (всего {MT_STATS['dl_shed']})")
    else:
        MT_STATS["dl_failed"] += 1
        dlg_log(f"mt {kind} {eid}: дедлайн истёк — не переводим "
                f"(восстанавливаемый статус, всего {MT_STATS['dl_failed']})")
        if kind == "final":
            _mt_fail(entry, "deadline", True, stamp,
                     note=f"Пузырь {eid}: перевод не успел к сроку — "
                          f"источник сохранён")
    return False

def _ask_budget(entry, text, spend: bool = False) -> bool:
    ""
    key = _norm_cmp(text)
    d = entry.setdefault("mt_asks", {})
    n = int(d.get(key, 0))
    if spend:
        d[key] = n + 1
        return True
    return n < 2

def _ask_gate(entry, text):
    ""
    key = _norm_cmp(text)
    d = entry.setdefault("mt_asks", {})

    def gate() -> bool:
        n = int(d.get(key, 0))
        if n >= 2:

            _mt_track(entry, "budget", asks=n)
            return False
        d[key] = n + 1
        _mt_track(entry, "ask", asks=n + 1)
        return True
    return gate

def _confab_miss(entry, kind, stamp, text, src, dst, reason: str,
                 code: str = "fact_guard", cand: str = "") -> bool:
    ""
    eid = entry.get("id")
    why = ("гард фактов" if code == "fact_guard"
           else "проверка языка перевода")
    age = time.monotonic() - stamp["t0"]

    _rej = entry.setdefault("mt_rejected", set())
    _cached = _norm_cmp(text) in _rej
    _rej.add(_norm_cmp(text))

    _mt_track(entry, "refused", code=code, src=len(str(text)),
              keep=len(str(entry.get("trans") or "")),
              cand=len(str(cand or "")), cached=int(bool(_cached)))

    if kind == "final" and cand and cand.strip():
        entry["mt_best"] = {"rev": int(entry.get("mt_rev", 0)),
                            "key": _norm_cmp(text),
                            "text": cand,
                            "code": code,
                            "reason": reason}
        entry.setdefault("mt_guard_code0", code)
    retry_ok = (kind == "final" and not entry.get("confab_requeued")
                and not entry.get("mt_retries") and not _cached
                and age < _mt_limit(stamp, kind) and _ask_budget(entry, text))
    if retry_ok:
        with sess.lock:

            if _job_alive(entry) and not entry.get("confab_requeued") \
                    and not entry.get("mt_retries"):
                entry["confab_requeued"] = True
                entry["mt_retries"] = 1
                entry["mt_rev"] = entry.get("mt_rev", 0) + 1
                MT_STATS["confab_retry"] += 1

                dlg_log(f"mt final {eid}: {why} ({reason}) — "
                        f"перезаказ с оригинальным штампом, без контекста "
                        f"(всего {MT_STATS['confab_retry']})")
                mtq.put(_mt_rejob(entry, text, src, dst, "final", stamp,
                                  mode="clean"))

                _mt_track(entry, "requeue", src=len(str(text)),
                          keep=len(str(entry.get("trans") or "")),
                          mode="clean")
                return True
    if kind == "draft":
        MT_STATS["confab_shed"] += 1
        dlg_log(f"mt draft {eid}: {why} ({reason}) — подавлен, "
                f"живая расшифровка не тронута (всего "
                f"{MT_STATS['confab_shed']})")
    else:
        MT_STATS["confab_failed"] += 1
        dlg_log(f"mt {kind} {eid}: {why} ({reason}) второй раз — не "
                f"переводим, источник сохранён в пузыре (восстанавливаемый "
                f"статус, всего {MT_STATS['confab_failed']})")
        if kind == "final":
            _mt_fail(entry, code, True, stamp,
                     note=f"Пузырь {eid}: перевод отклонён {why} "
                          f"({reason}) — источник сохранён", src=text)
    return False

fixq = queue.Queue()

def fix_worker():
    ""
    def process_one():
        job = fixq.get()
        if len(job) == 5:
            entry, text, src, dst, stamp = job
        else:

            entry, text, src, dst = job
            stamp = _job_stamp(entry)

        if entry.get("rev_dead"):
            return

        while not mtq.empty() or mt_busy.is_set():
            if not _job_alive(entry, stamp):
                return
            time.sleep(0.15)
        if not _job_alive(entry, stamp):
            return

        if time.monotonic() - stamp["t0"] > MT_DL_FIX:
            MT_STATS["cosmetic_shed"] += 1
            dlg_log(f"fix {entry.get('id')}: протухла в ожидании движка — "
                    f"выброшена (всего {MT_STATS['cosmetic_shed']})")
            return
        try:
            _fix_bubble(entry, text, src, dst, stamp)
        except Exception:
            pass

    # A fresh frame per job releases text and callbacks before the next blocking get.
    while True:
        process_one()

rtq = queue.Queue()

RTQ_MAX = 8
mt_gate = threading.Event()
mt_gate.set()

RT_YIELDS = 3
_rt_seq = itertools.count(1)
rt_refs: dict = {}

rt_pending: dict = {}
_rtq_lock = threading.Lock()
RT_METRICS: dict = {}

def _clear_dialog_work():
    """Called under sess.lock after invalidation, before any slow teardown."""
    global _sat_t
    with _lag_lock:
        _sat_t = 0.0
    with _rtq_lock:
        rt_refs.clear()
        rt_pending.clear()
        for pending in (mtq, fixq, rtq):
            try:
                while True:
                    pending.get_nowait()
            except queue.Empty:
                pass
        MT_CH.clear()
    # Active workers own the busy flags until their finally blocks run.
    mt_gate.set()

def _rt_term(state: str, eid=None) -> None:
    ""
    RT_METRICS[state] = RT_METRICS.get(state, 0) + 1

def _rt_request(entry, src, dst, stamp=None) -> None:
    ""

    # on every CPU — the mode does not allow CM_ROUND_TRIP to turn it off
    if not RT or src == dst or (cpu_only() and not CM_ROUND_TRIP
                                and not cpu_product_mode()):
        return
    with sess.lock, _rtq_lock:

        if not _job_alive(entry, stamp):
            return

        orig = entry.get("orig") or ""
        trans = entry.get("trans") or ""

        if not trans.strip() or not _rest_semantic(orig):
            return
        if len(orig) < RT_MIN and not cpu_product_mode():
            return
        rev = int(entry.get("rt_rev", 0))
        key = (sess.epoch, entry.get("id"), rev)
        if entry.get("rt_once") and entry.get("rt_key") == key:
            return
        parked = rt_pending.pop(key, None)
        if parked is not None and (parked[0] is not entry or not _job_alive(entry, parked[5])
                                   or parked[2:5] != (trans, src, dst)):
            entry.pop("rt_pending", None)
            _rt_term("invalidated", entry.get("id"))
            return
        entry["rt_once"] = True
        entry["rt_key"] = key
        entry.pop("rt_pending", None)

        for k in [k for k in rt_refs
                  if k[:2] == key[:2] and k != key]:
            rt_refs.pop(k, None)
        for k in [k for k in rt_pending
                  if k[:2] == key[:2] and k != key]:
            rt_pending.pop(k, None)
        job = (parked + (key, 0, 0) if parked is not None
               else _rt_job(entry, orig, trans, src, dst, key=key))
        # Enqueue under the same locks as validation and Stop.
        if rtq.qsize() >= RTQ_MAX:
            _rt_trim()
        if rtq.qsize() >= RTQ_MAX:

            rt_pending[key] = job[:6]
            entry["rt_pending"] = key
            entry["rt_once"] = False
            entry["rt_key"] = None
            _rt_term("pending", entry.get("id"))
        else:
            seqi = next(_rt_seq)
            rt_refs[key] = seqi
            rtq.put((job, seqi))
            _rt_term("queued", entry.get("id"))

def _rt_trim() -> None:
    ""
    keep = []
    while True:
        try:
            it = rtq.get_nowait()
        except queue.Empty:
            break
        paired = (isinstance(it, tuple) and len(it) == 2
                  and isinstance(it[0], tuple))
        j = it[0] if paired else it
        sj = it[1] if paired else None
        ent = j[0] if isinstance(j[0], dict) else {}
        k = j[6] if len(j) >= 9 else None
        if (ent.get("rev_dead") or (k is not None and
                (rt_refs.get(k) != sj or not _job_alive(ent, j[5])))):
            if k is not None and rt_refs.get(k) == sj:
                rt_refs.pop(k, None)
            _rt_term("dropped_dead", ent.get("id"))
        else:
            keep.append(it)
    while len(keep) >= RTQ_MAX:
        it = keep.pop(0)
        j = it[0] if (isinstance(it, tuple) and len(it) == 2
                      and isinstance(it[0], tuple)) else it
        k = j[6] if len(j) >= 9 else None
        ent = j[0] if isinstance(j[0], dict) else {}
        if k is not None:
            rt_refs.pop(k, None)
        _rt_term("dropped_live", ent.get("id"))

        if k is not None and len(j) >= 9:
            rt_pending[k] = (ent, j[1], j[2], j[3], j[4], j[5])
            ent["rt_pending"] = k
            ent["rt_once"] = False
            ent["rt_key"] = None
            _rt_term("pending", ent.get("id"))
    for it in keep:
        rtq.put(it)

def _rt_refill() -> None:
    ""
    with sess.lock, _rtq_lock:
        if rtq.qsize() >= RTQ_MAX:
            return
        for k in list(rt_pending):
            ent, orig, trans, src, dst, stamp = rt_pending[k]
            if (not _job_alive(ent, stamp) or k in rt_refs
                    or k != (sess.epoch, ent.get("id"), int(ent.get("rt_rev", 0)))
                    or ent.get("trans") != trans):
                rt_pending.pop(k, None)
                ent.pop("rt_pending", None)
                _rt_term("invalidated", ent.get("id"))
                continue
            rt_pending.pop(k, None)
            ent.pop("rt_pending", None)
            seqi = next(_rt_seq)
            rt_refs[k] = seqi
            ent["rt_once"] = True
            ent["rt_key"] = k
            for kk in [kk for kk in rt_refs
                       if kk[:2] == k[:2] and kk != k]:
                rt_refs.pop(kk, None)
            rtq.put(((ent, orig, trans, src, dst, stamp, k, seqi, 0), seqi))
            _rt_term("queued", ent.get("id"))
            break

_RT_META = re.compile(r"(перевод|перевед|перевести|翻訳|通訳|translat|"
                      r"языковая модель|language model)", re.I)

_RT_TWO_DAYS = {
    "ru": {2: "послезавтра", -2: "позавчера"},
    "ja": {2: "明後日", -2: "一昨日"},
    "en": {2: "day after tomorrow", -2: "day before yesterday"},
}
_RT_REL_TERMS = sorted(
    tuple((term, offset) for forms in _RT_TWO_DAYS.values() for offset, term in forms.items())
    + (("завтра", 1), ("вчера", -1),
     ("сегодня", 0), ("следующей неделе", "next_week"), ("следующую неделю", "next_week"),
     ("прошлой неделе", "prev_week"), ("этой неделе", "this_week"),
     ("明日", 1), ("昨日", -1), ("今日", 0),
     ("来週", "next_week"), ("今週", "this_week"), ("先週", "prev_week"),
     ("today", 0), ("tomorrow", 1), ("yesterday", -1),
     ("next week", "next_week"), ("last week", "prev_week"), ("this week", "this_week")),
    key=lambda p: -len(p[0]))
_RT_NEG_MARKERS = ("ません", "ない", "べからず")
_RT_REL_MAP = dict(_RT_REL_TERMS)
_RT_REL_RX = re.compile("|".join(
    (r"\b" + re.escape(term) + r"\b" if re.match("[a-zа-я]", term) else term)
    for term, _ in _RT_REL_TERMS))
_RT_NEG_WORD = re.compile(r"\b(?:не|нет|нельзя|никогда|без|not|never|cannot|no)\b|\b[a-z]+n['’]t\b", re.I)

def _rt_rel_offsets(text: str) -> set:
    ""
    low = (text or "").lower()
    offs = set()
    for hit in _RT_REL_RX.finditer(low):
        offs.add(_RT_REL_MAP[hit[0]])
    return offs

def _rt_has_neg(text: str) -> bool:
    ""
    return (bool(_RT_NEG_WORD.search(text or ""))
            or any(mk in (text or "") for mk in _RT_NEG_MARKERS))

def _rt_meaning_kept(orig: str, back: str) -> bool:
    ""
    od = _rt_rel_offsets(orig)
    bd = _rt_rel_offsets(back)
    if od != bd:
        return False
    if _rt_has_neg(orig) != _rt_has_neg(back):
        return False
    return True

def _rt_kept(orig: str, back: str) -> bool:
    ""
    if _RT_META.search(back):
        return False

    if not _rt_meaning_kept(orig, back) or _lost_sentence(orig, back):
        return False
    # Several separate Han compounds provide evidence even when the
    # only space-delimited match is a brand. Count a partial spelling
    # as retained and avoid penalizing short or repetitive utterances.
    terms = set(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]{2,}", orig))
    if len(terms) >= 3:
        present = set(back)
        if 2 * sum(present.isdisjoint(term) for term in terms) > len(terms):
            return False
    words = [w for w in re.findall(r"[A-Za-zА-Яа-яЁё]+", orig.lower())
             if len(w) >= 4]
    if not words:
        return True
    have = re.findall(r"[A-Za-zА-Яа-яЁё]+", back.lower())
    hit = 0
    for w in words:

        if any(w[i:i + 4] in x for x in have for i in range(len(w) - 3)):
            hit += 1
    return hit >= max(1, int(0.25 * len(words)))

def _rt_bubble(entry, orig, trans, src, dst, ep0=None, stamp=None) -> None:
    ""
    if mt is None or mt.state in ("loading", "off", "error"):
        return
    t0 = time.monotonic()
    try:
        engine = mt
        if isinstance(engine, MT):
            budget = _mt_budget(trans, "reverse")
            def interrupted():
                return (mt_foreground.is_set() or (isinstance(mtq, MTQueue) and mtq.urgent())
                        or entry.get("rev_dead")
                        or engine is not mt or ep0 is not None and ep0 != sess.epoch)
            back = engine.translate_background(
                trans, dst, src, LANG_NAMES, ctx=None, timeout=budget,
                max_tokens=RT_CAP, deadline=t0 + budget, interrupted=interrupted)
        else:
            back = engine.translate(trans, dst, src, LANG_NAMES, ctx=None,
                                    timeout=RT_TIMEOUT, max_tokens=RT_CAP)
    except BackgroundYield:
        raise
    except Exception as exc:
        # Report the stage only. Exception text and model output can contain speech.
        reason = ("fact_guard" if isinstance(exc, ConfabFailed)
                  else "deadline" if isinstance(exc, (DeadlineExceeded, RequestTimeout, TimeoutError))
                  else "language" if isinstance(exc, WrongLangFailed) else "engine")
        _rt_term("failed", entry.get("id"))
        dlg_log(f"[t] пересказ пропущен ({entry.get('id')}): {reason}")
        return
    dt = (time.monotonic() - t0) * 1000

    if not _job_alive(entry, stamp, ep0=ep0):
        dlg_log(f"[t] пересказ {entry.get('id')}: сессия/пузырь/настройки "
                f"сменились во время обратного перевода — не коммитим")
        return
    back = sess.anglicisms.apply(" ".join((back or "").split()), src)

    # redundant repaint»
    if back and _norm_cmp(back) == _norm_cmp(entry.get("trans") or ""):
        _rt_term("success", entry.get("id"))
        _rt_term("identical", entry.get("id"))
        return
    ok = bool(back) and back != orig
    reason = "empty" if not back else "unchanged"
    if ok and not mt._has_script(back, src):
        reason = "script"
        ok = False
    if ok:
        forb = mt._FORBID.get(src)
        if forb and re.search(forb, back):
            reason = "mixed_script"
            ok = False
    if ok:

        f0 = mt._num_facts(orig)
        f1 = mt._num_facts(back)
        if f0 and not all(f in f1 for f in f0):
            reason = "missing_fact"
            ok = False

        # (audit: «check both missing AND invented facts in reverse

        if ok:
            base_f = {f[:2] for f in f0}
            if any(f[:2] not in base_f for f in f1):
                reason = "extra_fact"
                ok = False
    if ok and (len(back) > 1.8 * len(orig) + 14 or
               len(back) < 0.35 * len(orig)):
        reason = "length"
        ok = False
    if ok and not sess.anglicisms.kept(orig, back, src):
        reason = "dictionary"
        ok = False
    if ok and not _rt_kept(orig, back):
        reason = "meaning"
        ok = False
    if not ok:
        _rt_term("rejected", entry.get("id"))
        dlg_log(f"[t] пересказ {dt:.0f} мс не принят ({entry.get('id')}): {reason} "
                f"{len(orig)}→{len(back)} зн. (приватность .166)")
        return
    dlg_log(f"[t] пересказ {dt:.0f} мс ({entry.get('id')}): "
            f"{len(orig)}→{len(back)} зн. (приватность .166)")

    applied = _set_orig(entry, back, orig, rt=True, ep0=ep0, stamp=stamp)
    _rt_term("success" if applied else "rejected", entry.get("id"))

def rt_worker():
    ""
    def process_one():

        _rt_refill()
        item = rtq.get()
        paired = (isinstance(item, tuple) and len(item) == 2
                  and isinstance(item[0], tuple))
        job = item[0] if paired else item
        seqi = item[1] if paired else None
        key = job[6] if len(job) >= 9 else None
        requeued = False
        try:
            requeued = process(job, seqi)
        finally:
            if key is not None and seqi is not None and not requeued:
                with sess.lock, _rtq_lock:
                    if rt_refs.get(key) == seqi:
                        rt_refs.pop(key, None)

    def process(job, seqi):
        if len(job) >= 9:
            entry, orig, trans, src, dst, stamp, key, _sq, yields = job[:9]
            if seqi is not None and rt_refs.get(key) != seqi:
                _rt_term("replaced", entry.get("id"))
                return
        elif len(job) == 6:
            entry, orig, trans, src, dst, stamp = job
            key, yields = None, 0
        else:

            entry, orig, trans, src, dst = job
            stamp = _job_stamp(entry)
            key, yields = None, 0
        ep0 = stamp["ep"]
        if entry.get("rev_dead"):
            _rt_term("invalidated", entry.get("id"))
            return

        passed = False
        while True:
            if mtq.empty() and not mt_busy.is_set():
                passed = True
                break
            mt_gate.clear()
            if mtq.empty() and not mt_busy.is_set():
                passed = True
                break
            mt_gate.wait(1.0)
            if key is not None and rt_refs.get(key) != seqi:
                _rt_term("replaced", entry.get("id"))
                break
            if entry.get("rev_dead"):
                _rt_term("invalidated", entry.get("id"))
                break
            if time.monotonic() - stamp["t0"] > MT_DL_RT or not _job_alive(entry, stamp):
                _rt_term("invalidated", entry.get("id"))
                break
            yields += 1
            if (yields >= RT_YIELDS and not mt_foreground.is_set()
                    and not (isinstance(mtq, MTQueue) and mtq.urgent())):
                dlg_log(f"rt {entry.get('id')}: отдал {yields} уступок — "
                        f"выезжаем в свой такт (гарантия прогресса)")
                _rt_term("yielded", entry.get("id"))
                passed = True
                break
        if not passed:
            return
        if not _job_alive(entry, stamp):

            _rt_term("invalidated", entry.get("id"))
            return
        if time.monotonic() - stamp["t0"] > MT_DL_RT:
            _rt_term("invalidated", entry.get("id"))
            return

        if stamp.get("lrev") != sess.lang_rev:
            dlg_log(f"rt {entry.get('id')}: язык сменился во время ожидания "
                    f"— пересказ не коммитим")
            _rt_term("invalidated", entry.get("id"))
            return
        try:
            commit = dict(stamp, rt_issue=seqi) if seqi is not None else stamp
            _rt_bubble(entry, orig, trans, src, dst, ep0=ep0, stamp=commit)
        except BackgroundYield:
            # One additional attempt only, using the original epoch and deadline.
            with sess.lock, _rtq_lock:
                if (key is not None and not stamp.get("preempted")
                        and _job_alive(entry, commit) and rt_refs.get(key) == seqi
                        and rtq.qsize() < RTQ_MAX
                        and time.monotonic() - stamp["t0"] < MT_DL_RT):
                    stamp["preempted"] = True
                    rtq.put((job, seqi))
                    _rt_term("requeued", entry.get("id"))
                    return True
            _rt_term("yielded", entry.get("id"))
        except Exception:                              # noqa: BLE001
            _rt_term("failed", entry.get("id"))

    # A fresh frame per job releases text and callbacks before the next blocking get.
    while True:
        process_one()

def _draft_wait(entry):
    ""
    try:
        t0 = float(entry.get("t0") or 0.0)
    except (TypeError, ValueError):
        return None
    if t0 <= 0.0:
        return None
    return time.monotonic() - t0

# ---------------------------------------------------------------------------

_FACT_APPROX = ("約", "ほど", "くらい", "ぐらい", "前後", "程",
                "примерно", "около", "порядка")
_FACT_UPPER = ("以内", "以下", "最大", "не более", "до")
_FACT_LOWER = ("以上", "最少", "не менее")
_FACT_DUR_CLS = ("day", "week", "hour")

_PAY_NEG_RX = re.compile(
    r"(払(わ)?(なくて|ず|なし|なくても)|払い(は|が)?(不要|いらない|なし|結構)|"
    r"無料|не\s+(нужно|надо|придётся|стоит)?\s*(платить|платите|заплатить|"
    r"оплатить|оплачивать)|"
    r"(платить|платите|заплатить|заплатите|оплатить|оплатите|оплачивать)\s+"
    r"не\s+(нужно|надо|стоит|придётся|придется)|"
    r"без\s+оплат\w*|оплату\s+не|платеж\s+не)")
_PAY_POS_RX = re.compile(
    r"(払(い|います|ってください|いましょう|う)|お支払(い)?(を|ください)|"
    r"(заплатите|заплатить|оплатите|оплатить|платите|платить))")

def _fact_classify(text: str, *, spoken_durations=False) -> list:
    ""
    out = []
    try:
        spans = MT._num_spans(text or "", spoken_durations=spoken_durations)
    except Exception:                              # noqa: BLE001
        return out
    for s, e, kind, val, cls, _u, _w in spans:
        win = (text[max(0, s - 6):s] + text[e:e + 6]) if text else ""
        if kind == "range":
            k = "range"
        elif any(w in win for w in _FACT_APPROX):
            k = "approx"
        elif any(w in win for w in _FACT_UPPER):
            k = "upper"
        elif any(w in win for w in _FACT_LOWER):
            k = "lower"
        else:
            k = "exact"
        out.append((k, val, cls))
    return out

def _fact_rng(f):
    k, v, _c = f
    if k == "range":
        return float(v[0]), float(v[1])
    if k == "approx":
        return float(v) * 0.75, float(v) * 1.25
    if k == "upper":
        return float("-inf"), float(v)
    if k == "lower":
        return float(v), float("inf")
    return float(v), float(v)

def _fact_compat(a, b) -> bool:
    ""
    ca, cb = a[2], b[2]
    if ca and cb and ca != cb:
        return False
    a0, a1 = _fact_rng(a)
    b0, b1 = _fact_rng(b)
    if min(a1, b1) < max(a0, b0):
        return False
    if a[0] == b[0] == "exact" and a[1] != b[1]:
        return False
    if a[0] == "exact" and b[0] in ("range", "approx") \
            and not (b0 <= a[1] <= b1):
        return False
    if b[0] == "exact" and a[0] in ("range", "approx") \
            and not (a0 <= b[1] <= b1):
        return False
    return True

def _pay_polarity(text: str) -> set:
    ""
    t = text or ""
    s = set()
    for _m in _PAY_NEG_RX.finditer(t):
        s.add("-")
    t2 = _PAY_NEG_RX.sub(" ", t)
    if _PAY_POS_RX.search(t2):
        s.add("+")
    return s

def _fact_check(src: str, tr: str) -> tuple:
    ""

    fs = _fact_classify(src)
    ft = _fact_classify(tr)
    if any(f[2] in _FACT_DUR_CLS for f in fs) and re.search("[а-яё]", tr or "", re.I):
        ft = _fact_classify(tr.lower(), spoken_durations=True)
    if any(f[2] in _FACT_DUR_CLS for f in ft) and re.search("[а-яё]", src or "", re.I):
        fs = _fact_classify(src.lower(), spoken_durations=True)
    fs = [f for f in fs if f[2] or (f[0] != "range" and abs(f[1]) >= 10)]
    for f in fs:
        cands = [g for g in ft if not g[2] or f[2] == g[2]]
        if not any(_fact_compat(f, g) for g in cands):
            u = f" {f[2]}" if f[2] else ""
            return "contradiction", f"числовой факт {f[1]}{u} " \
                                   f"не подтверждён"

    base = {("range" if g[0] == "range" else "num", g[1]) for g in fs}
    for g in ft:
        gg = ("range" if g[0] == "range" else "num", g[1])
        if g[2] and gg not in base:
            return "contradiction", f"в переводе появились числа {g[1]}"
    for f in fs:
        if f[2] and not any(g[2] == f[2] for g in ft):
            if f[2] in _FACT_DUR_CLS:
                return "contradiction", f"исчезла длительность ({f[2]})"
            return "doubt", f"пропала единица ({f[2]})"

    S = _pay_polarity(src)
    T = _pay_polarity(tr)
    if S and T and not T <= S:
        return "contradiction", "полярность платежа перевёрнута"
    dates, translated = _rt_rel_offsets(src), _rt_rel_offsets(tr)
    if dates and translated and dates != translated:
        return "contradiction", "изменился срок"
    return "ok", ""

def _day_retry_input(text, tr, src, dst):
    """Only replace a single unambiguous +/-2 day reference on a retry.
    This representation is local to MT. Neither ASR nor the displayed
    translation is ever edited by substitution.
    """
    if (src == dst or src not in _RT_TWO_DAYS or dst not in _RT_TWO_DAYS
            or not text or len(text) > 384 or not tr):
        return None
    hits = list(_RT_REL_RX.finditer(text.lower()))
    if not hits or len(hits) > 3:
        return None
    day = _RT_REL_MAP[hits[0][0]]
    if (day not in _RT_TWO_DAYS[src]
            or any(m[0] != _RT_TWO_DAYS[src][day] for m in hits)
            or len(_norm_cmp(_RT_REL_RX.sub("", text.lower()))) < 6):
        return None
    actual = _rt_rel_offsets(tr)
    if len(actual) != 1 or day in actual:
        return None
    # Use only the localized forms already known to the fact guard.
    term = _RT_TWO_DAYS[dst][day]
    if dst == "en":
        term = "the " + term
    for m in reversed(hits):
        a, b = m.span()
        if text[a:b].lower() != m[0]:
            return None
        if src == "en" and text[max(0,a-4):a].lower() == "the ":
            a -= 4
        text = text[:a] + term + text[b:]
    return text

def _try_day_retry(entry, stamp, text, tr, src, dst, started, deadline, **kwargs):
    """One budgeted second reading for a proven conflict, idle fast MT
    only. A missed or inconclusive retry leaves the first candidate intact.
    """
    engine = mt
    now = time.monotonic()
    if (now - started > .65 or deadline - now < 3.
            or getattr(engine, "backend", None) not in ("cuda", "vulkan")
            or entry.get("mt_acc") or not kwargs.get("ask_gate")
            or not _ask_budget(entry, text) or not _job_alive(entry, stamp)
            or mtq.urgent() or overloaded()):
        return tr
    try:
        alternate = _day_retry_input(text, tr, src, dst)
        if not alternate or engine._family() != "hy" or engine.external_url:
            return tr
        # Delegate cancellation to the interruptible local stream. It uses
        # the original ask gate and must yield to a new final or Stop.
        def interrupted():
            return mtq.urgent() or not _job_alive(entry, stamp)
        second = engine.translate_background(
            alternate, src, dst, LANG_NAMES, interrupted=interrupted,
            deadline=min(deadline, now + .75), **kwargs)
        if (second and not interrupted() and time.monotonic() - now <= .75
                and _rt_rel_offsets(second) == _rt_rel_offsets(text)
                and _rt_has_neg(second) == _rt_has_neg(tr) == _rt_has_neg(text)
                and _fact_check(text, second)[0] == "ok"
                and _text_sim(_norm_cmp(tr), _norm_cmp(second)) >= .70):
            return second
    except (BackgroundYield, DeadlineExceeded, GenerationBudgetExceeded):
        return tr
    except Exception as exc:
        dlg_log(f"mt date retry skipped ({type(exc).__name__})")
    return tr

def _retry_prep(msg):
    ""
    eid = msg.get("id")
    mode = "force" if msg.get("force") else "retry"
    if not eid:
        return None, "no_id"
    if not sess.active:
        return None, "session_inactive"
    if mt is None or getattr(mt, "state", "ready") in ("off",):
        return None, "engine_off"
    with sess.lock:
        ent = None
        for e in sess.entries:
            if e.get("id") == eid:
                ent = e
                break
        if ent is None:
            return None, "gone"
        if eid in getattr(sess, "dropped", ()):
            return None, "dropped"
        if ent.get("rev_dead"):
            return None, "tombstone"
        st = ent.get("state")
        if not (ent.get("prov") and mode == "force") and st != "failed":

            return None, "state_" + str(st)
        rev = msg.get("revision")
        if rev is not None:
            try:
                rv = int(rev)
            except (TypeError, ValueError):
                return None, "bad_revision"

            if rv != int(ent.get("mt_rev", 0)):
                return None, "stale_revision"
        text = (ent.get("mt_fail_src") or ent.get("orig_raw")
                or ent.get("orig") or "")
        if not text.strip():
            return None, "no_source"
        if (ent.get("role") or "staff") == "staff":
            src, dst = sess.staff_lang, sess.cust_lang
        else:
            src, dst = (sess.cust_lang or ent.get("lang"), sess.staff_lang)
        if not src or not dst or src == dst:
            return None, "langs"
        return ent, text, src, dst, mode

def _retry_entry(msg):
    ""
    got = _retry_prep(msg)
    ent = got[0]
    if ent is None:
        dlg_log(f"retry {msg.get('id')}: отказ — {got[1]} "
                f"(пузырь остался в прежнем статусе)")
        return
    text, src, dst, mode = got[1], got[2], got[3], got[4]
    with sess.lock:
        ent["state"] = "pending"
        ent["mt_rev"] = int(ent.get("mt_rev", 0)) + 1
        ent["dl_requeued"] = False
        ent["confab_requeued"] = False
        ent["stale_requeued"] = False
        ent["mt_retries"] = 0
        ent.pop("mt_rejected", None)
        ent["mt_asks"] = {}
        ent.pop("fact_retry", None)
        ent.pop("fact_retry_src", None)
        ent.pop("fact_doubt", None)
        ent.pop("mt_best", None)
        for field in ("mt_acc", "mt_src", "mt_prev", "mt_ctx"):
            ent.pop(field, None)
        ent["trans"] = None
        ent["draft"] = None
        ent["mt_mode"] = mode
    if not sess.active:

        with sess.lock:
            ent["state"] = "failed"
        dlg_log(f"retry {ent.get('id')}: сеанс закрыт — попытка снята")
        return
    dlg_log(f"retry {ent.get('id')}: ручная попытка ({mode}) — свежий бюджет, "
            f"источник {len(text)} зн., пара {src}->{dst}")
    mtq.put(_mt_job(ent, text, src, dst, "final", mode))

def _mt_best(entry, text):
    ""
    b = entry.get("mt_best")
    if not b:
        return None
    if int(b.get("rev", -1)) != int(entry.get("mt_rev", 0)):
        return None
    if b.get("key") != _norm_cmp(text):
        return None
    return (b.get("text") or "").strip() or None

def _force_ok(tr, text, dst) -> bool:
    ""
    if not tr or not tr.strip() or _same_text(tr, text):
        return False
    try:
        if MT._has_script(tr, dst) is False:
            return False
    except Exception:
        pass
    try:
        if mt is not None and mt._wrong_lang(text, tr, dst):
            return False
    except Exception:
        pass
    return True

def _force_publish(entry, stamp, text, dst, tr, code: str = "",
                   src=None, manual: bool = False) -> bool:
    ""
    if not _force_ok(tr, text, dst):
        return False
    eid = entry.get("id")
    ok = False
    ses0 = sess.epoch
    with sess.lock:
        if _job_alive(entry, stamp):
            entry["trans"] = tr
            entry["trans_lang"] = dst
            entry["state"] = "accepted"

            _mt_track(entry, "done", out=len(str(tr)),
                      src=len(str(text)),
                      att=int((stamp or {}).get("attempt") or 0))
            entry["unverified"] = True
            if manual:

                entry["forced"] = True
            entry["ctx_excl"] = True
            entry.pop("pair", None)
            entry.pop("prov", None)
            entry.pop("mt_best", None)
            sess.final_ids.add(eid)
            MT_METRICS["terminal"]["accepted"] += 1

            _t = MT_METRICS["terminal"]
            _t["unverified"] = _t.get("unverified", 0) + 1
            MT_METRICS["e2e_ms"].append(
                (time.monotonic() - stamp["t0"]) * 1000)
            ok = True
            ses0 = sess.epoch
    if not ok:
        dlg_log(f"mt force {eid}: пузырь умер до публикации — не коммитим")
        return False
    _stage_note(eid, "trans", time.monotonic())
    dlg_log(f"mt as-is {eid} ⇒ {len(tr)} зн. НЕПРОВЕРЕННЫЙ перевод "
            f"(сомнение гарда: {entry.get('mt_guard_code0') or code}) — "
            f"в предысторию не входит, пересказ как обычно")
    hub.broadcast({"type": "trans", "id": eid, "trans": tr,
                   "trans_lang": dst, "draft": False,
                   "doubt": bool(entry.get("fact_doubt")),
                   "unverified": True, "forced": bool(manual),
                   "session": ses0})

    if src is not None:
        _rt_request(entry, src, dst, stamp)
    return True

def _force_best(entry, stamp, text, dst, src=None,
                manual: bool = False) -> bool:
    ""
    return _force_publish(entry, stamp, text, dst,
                          _mt_best(entry, text) or "",
                          entry.get("mt_guard_code0") or "",
                          src=src, manual=manual)

def _resume_enabled():
    return (RESUME_GAP > 0 and sess.merge_turns and not cpu_product_mode()
            and getattr(mt, "backend", "") in ("cuda", "vulkan"))

def _continuation_left(entry, stamp, plan):
    """Under sess.lock, check both entries immediately before and after inference."""
    uid, old_id, raw, joined, src, dst = plan
    if entry.get("role") == "staff" and not _staff_source_ok(joined, src):
        return None
    if (not sess.active or not _job_alive(entry, stamp) or len(sess.entries) < 2
            or sess.entries[-1] is not entry or uid != entry["id"]
            or entry.get("state") != "pending" or entry.get("mt_rev") != 1
            or entry.get("trans") or entry.get("mt_acc") or entry.get("mt_retries")):
        return None
    left = sess.entries[-2]
    if (left.get("id") != old_id or left.get("state") != "accepted"
            or left.get("seq", -2) + 1 != entry.get("seq")
            or not left.get("trans") or left.get("trans_lang") != dst
            or (left.get("orig_raw") or left.get("orig")) != raw
            or entry.get("role") != left.get("role")):
        return None
    for part in (left, entry):
        if (part.get("lang") != src or part["id"] in sess.dropped
                or any(part.get(k) for k in ("prov", "rev_dead", "unverified", "forced",
                          "fact_doubt", "ctx_excl", "no_xlate", "joined_from", "draft"))):
            return None
    return left

def _try_continuation(entry, stamp, plan):
    """Substitute one joint final for the second final. Never mutate on failure."""
    uid, old_id, raw, joined, src, dst = plan
    if not _resume_enabled() or overloaded() or not mtq.empty():
        return False
    with sess.lock:
        left = _continuation_left(entry, stamp, plan)
        if left is None:
            return False
        left_rev = left.get("mt_rev")
        seq = left["seq"]
        engine = mt
    # Exclude both halves from context. A speculative join gets just one
    # decode, no cold retry, no extra ASR, and never blocks the capture thread.
    start = time.monotonic()
    deadline = min(stamp["t0"] + _mt_limit(stamp, "final"), start + 2.5)
    if deadline - start < .5:
        return False
    try:
        hint = mt_hint(sess.currency, engine._family(), CUR_MT_POLICY)
        ticket = iter((True,))
        tr = engine.translate(joined, src, dst, LANG_NAMES, hint=hint,
                              ctx=recent_ctx(old_id, seq), prev=prev_trans(old_id, seq),
                              echo_sim=MT_ECHO_SIM, timeout=3, max_tokens=192,
                              deadline=deadline, ask_gate=lambda: next(ticket, False))
        # A valid continuation often keeps most of the first translation.
        # The stale-ASR similarity threshold would reject such extensions.
        if (not tr or not tr.strip() or time.monotonic() > deadline
                or _plain(tr) in _plain(left["trans"]) or _same_text(tr, joined)
                or _fact_check(joined, tr)[0] != "ok"):
            return False
    except Exception as exc:
        dlg_log(f"continuation skipped ({uid}): {type(exc).__name__}")
        return False
    with sess.lock:
        if (_continuation_left(entry, stamp, plan) is not left or left.get("mt_rev") != left_rev
                or engine is not mt or not _resume_enabled()):
            return False
        left["rev_dead"] = True
        sess.entries.pop(-2)
        sess.final_ids.discard(old_id)
        sess.dropped.add(old_id)
        sess.final_ids.add(uid)
        MT_CH.pop(old_id, None)
        MT_CH.pop(uid, None)
        entry.update(orig=joined, orig_raw=joined, mt_src=joined, joined_from=old_id,
                     trans=tr, trans_lang=dst, state="accepted", pair=(joined, tr),
                     mt_rev=2, rt_rev=1, draft=False)
        if left.get("interval") and entry.get("interval"):
            entry["interval"] = (left["interval"][0], entry["interval"][1])
        MT_METRICS["terminal"]["accepted"] += 1
        MT_METRICS["gen_ms"].append((time.monotonic() - start) * 1000)
        MT_METRICS["e2e_ms"].append((time.monotonic() - stamp["t0"]) * 1000)
        _mt_track(entry, "done", out=len(tr), src=len(joined), att=stamp.get("attempt", 0))
        current = _job_stamp(entry)
        hub.broadcast({"type": "join_turns", "id": uid, "from_id": old_id,
                       "orig": joined, "trans": tr, "trans_lang": dst,
                       "role": entry["role"], "session": sess.epoch})
    _stage_note(uid, "trans", time.monotonic())
    _rt_request(entry, src, dst, current)
    return True

def mt_worker():
    def process_one():

        job = mtq.get()
        if len(job) >= 6:
            entry, text, src, dst, kind, stamp = job[:6]
        else:

            entry, text, src, dst, kind = job
            stamp = _job_stamp(entry)
        mt_busy.set()
        if kind in ("final", "segment"):
            mt_foreground.set()
        mt_gate.clear()

        mode = "auto"
        if isinstance(stamp, dict) and stamp.get("mode"):
            mode = str(stamp.get("mode"))
        elif len(job) > 6:
            mode = str(job[6] or "auto")
        forced = mode == "force"
        clean = mode in ("clean", "force")
        try:

            ep0 = stamp["ep"]
            if entry.get("rev_dead"):
                return
            eid = entry.get("id")

            t_disp = time.monotonic()
            dl = _mt_limit(stamp, kind)
            age = t_disp - stamp["t0"]
            MT_METRICS["queue_ms"].append(age * 1000)
            if age > dl:

                _dl_miss(entry, kind, stamp, text, src, dst)
                return
            box = entry.get("seg") if kind == "segment" else None
            if kind in ("draft", "segment"):

                waited = _draft_wait(entry)

                if waited is not None and waited > DRAFT_STALE_S:
                    dlg_log(f"mt {kind} stale {eid}: ждал процессор {waited:.1f} с"
                            f" — речь ушла вперёд, не переводим")
                    return
                draft_busy.set()

            plan = stamp.pop("resume", None) if kind == "final" and mode == "auto" else None
            if plan and _try_continuation(entry, stamp, plan):
                return
            via_pipeline = False
            if kind == "final":
                ch = MT_CH.pop(eid, None)

                # (audit: «reused-Channel invalidation»)
                if ch is not None and getattr(ch, "utt_id", None) not in (None, eid):
                    dlg_log(f"mt final {eid}: канал ушёл в следующую реплику "
                            f"— срез не коммитим, переводим пузырь целиком")
                    ch = None
                if ch is not None:
                    via_pipeline = True
                    acc_src, acc_tr = ch._seg_state()
                    rest = _cut_translated(text, acc_src)
                    if (rest is not None and sess.anglicisms.words
                            and (sess.anglicisms.apply(acc_src, src) != acc_src
                                 or not sess.anglicisms.kept(
                                     acc_src, text[:-len(rest)] if rest else text, src))):
                        rest = None    # A segment translated before the name was resolved.
                    if acc_tr and rest is not None:
                        # A cached segment must not bypass final verification.
                        # Discard the reuse plan if it would carry a bad fact.
                        check_src = acc_src if _rest_semantic(rest) else text
                        if _fact_check(check_src, acc_tr)[0] != "ok":
                            rest = None
                    if acc_tr and rest is not None:
                        entry["mt_acc"] = acc_tr

                        entry["mt_src"] = rest
                        entry["mt_prev"] = ch._seg_prev()
                        entry["mt_ctx"] = [(s, src) for s, b in
                                           (getattr(ch, "seg_items", None)
                                            or [])[-2:] if b.get("tr")]
                        if not _rest_semantic(rest):
                            dlg_log(f"mt final {eid}: остаток "
                                    f"«{rest.strip()}» — пустой, перевода "
                                    f"не просим")

                            ok = False
                            ses0 = sess.epoch
                            with sess.lock:
                                if _job_alive(entry, stamp):
                                    entry["trans"] = acc_tr
                                    entry["trans_lang"] = dst
                                    sess.final_ids.add(eid)
                                    entry["state"] = "accepted"

                                    entry["pair"] = (entry.get("orig_raw")
                                                     or acc_src or "",
                                                     acc_tr)
                                    entry["rt_rev"] = int(
                                        entry.get("rt_rev", 0)) + 1
                                    entry.pop("rt_once", None)
                                    entry.pop("rt_key", None)
                                    MT_METRICS["terminal"]["accepted"] += 1
                                    MT_METRICS["e2e_ms"].append(
                                        (time.monotonic()
                                         - stamp["t0"]) * 1000)
                                    ok = True
                                    ses0 = sess.epoch
                            if not ok:
                                dlg_log(f"mt final {eid}: пузырь умер до "
                                        f"остатка — не коммитим")
                                return
                            hub.broadcast({"type": "trans", "id": eid,
                                           "trans": acc_tr, "trans_lang": dst,
                                           "draft": False,

                                           "session": ses0})

                            _stage_note(eid, "trans", time.monotonic())
                            _rt_request(entry, src, dst, stamp)
                            return
                        dlg_log(f"mt final {eid}: из {len(text)} знаков "
                                f"переводится остаток {len(rest)}")
                        text = rest

            dlg_log(f"mt {kind} {eid} {src}→{dst}: {len(text)} знаков (приватность .166)")

            hint = ""
            if mt is not None:
                try:
                    hint = mt_hint(sess.currency, mt._family(), CUR_MT_POLICY)
                except Exception:
                    hint = ""

            if not _job_alive(entry, stamp):
                return
            ctx = recent_ctx(eid, stamp.get("seq"))
            own = entry.get("mt_ctx") or []
            if own:
                ctx = (ctx or []) + own

            prev = prev_trans(eid, stamp.get("seq"))
            prev2 = entry.get("mt_prev")
            if clean:

                ctx, prev, prev2 = None, None, None
            fix_on = (kind == "final" and FIX_ASR and

                      not forced and
                      len(text) >= FIX_ASR_MIN
                      and not entry.get("fixed_once")

                      and not via_pipeline

                      and not RT

                      and (not relief() or CM_FIX_ASR))
            if fix_on and FIX_ASR_MODE == "before":
                text = _fix_bubble(entry, text, src, dst, stamp)

                # original-final time budget»)
                if stamp is not None:
                    stamp["src0"] = entry.get("orig") or ""

            cap = 256
            if kind == "draft" and getattr(mt, "backend", "") == "cpu":
                cap = DRAFT_CPU_TOKENS
            t_req = time.monotonic()

            ask_gate = _ask_gate(entry, text) if kind == "final" else None

            ask_kw = {"ask_gate": ask_gate} if ask_gate is not None else {}
            tr = mt.translate(text, src, dst, LANG_NAMES, hint=hint,
                              ctx=ctx, prev=prev, prev2=prev2,
                              echo_sim=MT_ECHO_SIM,
                              timeout=dl,
                              max_tokens=cap,

                              deadline=stamp["t0"] + dl, **ask_kw)
            if kind == "final" and not forced and mode == "auto" and tr and _rt_rel_offsets(text) & {-2, 2}:
                tr = _try_day_retry(entry, stamp, text, tr, src, dst, t_req, stamp["t0"] + dl,
                                    hint=hint, ctx=ctx, prev=prev, prev2=prev2,
                                    echo_sim=MT_ECHO_SIM, timeout=dl, max_tokens=cap, **ask_kw)
            if time.monotonic() - stamp["t0"] > dl:
                raise DeadlineExceeded("translation finished too late")
            gen = (time.monotonic() - t_req) * 1000
            MT_METRICS["gen_ms"].append(gen)

            if not _job_alive(entry, stamp):
                dlg_log(f"mt {kind} {eid}: сессия/движок/пузырь сменились "
                        f"во время генерации — не коммитим")
                return
            if kind in ("final", "segment"):

                dw = _draft_wait(entry)
                dlg_log(f"mt {kind} {eid}: генерация {gen:.0f} мс · "
                        f"{len(tr)} зн. · очередь "
                        f"{t_disp - stamp['t0']:.1f} с · с начала фразы "
                        f"{('%.1f с' % dw) if dw is not None else 'неизвестно'}"
                        f" · {getattr(mt, 'tok_s', 0):.0f} ток/с")
            cur = entry.get("mt_src") or entry.get("orig") or ""
            if kind == "final" and not _same_text(text, cur):

                if forced:

                    dlg_log(f"mt force {eid}: источник пузыря изменился "
                            f"({len(text)}→{len(cur)} зн.) — попытка снята")
                    _mt_fail(entry, "stale_source", True, stamp,
                             note="источник пузыря изменился во время "
                                  "ручной попытки", src=text)
                    return
                dlg_log(f"mt stale {eid}: просили {len(text)} знаков, в "
                        f"пузыре {len(cur)} — переводим заново")

                if not entry.get("stale_requeued") and cur \
                        and not entry.get("mt_retries") \
                        and _norm_cmp(cur) not in entry.get("mt_rejected", ()) \
                        and _ask_budget(entry, cur):
                    with sess.lock:
                        if entry.get("rev_dead"):
                            return
                        entry["stale_requeued"] = True
                        entry["mt_retries"] = 1

                    # newer revision»)
                    mtq.put(_mt_job(entry, cur, src, dst, "final"))
                return
            if kind == "draft" and eid in sess.final_ids:

                dlg_log(f"mt draft late {eid}: пузырь договорил — не рисуем")
                return
            if kind == "segment":

                if eid in sess.final_ids:
                    dlg_log(f"mt segment late {eid}: пузырь договорил — "
                            f"не рисуем")
                    return
                ch = MT_CH.get(eid)
                if ch is None or getattr(ch, "utt_id", None) != eid:
                    dlg_log(f"mt segment late {eid}: пузырь сменился — "
                            f"не рисуем")
                    return

                # session lock immediately before mutation and event

                ses0 = sess.epoch
                ok_seg = False
                with sess.lock:
                    if _job_alive(entry, stamp):
                        if box is not None:
                            box["tr"] = tr
                        acc = ch._seg_state()[1]
                        ok_seg = True
                        ses0 = sess.epoch
                if not ok_seg:
                    dlg_log(f"mt segment {eid}: пузырь убит или протух, "
                            f"пока ждал — не рисуем")
                    return
                dlg_log(f"mt segment {eid} ⇒ строка пузыря "
                        f"{len(acc)} знаков")
                hub.broadcast({"type": "trans", "id": eid, "trans": acc,
                               "trans_lang": dst, "draft": True,

                               "session": ses0})
                return
            if kind == "final":
                base = entry.get("mt_acc") or ""
                if base:
                    tr = _join_trans(base, tr)

                if forced:

                    verdict, why = "pass", ""
                else:
                    full_text = (entry.get("orig_raw") or entry.get("orig") or text) if base else text
                    verdict, why = _fact_check(full_text, tr)
                if verdict in ("contradiction", "doubt"):

                    entry["fact_doubt"] = True
                    entry["unverified"] = True
                    dlg_log(f"mt final {eid}: {why} — переводим как есть, "
                            f"метка непроверенности, пересказ как обычно")

                # dropped», «final_ids being resurrected»)
                ok = False
                ses0 = sess.epoch
                with sess.lock:
                    if _job_alive(entry, stamp):
                        entry["trans"] = tr
                        entry["trans_lang"] = dst

                        _mt_track(entry, "done", out=len(str(tr)),
                                  src=len(str(text)),
                                  att=int((stamp or {}).get("attempt") or 0))
                        sess.final_ids.add(eid)
                        entry["state"] = "accepted"

                        entry["pair"] = (entry.get("orig_raw")
                                         or entry.get("orig") or text, tr)
                        entry["rt_rev"] = int(entry.get("rt_rev", 0)) + 1
                        entry.pop("rt_once", None)
                        entry.pop("rt_key", None)
                        if forced or entry.get("unverified"):

                            entry["unverified"] = True
                            if forced:
                                entry["forced"] = True
                            entry["ctx_excl"] = True
                            entry.pop("pair", None)
                            entry.pop("prov", None)
                            entry.pop("mt_best", None)
                        MT_METRICS["terminal"]["accepted"] += 1
                        MT_METRICS["e2e_ms"].append(
                            (time.monotonic() - stamp["t0"]) * 1000)
                        ok = True
                        ses0 = sess.epoch
                if not ok:
                    dlg_log(f"mt final {eid}: пузырь умер во время "
                            f"перевода — не коммитим")
                    return

            # under the session lock immediately before mutation and event

            if kind == "draft":
                with sess.lock:
                    if not _job_alive(entry, stamp):
                        dlg_log(f"mt draft {eid}: пузырь умер перед эфиром "
                                f"— не рисуем")
                        return
                    ses0 = sess.epoch
            dlg_log(f"mt {kind} {eid} ⇒ {len(tr)} знаков (приватность .166)")
            hub.broadcast({"type": "trans", "id": entry["id"],
                           "trans": (_join_trans(entry.get("prefix") or "", tr)
                                     if kind == "draft" else tr),
                           "trans_lang": dst,
                           "draft": kind == "draft",

                           "doubt": bool(entry.get("fact_doubt")),

                           "unverified": bool(entry.get("unverified")),
                           "forced": bool(entry.get("forced")),

                           "session": ses0})

            _stage_note(eid, "draft1" if kind == "draft" else "trans",
                        time.monotonic())
            if fix_on and FIX_ASR_MODE == "after":

                with sess.lock:
                    if _job_alive(entry, stamp):
                        fixq.put(_fix_job(entry, text, src, dst))
            if kind == "final":
                _rt_request(entry, src, dst, stamp)
        except GenerationBudgetExceeded:

            if kind == "final" and _force_best(entry, stamp, text, dst,
                                               src=src, manual=forced):

                return
            _mt_fail(entry, "ask_budget", False, stamp,
                     note="превышен бюджет родных запросов на ревизию",
                     src=text)
        except (DeadlineExceeded, RequestTimeout, TimeoutError):

            if kind == "final" and _force_best(entry, stamp, text, dst,
                                               src=src, manual=forced):

                return
            _dl_miss(entry, kind, stamp, text, src, dst)
        except ConfabFailed as e:

            if kind == "final":

                cand = (getattr(e, "out", "") or "").strip()
                if entry.get("mt_acc") and cand:
                    cand = _join_trans(entry["mt_acc"], cand)
                    text = entry.get("orig_raw") or entry.get("orig") or text
                if cand:
                    entry["mt_best"] = {"rev": int(entry.get("mt_rev", 0)),
                                        "key": _norm_cmp(text),
                                        "text": cand, "code": "fact_guard",
                                        "reason": str(e)}
                entry.setdefault("mt_guard_code0", "fact_guard")
                if _force_publish(entry, stamp, text, dst, cand,
                                  "fact_guard", src=src, manual=forced):
                    return
                if _force_best(entry, stamp, text, dst, src=src,
                               manual=forced):
                    return
            _confab_miss(entry, kind, stamp, text, src, dst, str(e),
                         cand=getattr(e, "out", ""))
        except WrongLangFailed as e:

            if kind == "final" and _force_best(entry, stamp, text, dst,
                                               src=src, manual=forced):

                return
            _confab_miss(entry, kind, stamp, text, src, dst, str(e),
                         code="wrong_lang", cand=getattr(e, "out", ""))
        except Exception as e:

            if kind == "final" and entry.get("state") not in ("accepted", "failed"):
                _mt_fail(entry, "worker_error", True, stamp, note=type(e).__name__,
                         eng_state=getattr(mt, "state", "error"))
        finally:

            draft_busy.clear()
            mt_foreground.clear()
            mt_busy.clear()
            mt_gate.set()  # Also wake reverse translation on early continue.

    # A fresh frame per job releases text and callbacks before the next blocking get.
    while True:
        process_one()

# ---------------------------------------------------------------------------

CATALOG: list[dict] = []
load_state = {"asr": "disk", "mt": "disk",
              "vp": "disk"}   # disk | loading | ready | error
loading = False
load_epoch = 0
# Only the worker may resolve MT state until it publishes the new instance.
_installing_epoch = None
_model_selection = {}
_performance_selection = {}

def _gguf_gb(d: Path) -> float:
    store = model_trust.models()
    speech = store.path("asr_nemotron")
    p = speech if d == speech.parent else store.translation(d)
    try:
        return p.stat().st_size / 2**30 if p and model_trust.safe_destination(ROOT, p) else 0.0
    except OSError:
        return 0.0

def _quant_of(paths) -> str:
    ""
    tags: list[str] = []
    for p in paths:
        try:
            low = p.name.lower()
        except Exception:
            continue
        cand = []
        mm = re.search(r"[-._](q\d[a-z0-9_]*)\.(?:gguf|onnx)$", low)
        if mm:
            cand.append(mm.group(1).upper())
        for t in ("int4", "int8", "fp16"):
            if t in low:
                cand.append(t.upper())
                break
        for c in cand:
            if c not in tags:
                tags.append(c)
    return " · ".join(tags)

def build_catalog() -> list[dict]:
    ""
    from . import hw as hwmod
    m = CFG["models"]

    def mt_e(key, name, note):
        d = ROOT / m[key]
        s = _gguf_gb(d)
        g, c = hwmod.MEM.get(key, (round(s + 1.2, 1), round(s + 1.0, 1)))
        return {"id": key, "kind": "mt", "name": name, "note": note,
                "size_gb": round(s, 2), "quant": _quant_of([model_trust.models().path(key)] if s else []),
                "gpu_gb": g,
                "cpu_gb": c,
                "exists": s > 0.01}

    def vp_entries():
        ""
        out = []
        for e in (m.get("vp_models") or []):
            d = ROOT / str(e.get("file", ""))
            try:
                s = d.stat().st_size / 2**30 if d.exists() else 0.0
            except Exception:
                s = 0.0
            out.append({"id": str(e.get("id", "")), "kind": "vp",
                        "name": str(e.get("name") or e.get("id") or "?"),
                        "note": str(e.get("note") or "память о голосах стафа и клиента"),

                        "default": str(e.get("file", "")) == str(m.get("speaker", "")),
                        "size_gb": round(s, 2), "quant": _quant_of([d]),

                        "gpu_gb": (hwmod.VP_VRAM_GB if e.get("id") == "titanet" else float(e.get("gpu_gb") or 0.7)),
                        "cpu_gb": float(e.get("cpu_gb") or 1.0), "exists": s > 0.001})
        if not out:
            d = ROOT / m["speaker"]
            try:
                s = d.stat().st_size / 2**30 if d.exists() else 0.0
            except Exception:
                s = 0.0
            out.append({"id": "speaker", "kind": "vp", "name": "TitaNet-L",
                        "note": "память о голосах стафа и клиента",
                        "default": True,
                        "size_gb": round(s, 2), "quant": _quant_of([d]),
                        "gpu_gb": 0.7,
                        "cpu_gb": 1.0, "exists": s > 0.001})
        return out

    def diar_e():
        ""
        d = DIAR_DIR
        best = model_trust.models().path("diar")
        if best.parent != d or not best.is_file():
            best = None
        s = 0.0
        if best is not None:
            try:
                s = best.stat().st_size / 2**30
                ext = d / (best.name + "_data")
                if ext.exists():
                    s += ext.stat().st_size / 2**30
            except Exception:
                s = 0.0
        from . import gpu

        dgpu = (max(hwmod.DIAR_VRAM_MIN, round(s * 1.2 + 0.3, 1))
                if (best is not None and gpu.cuda_ready()) else 0.0)
        return {"id": "diar", "kind": "diar", "name": "Nemotron 3",
                "note": "разводит речь по колонкам: стаф / клиент",
                "size_gb": round(s, 2), "quant": _quant_of([best] if best else []),
                "gpu_gb": dgpu,
                "cpu_gb": round(s * 1.5 + 0.4, 1),
                "exists": s > 0.01}

    def nem_e():
        ""
        d = ROOT / m.get("asr_nemotron", "models/asr-nemotron")
        s = _gguf_gb(d)  # exclude sparse .prismpart and ordinary .part files
        g, c = hwmod.MEM.get("asr_nemotron", (round(s * 1.3 + 0.9, 1),
                                              round(s * 1.2 + 1.0, 1)))
        return {"id": "asr_nemotron", "kind": "asr", "name": "Nemotron ASR 0.6B",
                "languages": len(SUPPORTED),
                "note": "язык речи закрепляет программа: чужих языков в тексте нет",
                "size_gb": round(s, 2),
                "quant": _quant_of([model_trust.models().path("asr_nemotron")] if s else []) or "Q8_0",
                "gpu_gb": g,
                "cpu_gb": c,
                "exists": s > 0.05}

    tiny = {"id": asr_tiny.MODEL_ID, "kind": "asr", "name": "TinyASR",
            "languages": len(tiny_languages.LANGUAGES), "cpu_only": True,
            "note": "TinyASR + TinyLID", "quant": "INT4", "size_gb": round(sum(
                f["size"] for f in model_trust.models().files[asr_tiny.MODEL_ID]) / 2**30, 2),
            "gpu_gb": 0., "cpu_gb": .35, "exists": True}
    return _model_downloads.details([diar_e(),
            nem_e(),
            *([tiny] if asr_tiny.available() else []),
            mt_e(hwmod.MT_LITE, "Index 2B", "переводчик для процессора и видеокарт с небольшим объёмом памяти"),
            mt_e(hwmod.MT_MID, "Hy-MT2 7B", "баланс скорости и качества"),
            mt_e(hwmod.MT_HEAVY, "Index 9B", "переводчик с приоритетом качества"),
            *vp_entries()])

def _refresh_model_catalog():
    global CATALOG
    CATALOG = build_catalog()
    return CATALOG

_model_downloads = ModelDownloads(ROOT, _refresh_model_catalog, lambda msg: hub.broadcast(msg))

def vp_default_ent() -> dict:
    ""
    want = str(CFG["models"].get("speaker", ""))
    for e in (CFG["models"].get("vp_models") or []):
        if str(e.get("file", "")) == want:
            return dict(e)
    return {"file": want, "name": "TitaNet-L", "id": "titanet"}

def vp_entry(vid: str) -> dict | None:
    ""
    for e in (CFG["models"].get("vp_models") or []):
        if str(e.get("id")) == vid:
            return e
    return None

def _wipe_voices(role: str | None) -> None:
    ""
    with sess.lock:
        if role:
            sess.voice[role] = sess._fresh_voice()[role]
            sess.meter.reset_role(role)
            voice_gate.reset_role(role)
        else:
            sess.voice = sess._fresh_voice()
            sess.meter.reset()
            voice_gate.reset()

        if role in ("staff", None):
            sess.staff_confirmed = False
            sess._staff_check = None

        for ch in list(sess.channels.values()):
            stereo = getattr(ch, "stereo", None)
            if hasattr(stereo, "forget_role"):
                stereo.forget_role(role)
            ac = getattr(ch, "ac", None)
            if isinstance(ac, PairEngine):
                ac.forget_role(role)
            # Every balance measurement mixes the two roles. TW references
            # are client-only. Do not discard the PCM ring or clock state.
            ch._bal, ch._bal_n = 0., 0
            ch._side_obs = {}
            ch._side_last = (None, 0., None)
            ch._side_snap_pre = ch._side_snap = ch._side_snap_key = None
            if role != "staff":
                ch._tw_ref = deque(maxlen=TW_REF_MAX)
            if role != "client":
                ch._staff_misses = None
            cand = getattr(ch, "_bind_cand", None)
            if cand and (role is None or cand[1] == role):
                ch._bind_cand = None
            p = getattr(ch, "_pend_voice", None)
            if p is not None and (role is None or p.get("role") == role):
                ch._pend_voice = None
    if role != "client":

        _loud_reset("память голоса стёрта" if role else "память голосов стёрта")

    for ch in list(sess.channels.values()):
        if role:
            ch.bus.unrole(role)
            ch.enroll_shown[role] = -1
        else:
            ch.bus.reset()
            for r in ("staff", "client"):
                ch.enroll_shown[r] = -1
    for r in ((role,) if role else ("staff", "client")):

        sess.voice_ban[r] = []
        hub.broadcast({"type": "enroll", "role": r, "pct": 0, "done": False,
                       "session": sess.epoch})

def _close_bubble(uid, chan) -> None:
    ""
    if uid is None:
        return
    key = str(uid)
    def same(x) -> bool:
        return x is not None and str(x) == key
    with sess.lock:
        # A click may have left the client just as the joint translation
        # committed. Closing either old half now closes the visible turn.
        for item in reversed(sess.entries):
            if same(item.get("joined_from")):
                uid = item["id"]
                key = str(uid)
                break

        known = (any(same(e.get("id")) for e in sess.entries)
                 or any(same(f) for f in sess.final_ids)
                 or any(same(ch.utt_id)
                        for ch in sess.channels.values()))
        if not known or key in sess.dropped:
            return
        # Forget unverified evidence only. Accepted enrollment belongs to the session.
        v = sess.voice["staff"]
        if any(same(z.uid) for z in v.get("clock_pending", ())):
            v.pop("clock_pending")
        dead = [e for e in sess.entries if same(e.get("id"))]
        sess.prov_refs = deque((ref for ref in sess.prov_refs if not same(ref[0])),
                               maxlen=PROV_REF_MAX)
        for e in dead:

            e["rev_dead"] = True
        sess.entries[:] = [e for e in sess.entries
                             if not same(e.get("id"))]
        sess.final_ids.discard(uid)
        sess.final_ids = {f for f in sess.final_ids if not same(f)}

        # (audit: «On close, remove MT_CH and queued work for that ID»)
        MT_CH.pop(key, None)
        with _rtq_lock:
            for table in (rt_pending, rt_refs):
                for k in list(table):
                    if k[0] == sess.epoch and same(k[1]):
                        table.pop(k, None)
        sess.dropped.add(key)
        # Forget replay and continuation candidates too. A dismissed phrase
        # must not suppress the retry or keep a voice vector available for a join.
        removed = {key} | {str(e["joined_from"]) for e in dead if e.get("joined_from")}
        spans = [e["interval"] for e in dead if e.get("interval")]
        if spans:
            sess.recent[:] = [(ts, txt, iv) for ts, txt, iv in sess.recent
                              if not iv or not any(lo <= iv[0] < iv[1] <= hi
                                                  for lo, hi in spans)]
        for ch in list(sess.channels.values()):
            if str((getattr(ch, "_resume_prev", None) or {}).get("uid")) in removed:
                ch._resume_prev = None
            if any(str(i) in removed for i in (getattr(ch, "_resume_plan", None) or ())[:2]):
                ch._resume_plan = None
            if str((getattr(ch, "_last_entry", None) or {}).get("id")) in removed:
                ch._last_entry = None
            if same(ch.utt_id):
                Channel._forget_tiny_opening(ch)
                ch.closed_id = uid
                ch._pend_voice = None
                ch._bind_cand = None

                ch.vis_dead = True
                ch.live_text = ""
                ch.pend = None
        hub.broadcast({"type": "dropped", "id": key})

def _remember_banned(role: str, e, own=None, other=None) -> None:
    ""
    if not VOICE_BAN_ON or role not in ("staff", "client") or e is None:
        return
    v = np.asarray(e, dtype=np.float32)
    for label, refs in (("своей колонки", own), ("собеседника", other)):
        for ref in refs or []:
            sim = float(v @ ref)
            if sim >= SPEAKER_THR:
                dlg_log(f"voice ban: {role} не банит — голос похож на голос "
                        f"{label} (sim={sim:.2f}); пузырь только закрыт")
                return
    with sess.lock:
        now = time.monotonic()
        lst = [(b, t) for b, t in (sess.voice_ban.get(role) or [])
               if now - t <= VOICE_BAN_TTL]
        if any(float(v @ b) >= VOICE_BAN_X for b, _t in lst):
            sess.voice_ban[role] = lst
            return
        lst.append((v, now))
        del lst[:-VOICE_BAN_KEEP]
        sess.voice_ban[role] = lst
        n = len(lst)
    dlg_log(f"voice ban: {role} запомнила отторгнутый голос "
            f"(в списке {n}, срок {VOICE_BAN_TTL:.0f} с) "
            f"— такие фразы теперь отсекаются")

def models_ready() -> bool:

    if replay_mode():
        return True
    return load_state["asr"] == "ready" and load_state["mt"] == "ready"

LOAD_DONE = ("ready", "error", "disk")

def load_pending() -> bool:
    ""
    return any(k in load_state and str(load_state[k]) not in LOAD_DONE + ("off",)
               for k in ("asr", "mt", "vp"))

_DBG = bool(os.environ.get("LOCALSTAFF_DBG"))

def _mt_state_sync():
    if _installing_epoch == load_epoch:
        return
    if mt is None:
        if load_state["mt"] != "error":
            load_state["mt"] = "disk"
    else:

        load_state["mt"] = {"ok": "ready", "loading": "loading",
                            "error": "error", "off": "error",
                            "stopped": "disk", "cancelled": "disk"}.get(
                                mt.state, "loading")

_vram_signal = (None, None, "")

def _watch_vram(monitor):
    """Called only on the background status thread. Never change model placement."""
    global _vram_signal
    epoch = load_epoch
    session = sess.epoch if sess.active else None
    card = load_plan.get("gpu_kind")
    total = load_plan.get("total_vram_gb", 0.)
    enabled = (not cpu_product_mode() and models_ready() and not loading and total > 0
               and card in ("nvidia", "amd", "intel")
               and "gpu" in (load_plan.get("effective") or {}).values())
    level = ""
    try:
        if enabled:
            procs = (getattr(mt, "proc", None), getattr(speaker, "_proc", None))
            owned = {os.getpid()} | {p.pid for p in procs if getattr(p, "pid", None)}
            # Standard Windows counters first. Only NVIDIA has a usable
            # system-wide fallback here, cached for four seconds by asr.
            from .asr import free_vram_gb
            level = monitor.tick((epoch, frozenset(owned)), session, total, owned,
                                 free_vram_gb if card == "nvidia" else None)
        elif monitor.key is not None:
            monitor.close()
    except Exception:
        # A disabled counter provider cannot block load-state notifications.
        level = ""
    _vram_signal = (epoch, session, level)
    return _vram_warning()

def _vram_warning():
    if cpu_product_mode() or not sess.active:
        return None
    epoch, session, level = _vram_signal
    if epoch != load_epoch or session != sess.epoch:
        level = ""
    # A verified partial offload also deserves a warning when that fallback
    # has already freed the VRAM. Never flag deliberately CPU-based translation.
    if not level and (load_plan.get("effective") or {}).get("mt") == "gpu":
        off = getattr(mt, "offload_eff", None) or {}
        lg, lt = off.get("layers_gpu"), off.get("layers_total")
        if isinstance(lg, int) and isinstance(lt, int) and 0 <= lg < lt:
            level = "partial"
    return {"session": sess.epoch, "level": level} if level else None

def start_watcher():
    from .vram_watch import Watch

    def watch():
        global loading
        monitor = Watch()
        last = None
        while True:
            _mt_state_sync()

            if loading and _installing_epoch != load_epoch and not load_pending():
                loading = False
            key = (json.dumps(load_state), loading, _watch_vram(monitor))
            if key != last:
                last = key
                push_status()
            time.sleep(1.0 if loading else 2.0)
    threading.Thread(target=watch, daemon=True).start()

_load_guard = {"busy": False}

def do_load(msg: dict):
    global loading, load_epoch, mt_light, diar_note, diar_gpu, EXEC_MODE
    global _installing_epoch, _model_selection, _performance_selection
    if loading:
        return

    raw_mode = msg.get("execution_mode")
    new_mode = None
    if raw_mode is not None:
        new_mode = _valid_exec_mode(raw_mode)
        if new_mode is None:
            notice("mode_unknown", mode=str(raw_mode)[:60])
            return
    if sess.active and new_mode is not None and new_mode != EXEC_MODE:
        notice("mode_busy")
        return
    if (new_mode or EXEC_MODE) == "cpu" and (
            getattr(sess, "mic_profile", None) == "single" or
            getattr(sess, "mic_mode", None) == "single"):
        notice("cpu_single_mic")
        return
    # Validate against the scanned catalogue BEFORE tearing down a working set.
    if new_mode == "standard" and EXEC_MODE == "cpu":
        # Keep a working CPU session until the performance files are available.
        voices = [e for e in CATALOG if e["kind"] == "vp"]
        if ((voices and not any(e["exists"] for e in voices))
                or any(e.get("langid_bytes") for e in CATALOG if e["kind"] == "asr")):
            notice("performance_missing")
            return
    if ((new_mode or EXEC_MODE) == "standard" and not NO_DIAR
            and any(e["kind"] == "diar" and not e["exists"] for e in CATALOG)):
        notice("diar_required")
        return
    # Resolve the translator before stopping a working session. An older
    # client can omit its choice even on a machine with only Index 2B.
    from .hw import MT_LITE, MT_BY_SIZE
    # An omitted selection uses the normal-mode default. Performance mode
    # uses Nemotron even when the ASR itself is placed on the CPU.
    tiny = (new_mode or EXEC_MODE) == "cpu" and msg.get("asr_model") != "asr_nemotron"
    if tiny and (not asr_tiny.available() or not any(
            e["id"] == asr_tiny.MODEL_ID and e["exists"] for e in CATALOG)):
        notice("load_first")
        return
    msg = dict(msg, asr_model=asr_tiny.MODEL_ID if tiny else "asr_nemotron")
    if (new_mode or EXEC_MODE) == "cpu":
        msg = dict(msg, mt_model=MT_LITE)
    if CATALOG:
        installed = [e["id"] for e in CATALOG if e["kind"] == "mt"
                     and e["id"] in MT_BY_SIZE and e["exists"]]
        if "mt_model" not in msg and installed:
            paths = CFG["models"]
            default = next((k for k in installed if paths[k] == paths["mt_dir"]),
                           installed[0])  # catalog order is smallest first
            msg = dict(msg, mt_model=default)
        if msg.get("mt_model") not in installed:
            notice("mt_missing")
            return
    if sess.active:
        do_stop()
    change_mode = new_mode is not None and new_mode != EXEC_MODE
    if change_mode:
        EXEC_MODE = new_mode
        dlg_log(f"execution mode: {EXEC_MODE}")

    # Reclaim the previous MT/VP before measuring VRAM even on same-mode reload.
    if change_mode or asr is not None or mt is not None or speaker is not None:
        do_unload()
    load_epoch += 1
    _installing_epoch = load_epoch
    loading = True
    load_errors.clear()
    diar_note = ""

    if msg.get("diar_dev") is not None:
        diar_gpu = (_dev_norm(msg.get("diar_dev")) == "gpu")
    else:
        msg = dict(msg)
        msg["diar_dev"] = "gpu" if diar_gpu else "cpu"
    # CPU mode has a single translator and never delegates computation to a GPU.
    forced = {"asr_dev": "cpu", "mt_dev": "cpu",
              "vp_dev": "cpu", "diar_dev": "cpu"}
    if EXEC_MODE == "cpu":
        stale = [k for k, v in forced.items() if str(msg.get(k) or "") != v]
        if stale:
            msg = dict(msg)
            for k, v in forced.items():
                msg[k] = v
            dlg_log("cpu mode: fixed " + ",".join(sorted(stale)) +
                    " (stale controls)")

        diar_gpu = (_dev_norm(msg.get("diar_dev")) == "gpu")

    if EXEC_MODE != "cpu" and isinstance(msg.get("client_voice"), bool):
        if client_voice_mem != msg["client_voice"]:
            handle_cmd({"cmd": "client_voice", "on": msg["client_voice"]})
    _model_selection = {k: msg[k] for k in (
        "asr_model", "asr_dev", "mt_model", "mt_dev", "vp", "vp_dev", "diar", "diar_dev")
        if isinstance(msg.get(k), str)}
    allowed = supported_langs()
    with sess.lock:
        if sess.staff_lang not in allowed:
            prior = CFG["langs"].get("staff")
            sess.staff_lang = prior if prior in allowed else "ja"
            hub.broadcast({"type": "state", "staff_lang": sess.staff_lang})
        if any(c and c not in allowed for c in (sess.cust_lang, sess.cust_lang_pending)):
            sess.cust_lang = sess.cust_lang_pending = None
            sess.lang_mode = "auto"
            sess.lang_rev += 1
            hub.broadcast({"type": "lang", "lang": None, "auto": True, "rev": sess.lang_rev})
    if EXEC_MODE == "standard":
        _performance_selection = dict(_model_selection)
    reset_nemotron_probe()
    load_plan.clear()
    free_before = _measure_free()
    load_plan.update(_device_plan(msg, free=free_before))
    # Respect the effective plan when the channel is created later at Start.
    if EXEC_MODE != "cpu" and "diar" in load_plan.get("effective", {}):
        diar_gpu = load_plan["effective"]["diar"] == "gpu"

    load_plan["mt_cur"] = str(msg.get("mt_model") or "")
    for _n in load_plan.get("notes", []):
        dlg_log("placement: " + _n)
    for _c in load_plan.get("plan", {}).get("conflicts", []):
        dlg_log("placement: " + _c)

    mt_light = (_dev_norm(msg.get("asr_dev", "gpu")) != "gpu"
                and _dev_norm(msg.get("mt_dev", "gpu")) != "gpu")

    load_state.update({"asr": "loading", "mt": "loading", "vp": "planned"})
    notice("loading_models")
    # No extra GPU probe in the lifecycle coordinator. The next full status
    # comes from the worker or watcher.
    hub.broadcast({"type": "status", "loading": True, "ready": False,
                   "load_state": dict(load_state), "load_epoch": load_epoch,
                   "execution_mode": EXEC_MODE, "errors": [],
                   "full_langs": allowed, "auto_language": not _manual_cpu(),
                   "model_selection": dict(_model_selection)})
    threading.Thread(target=_run_load_worker, daemon=True,
                     args=(load_epoch, dict(msg))).start()

def _run_load_worker(epoch: int, msg: dict):
    """Never leave the form busy if a driver or setup step raises unexpectedly."""
    global _installing_epoch, loading
    try:
        _load_worker(epoch, msg)
    except Exception as exc:
        if epoch != load_epoch:
            return
        for key in ("asr", "mt", "vp"):
            if load_state.get(key) in ("loading", "planned"):
                load_state[key] = "error"
        load_errors.append(f"load: {type(exc).__name__}")
        _installing_epoch = None
        loading = False
        if isinstance(exc, model_trust.ModelError):
            dlg_log(str(exc))
            hub.broadcast({"type": "model_integrity", "key": exc.model,
                           "catalog": _refresh_model_catalog()})
        else:
            notice("load_failed")
        push_status()

def _diar_pending_gb() -> float:
    ""
    if NO_DIAR or not diar_gpu:
        return 0.0
    try:
        for ch in (getattr(sess, "channels", None) or {}).values():
            if getattr(ch, "diar", None) is not None:
                return 0.0
    except Exception:
        pass
    try:
        from . import gpu
        d = DIAR_DIR
        best = d / model_trust.models().path("diar").name
        if not best.is_file() or not gpu.cuda_ready():
            return 0.0
        s = best.stat().st_size / 2**30
        ext = d / (best.name + "_data")
        if ext.exists():
            s += ext.stat().st_size / 2**30
        from . import hw as hwmod
        return max(hwmod.DIAR_VRAM_MIN, round(s * 1.2 + 0.3, 2))
    except Exception:
        return 0.0

load_plan: dict = {}

def _dev_norm(v) -> str:
    ""
    s = str("" if v is None else v).strip().lower()
    if s in ("", "off", "none", "null"):
        return "off"
    if s.startswith("cpu"):
        return "cpu"
    if s == "gpu" or s.startswith("cuda") or s.startswith("vulkan"):
        return "gpu"
    return s

def _measure_free() -> float | None:
    ""
    try:
        from .asr import free_vram_gb
        v = free_vram_gb(force=True)
        return float(v) if v and v > 0 else None
    except Exception:
        return None

def _vp_gpu_gb_default() -> float:
    """TitaNet-L includes the CUDA process and its first embedding workspace."""
    from . import hw as hwmod
    return max((float(e["gpu_gb"]) for e in CATALOG if e.get("kind") == "vp" and e.get("gpu_gb")),
               default=hwmod.VP_VRAM_GB)

def _mt_real_model(msg: dict):
    """Use the verified release metadata for memory planning before model IO."""
    try:
        key = str(msg.get("mt_model", "mt_dir"))
        rel = (CFG.get("models") or {}).get(key)
        if not rel:
            return 0, {}
        from .mt import MT, _gguf_shape
        p = MT._find_model(ROOT / rel)
        if p is None:
            return 0, {}
        return model_trust.models().preflight(p, _gguf_shape)
    except Exception:
        return 0, {}

def _device_plan(msg: dict, hw: dict | None = None,
                 free: float | None = None, mt_bytes: int | None = None,
                 vp_gb: float | None = None) -> dict:
    ""
    from . import hw as hwmod, placement
    hw = _with_vram_policy(hw if hw is not None else hwmod.probe())
    vram = float(hw.get("vram_gb") or 0.0)
    req_raw = {"asr": str(msg.get("asr_dev") or "cpu"),
               "mt": str(msg.get("mt_dev") or "cpu"),
               "vp": str(msg.get("vp_dev") or "cpu"),
               "diar": str(msg.get("diar_dev") or "cpu")}

    req = {k: _dev_norm(v) for k, v in req_raw.items()}

    # explicitly on the cores, voice lock and diarization are off (not
    # instantiated). The mode overrides stale load fields
    if cpu_product_mode():
        req = {"asr": "cpu", "mt": "cpu", "vp": "off", "diar": "off"}
    notes: list[str] = []
    options: list[str] = []
    eff = dict(req)
    limiting = ""
    if eff["asr"] == "gpu" and vram <= 0.0:
        eff["asr"] = "cpu"
        limiting = "asr"
        notes.append("распознаватель: карты нет — ядра")
        options.append("распознаватель на ядрах — карты нет")
    profile = hwmod.vram_costs(hw)
    asr_need = profile["costs"]["asr"][1] if eff["asr"] == "gpu" else 0.
    if "gpu" in eff.values():
        asr_need += sum(peak for k, (_, peak) in profile["host"].items()
                        if eff[k] == "cpu" and (k != "mt" or msg.get("mt_model")))
    if free is None:
        notes.append("свободная видеопамять не измерена — бюджет по нулю, "
                     "полный план на карту не обещается")

    real_bytes, mt_shape = 0, {}
    if mt_bytes is None:
        real_bytes, mt_shape = _mt_real_model(msg)
        mt_bytes = real_bytes
        if not mt_bytes:
            mt_shape = {}
            for e in CATALOG:
                if (e.get("kind") == "mt"
                        and e.get("id") == str(msg.get("mt_model") or "")):
                    mt_bytes = int(float(e.get("size_gb") or 0.0) * 2 ** 30)
                    break
    if vp_gb is None:
        vp_gb = _vp_gpu_gb_default()
    vp_need = float(vp_gb) if eff["vp"] == "gpu" else 0.0
    diar_need = float(_diar_pending_gb()) if eff["diar"] == "gpu" else 0.0
    margin, rgb = profile["margin"], profile["reserve"]
    rmode = "fixed" if rgb else "auto"
    mt_key = str(msg.get("mt_model") or "")
    if mt_bytes:
        profile = hwmod.vram_costs(hw, {mt_key: mt_bytes / 2**30})
    mic = msg.get("mic_profile", getattr(sess, "mic_profile", None))
    wants_stream = (msg.get("asr_streaming") is not False and
                    (HYBRID_ASR == "1" or (HYBRID_ASR == "auto" and mic == "dual_omni")))
    projected = hwmod.forecast(profile, mt_key, eff, wants_stream)
    # Don't force partial MT just to reserve an optional second copy. When
    # tight, the shared decoder can still stream. Recheck the device at Start.
    twin = projected["twin"] if (free is not None and
            projected["required"] <= free) else 0.
    asr_need += twin

    def _plan(pending: float) -> dict:

        # correct backend and generation gates for NVIDIA, AMD and

        if eff["mt"] != "gpu":
            backend = "cpu"
        else:
            backend = ("cuda"
                       if str(hw.get("gpu_kind") or "nvidia") == "nvidia"
                       else "vulkan")
        return placement.plan_mt(
            backend=backend,
            free_gb=((float(free) - asr_need) if free is not None else None),
            model_bytes=int(mt_bytes or 0), shape=mt_shape,
            pending_gb=float(pending),
            parallel=CFG["mt"].get("parallel", "auto"),
            reserve_mode=rmode, reserve_gb=rgb, margin_gb=margin)

    if eff["mt"] == "cpu":
        card_room = ((float(free) - asr_need) if free is not None else None)

        def _room_ok(pending: float) -> bool:
            return (card_room is not None
                    and card_room - float(pending) >= margin + rgb)
    else:
        def _room_ok(pending: float) -> bool:
            # The GGUF plan covers weights and KV. Also allow for measured
            # process allocations that the file metadata cannot describe.
            mt_peak = profile["costs"].get(mt_key, (0., 0.))[1]
            return (free is not None and free + 1e-6 >= asr_need + pending + mt_peak + margin + rgb
                    and bool(_plan(pending)["full_gpu"]))

    if twin and eff["mt"] == "gpu" and not _room_ok(0.):
        asr_need -= twin
        twin = 0.
    budget = max(0., float(free or 0.) - asr_need)
    demoted: list[str] = []
    if eff["vp"] == "gpu" and not _room_ok(diar_need + vp_need):
        eff["vp"] = "cpu"
        vp_need = 0.0
        demoted.append("vp")
        limiting = limiting or "vp"
        notes.append("голосовой замок: рядом с переводчиком не хватило "
                     "видеопамяти — ядра (откат виден, выбор уважен)")
    if eff["diar"] == "gpu" and not _room_ok(diar_need + vp_need):
        eff["diar"] = "cpu"
        diar_need = 0.0
        demoted.append("diar")
        limiting = limiting or "diar"
        notes.append("диаризация: видеопамяти не хватило — ядра")
    pl = _plan(diar_need + vp_need)
    predicted = hwmod.forecast(profile, mt_key, eff, bool(twin))
    short = free is not None and predicted["required"] > free + 1e-6
    if short:
        notes.append("недостаточный запас на разговор с выбранными моделями")
        limiting = limiting or next((k for k in ("mt", "asr", "vp", "diar")
                                     if eff[k] == "gpu"), "")
    if eff["mt"] == "gpu" and (not pl["full_gpu"] or short):
        limiting = limiting or "mt"
        options.extend(["переводчик на ядра (mt_dev=cpu)",
                        "меньшая модель переводчика",
                        "меньший контекст переводчика"])
    if limiting in ("vp", "diar"):
        options.append("освободить видеопамять от других приложений")
    feasible = (not demoted and limiting == "" and eff == req)
    # ASR and VP will already be resident when MT samples free VRAM again.
    # Only reserve their post-load growth, never their resident weights.
    growth = {k: round(b - a, 3) for k in ("asr", "vp") if eff[k] == "gpu"
              for a, b in (profile["costs"][k],)}
    if eff["mt"] == "gpu" and mt_key in profile["costs"]:
        a, b = profile["costs"][mt_key]
        growth["mt"] = round(b - a, 3)
    return {"requested": req_raw, "effective": eff, "feasible": feasible,
            "vram": predicted,
            "gpu_kind": hw.get("gpu_kind"), "total_vram_gb": vram,
            "growth": growth, "margin_gb": margin, "reserve_gb": rgb,
            "pending_diar_gb": diar_need,
            "limiting": limiting, "options": options, "notes": notes,
            "plan": pl, "free_gb": free, "budget_gb": budget}

def _pending_dialog_gb():
    """At MT launch only diarization and conversation workspaces are pending."""
    pending = _diar_pending_gb()
    growth = load_plan.get("growth") or {}
    if getattr(asr, "device", "") in ("cuda", "vulkan"):
        pending += growth.get("asr", 0.) + (load_plan.get("vram") or {}).get("twin", 0.)
    if getattr(speaker, "device", "") in ("gpu", "cuda"):
        pending += growth.get("vp", 0.)
    return round(pending, 3)

def _verify_selection(msg: dict, cpu: bool):
    """Off the UI thread. Check only the active preset before opening any engine."""
    files = CFG["models"]
    store = model_trust.models()
    key = msg.get("mt_model", "mt_dir")
    directory = ROOT / files[key]
    if key == "mt_dir":
        key = next((k for k in model_trust.SHAPES if store.path(k).parent == directory), "")
    if key not in model_trust.SHAPES:
        raise model_trust.ModelError("mt")
    store.verify(key, directory, directory=True)
    if cpu and msg.get("asr_model") == asr_tiny.MODEL_ID:
        store.verify(asr_tiny.MODEL_ID, ROOT / "models/asr-tinyasr", directory=True)
    else:
        store.verify("asr_nemotron", ROOT / files.get("asr_nemotron", "models/asr-nemotron"), directory=True)
    store.verify("silero", ROOT / files["vad"])
    if not cpu:
        store.verify("langid", ROOT / files.get("langid", "models/langid"), directory=True)
        store.verify("titanet", ROOT / files["speaker"])
        if not NO_DIAR:
            store.verify("diar", DIAR_DIR, directory=True)

def _load_worker(epoch: int, msg: dict):
    global asr, mt, loading, speaker, speaker_id, speaker_name, speaker_rev
    global SPEAKER_THR, SPEAKER_NOT, CPU_PART_BASE, _installing_epoch
    if epoch != load_epoch:
        return
    _verify_selection(msg, cpu_product_mode())
    if epoch != load_epoch:
        return
    m = CFG["models"]
    # Size the CPU pools once per load. This does not change model choice,
    # translation context, the reverse pass or the GPU product mode.
    from . import hw as hwmod
    cpu_t = hwmod.cpu_tuning() if cpu_product_mode() else {}
    CPU_PART_BASE = float(cpu_t.get("partial_interval_s") or CPU_PARTIAL_EVERY)
    if cpu_t:
        dlg_log(f"CPU {cpu_t.get('rule')} — ASR {cpu_t.get('asr_threads')}, "
                f"MT {cpu_t.get('mt_threads')} пот., ритм {CPU_PART_BASE:g} с"
                + (f", ASR без перевода {cpu_t['asr_idle_threads']} пот."
                   if cpu_t.get("asr_idle_threads") else ""))

    def fresh():
        return epoch == load_epoch

    if not fresh():
        return
    eng = None
    try:
        tiny = cpu_product_mode() and msg.get("asr_model") == asr_tiny.MODEL_ID
        if tiny:
            eng = asr_tiny.TinyASR(cpu_t.get("asr_threads"))
            eng.prepare(sess.staff_lang, sess.cust_lang)
        else:
            eng = _load_nemotron(
                m, msg,
                threads=int(cpu_t.get("asr_threads") or 0),
                lid=not cpu_product_mode())
        if eng is None:
            raise RuntimeError("распознаватель не загрузился: Nemotron ASR "
                               "(весов models/asr-nemotron или библиотеки "
                               "transcribe-cpp не хватает?)")
        if fresh():
            asr = eng
            load_state["asr"] = "ready"
            _asr_currency_words()
            notice("asr_tiny" if tiny else "asr_nemotron")
        else:

            _close_engine(eng)
    except Exception as e:

        if eng is not None:
            try:
                _close_engine(eng)
            except Exception:
                pass
        if fresh():
            asr = None
            load_state["asr"] = "error"
            load_errors.append(f"распознавание: {e}")
    if fresh():
        push_status()

    if not fresh():
        return
    new_sp = None
    if cpu_product_mode():

        # process, no embeddings, no enrollment, no similarity checks.
        # Honest state: "disk" (not loaded), not a fake ready/error
        load_state["vp"] = "disk"
    else:
        try:
            vid = str(msg.get("vp") or "")
            ent = vp_entry(vid)
            if ent is None:

                ent = vp_default_ent()
            path = ROOT / str(ent.get("file", ""))
            if not path.exists():

                fb = ROOT / m["speaker"]
                if fb.exists() and fb != path:
                    notice("vp_default")
                    ent = vp_default_ent()
                    path = fb

            vp_eff = ((load_plan.get("effective") or {}).get("vp")
                      or str(msg.get("vp_dev") or "cpu"))
            model_trust.models().verify("titanet", path)
            new_sp = VpProxy(path, prefer_gpu=(vp_eff == "gpu"),
                             frontend=str(ent.get("frontend") or "nemo"),
                             root=ROOT, log=dlg_log)
            prev_id = speaker_id
            prev_sp = speaker
            dlg_log("voice: замок на " +
                    ("видеокарте (в отдельном процессе; падение карты программу "
                     "не роняет)" if new_sp.device == "gpu" else "процессоре"))
            if not new_sp.honest:
                dlg_log("voice: подпись с карты не совпала с процессорной — "
                        "замок остался на процессоре")
            if fresh():
                speaker = new_sp
                speaker_id = str(ent.get("id") or "")
                speaker_rev += 1

                if prev_sp is not None and prev_sp is not new_sp:

                    _close_engine(prev_sp)
                speaker_name = str(ent.get("name") or "TitaNet-L")
                load_state["vp"] = "ready"
                if SPEAKER_THR_AUTO:

                    thr = float(ent.get("thr") or 0) or 0.35
                    SPEAKER_THR = thr
                    SPEAKER_NOT = SPEAKER_THR * 0.4

                    voice_gate.retune(thr, cap_add=GATE_CAP_ADD)
                    voice_gate.reset()
                    dlg_log(f"voice model {path.name}: threshold {thr}")
                if prev_id and speaker_id and prev_id != speaker_id:

                    _wipe_voices(None)
                    dlg_log(f"voice: модель замка сменилась {prev_id} -> "
                            f"{speaker_id}, память голосов очищена")
                    notice("vp_model_change")
            else:

                try:
                    new_sp.stop()
                except Exception:
                    pass
        except Exception as e:
            if new_sp is not None:
                try:
                    new_sp.stop()
                except Exception:
                    pass
            if fresh():
                speaker = None
                speaker_id = speaker_name = ""
                speaker_rev += 1
                load_state["vp"] = "error"
                load_errors.append(f"голос: {e}")
        if fresh():
            push_status()

    if not fresh():
        return
    try:
        new_mt = MT(ROOT / m["llama_server"], ROOT / m[msg.get("mt_model", "mt_dir")],
                    None, port=int(CFG["mt"].get("port", 8181)),
                    external_url=CFG["mt"].get("external_url", ""),
                    ngl_mode=("gpu" if _dev_norm(msg.get("mt_dev")) == "gpu"
                      else "cpu"),
                    server_vulkan=ROOT / m.get(
                        "llama_server_vulkan",
                        "runtime/llama-vulkan/llama-server.exe"),
                    device=str(CFG["mt"].get("device", "auto")),
                    vram_gb=float(CFG["mt"].get("vram_gb", 0) or 0),
                    vk_compat=str(CFG["mt"].get("vk_compat", "auto")),
                    threads=((cpu_t.get("mt_threads") or "auto")
                             if cpu_product_mode() else
                             (CM_MT_THREADS if CM_ON and CM_MT_THREADS > 0
                              else "auto")),

                    reserve_gb=CFG["mt"].get("reserve_gb", "auto"),

                    pending_gb=_pending_dialog_gb(),

                    margin_gb=load_plan.get("margin_gb", CFG["mt"].get("margin_gb", 0.15)),

                    parallel=CFG["mt"].get("parallel", "auto"))
        if cpu_t:
            new_mt.http_threads = 3  # one inference, a control request and health
        new_mt.speech_codes = tiny_languages.LANGUAGES if tiny else SUPPORTED
        model_trust.models().verify_translation(new_mt.model)
        new_mt.start()
        if fresh():
            if cpu_t and eng is not None and asr is eng:
                from .cpu_runtime import configure_pools
                configure_pools(cpu_t, eng, new_mt, mt_busy, mtq)
            mt = new_mt
        else:
            new_mt.stop()
    except Exception as e:
        if fresh():
            mt = None
            load_state["mt"] = "error"
            load_errors.append(f"переводчик: {e}")
    if fresh():
        _installing_epoch = None
        _mt_state_sync()

        if mt is not None and mt.state == "off" and mt.note:
            load_errors.append(f"переводчик: {mt.note}")
        if not load_pending():
            loading = False
        push_status()

def _close_engine(engine):
    ""
    try:
        if engine is not None:
            for name in ("stop", "shutdown"):
                fn = getattr(engine, name, None)
                if fn is not None:
                    fn()
                    break
    except Exception:
        pass

_NEM_VULKAN = None

def reset_nemotron_probe():
    ""
    global _NEM_VULKAN
    _NEM_VULKAN = None

def nemotron_vulkan(force: bool = False) -> bool:
    ""
    global _NEM_VULKAN
    if _NEM_VULKAN is not None and not force:
        return _NEM_VULKAN
    try:
        # The settings probe can initialise ggml before the first ASR load.
        from app.asr_nemotron import vk_env, _unsupported_cuda
        for key, value in vk_env("gpu").items():
            os.environ.setdefault(key, value)
        import transcribe_cpp as tc
        _NEM_VULKAN = any(getattr(d, "kind", "") in ("vulkan", "cuda")
                          and getattr(d, "device_type", "") == "gpu"
                          and not _unsupported_cuda(d)
                          for d in tc.backends())
    except Exception:

        return False
    return _NEM_VULKAN

def _load_nemotron(m, msg, threads=0, lid=True):
    ""
    cfg = CFG.get("asr_nemotron", {}) or {}
    if not bool(cfg.get("enable", True)):
        dlg_log("asr_nemotron.enable=off — распознавание не грузим")
        return None

    dev = str(cfg.get("device") or "auto")
    if dev == "auto":
        try:
            from . import hw as hwmod
            try:
                vc = float(CFG["mt"].get("vram_gb") or 0)
            except Exception:
                vc = 0.0
            dev = hwmod.asr_device(hwmod.probe(cfg_vram=vc))
        except Exception:                       # noqa: BLE001
            dev = "cpu"

    # the mode overrides stale interface fields
    if cpu_product_mode():
        dev = "cpu"

    elif _dev_norm(msg.get("asr_dev")) == "cpu":
        dev = "cpu"
    elif _dev_norm(msg.get("asr_dev")) == "gpu":
        dev = "gpu"

    eng = None
    try:
        eng = NemotronASR(ROOT / m.get("asr_nemotron", "models/asr-nemotron"),
                          ROOT / m.get("langid", "models/langid"),
                          log_fn=dlg_log,
                          device=dev,
                          domain_vocab=bool(cfg.get("domain_vocab", True)),
                          terms_by_language=cfg.get("terms_by_language"),

                          # constructed at all; threads — budget for the
                          # native session
                          lid=lid, threads=threads, trust=model_trust.models())
    except Exception as ex:                       # noqa: BLE001
        dlg_log(f"nemotron-asr init failed: {ex}")
        return None
    if not getattr(eng, "available", False):
        notice("asr_nemotron_dead")
        dlg_log("nemotron-asr: весов models/asr-nemotron или библиотеки "
                "transcribe-cpp нет — распознавания не будет")
        _close_engine(eng)
        return None

    if not eng.warm():
        notice("asr_nemotron_dead")
        dlg_log("nemotron-asr: веса не загрузились — распознавания не будет")
        _close_engine(eng)
        return None
    return eng

def _vram_after_unload(runner=None, sleeper=None):
    ""
    import subprocess
    import time
    runner = runner or subprocess.run
    sleeper = sleeper or time.sleep
    last = None
    for i in range(3):
        try:
            out = runner(["nvidia-smi",
                          "--query-compute-apps=pid,used_memory",
                          "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=8).stdout
        except Exception:
            return None
        last = (out or "").strip()
        if not last or i == 2:
            break
        sleeper(1.0)
    return last

def do_unload():
    global asr, mt, loading, load_epoch, speaker, speaker_id, speaker_name
    global speaker_rev
    global diar_note
    load_epoch += 1
    diar_note = ""

    reset_nemotron_probe()
    if sess.active:
        do_stop()
    else:
        with sess.lock:
            _clear_dialog_work()
    _close_engine(asr)
    asr = None
    _close_engine(speaker)
    speaker = None
    speaker_id = speaker_name = ""
    speaker_rev += 1

    if mt:
        mt.stop()
    mt = None
    load_state.update({"asr": "disk", "mt": "disk",
                       "vp": "disk"})
    load_errors.clear()
    loading = False

    for ch in list(sess.channels.values()):
        try:
            ch.shutdown()
        except Exception:
            pass
    sess.channels.clear()
    load_plan.clear()
    gc.collect()
    notice("unloaded")

    try:
        out = _vram_after_unload()
        if out is not None:
            dlg_log(f"vram после выгрузки: {out or 'процессов с видеопамятью нет'}")
    except Exception:
        pass

    try:
        from .asr import free_vram_gb
        free_vram_gb(force=True)
    except Exception:
        pass
    push_status()

def asr_info() -> dict | None:
    ""
    if asr is None:
        return None
    info = {"model": asr.model_dir.name, "device": asr.device,
            "compute": asr.compute_type,
            "device_class": _dev_class(asr.device)}
    reason = getattr(asr, "fallback_reason", "") or ""
    if reason:
        info["reason"] = reason
    adapter = getattr(asr, "adapter", "") or ""
    if adapter:
        info["adapter"] = adapter
    return info

def aux_state() -> str:
    ""
    ch = getattr(sess, "channels", {}).get("shared")
    if ch is None:
        return "none"
    if getattr(ch, "aux", None) is not None:
        return "dual"
    return "single"

def pair_clock_state() -> dict:
    ""
    out = {"on": False, "sync": "off", "skew_ms": None, "residual_ms": None,
           "spread_ms": None, "drift_ppm": None, "src": None, "lvl": None,

           "reason": None, "sw": 0, "active_s": 0.0, "blocks": {},
           "gaps": None, "lag_s": None, "stale": False, "qual": None,
           "ac_a": None, "ac_b": None, "ac_gap": None}
    ch = getattr(sess, "channels", {}).get("shared")
    if ch is None:
        return out
    out["src"] = getattr(ch, "_asr_src", "a")
    out["reason"] = getattr(ch, "_src_reason", None)
    out["sw"] = int(getattr(ch, "_src_n", 0))
    out["active_s"] = round(float(getattr(ch, "_src_act_s", 0.0)), 1)
    out["blocks"] = dict(getattr(ch, "_src_blocks", {}) or {})
    try:
        out["lvl"] = ch._pair_level()
    except Exception:                       # noqa: BLE001
        pass
    ac = getattr(ch, "ac", None)
    if ac is None:
        out["sync"] = "no-engine"
        return out
    t1 = float(getattr(ch, "_tref", 0.0)) or time.monotonic()
    out["on"] = True
    out["sync"] = "unsync"
    try:
        out["sync"] = ac.sync_code(t1 - AC_SRC_SPAN, t1) or "ok"
        rs = ac.resample_state()
        out["residual_ms"] = rs.get("residual_ms")
        out["spread_ms"] = rs.get("spread_ms")

        out["gaps"] = rs.get("gaps")

        try:
            _th, _stale = ch._src_horizon(ac, t1)
            out["lag_s"] = round(max(0.0, t1 - _th), 2)
            out["stale"] = bool(_stale)

            _q = ac.quality(_th - AC_SRC_SPAN, _th)
            if isinstance(ac, PairEngine) and ac.profile == "dual_omni":
                out["adaptive"] = ac.adaptive_inputs(_th)
            out["qual"] = {"windows": _q.get("windows"),
                           "best": _q.get("best"),
                           "a": {k: _q.get("a", {}).get(k)
                                 for k in ("ok", "reason", "snr_db", "voiced",
                                           "noise_db", "clipped")},
                           "b": {k: _q.get("b", {}).get(k)
                                 for k in ("ok", "reason", "snr_db", "voiced",
                                           "noise_db", "clipped")}}
            for _s in ("a", "b"):
                _st = getattr(ch, "_ac_t_" + _s, None)
                out["ac_" + _s] = (round(float(_st[0]) + float(_st[1]) / SR, 3)
                                   if _st else None)
            out["ac_gap"] = (round(out["ac_a"] - out["ac_b"], 3)
                             if out["ac_a"] is not None
                             and out["ac_b"] is not None else None)
        except Exception:                   # noqa: BLE001
            pass
        if ac.calibrated:
            out["skew_ms"] = round(ac.skew_ms(), 1)
        out["drift_ppm"] = ac.drift_ppm()
    except Exception:                       # noqa: BLE001

        pass
    return out

_GPU_QUERY = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,"
              "utilization.gpu,clocks.mem,clocks.graphics",
              "--format=csv,noheader,nounits"]
_GPU_TTL = 2.0
_gpu_cache: list = [0.0, []]
_mic_names: dict = {}

def vram_rows() -> list:
    ""
    now = time.monotonic()
    if now - _gpu_cache[0] < _GPU_TTL:
        return _gpu_cache[1]
    rows: list = []
    try:
        out = subprocess.run(_GPU_QUERY, capture_output=True, text=True,
                             timeout=3.0).stdout
        for ln in out.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 7:
                rows.append({"i": int(p[0]), "name": p[1],
                             "used_mb": int(p[2]), "total_mb": int(p[3]),
                             "util": int(p[4]), "clk_mem": int(p[5]),
                             "clk_gfx": int(p[6])})
    except Exception:                       # noqa: BLE001
        rows = []
    _gpu_cache[0] = now
    _gpu_cache[1] = rows
    return rows

def _mic_name(dev) -> str:
    ""
    key = str(dev)
    if key in _mic_names:
        return _mic_names[key]
    try:
        nm = device_label(dev)
    except Exception:                       # noqa: BLE001
        nm = ""
    _mic_names[key] = nm or str(dev)
    return _mic_names[key]

def _cap_rate(ring) -> dict | None:
    ""
    try:
        rows = list(ring) if ring else []
        if len(rows) < 2:
            return None
        t0, t1 = float(rows[0][1]), float(rows[-1][1])
        span = max(1e-6, t1 - t0)
        nominal = float(SR) / float(BLOCK)
        got = (len(rows) - 1) / span
        return {"blocks": len(rows), "span_s": round(span, 2),
                "blocks_s": round(got, 2), "nominal": round(nominal, 2),
                "ratio": round(got / nominal, 4)}
    except Exception:                       # noqa: BLE001
        return None

def _cap_lag_ms(ring) -> float | None:
    ""
    try:
        if not ring:
            return None
        return round(max(0.0, time.monotonic()
                         - float(list(ring)[-1][1])) * 1000.0, 1)
    except Exception:                       # noqa: BLE001
        return None

def _ring_db(ring) -> float | None:
    ""
    try:
        v = [float(r[1]) for r in list(ring) if len(r) > 1]
        return round(sum(v) / len(v), 1) if v else None
    except Exception:                       # noqa: BLE001
        return None

def _aux_label(obj) -> str:
    ""
    if obj is None:
        return None
    m = re.search(r"mic[-_ ]?\d+", str(obj))
    if m:
        return m.group(0)
    return type(obj).__name__

def mic_diag_rows() -> list:
    ""
    rows: list = []
    for role, ch in (getattr(sess, "channels", {}) or {}).items():
        if ch is None:
            continue
        stereo = bool(getattr(ch, "shared", False))
        chn = 2 if stereo else 1
        row = {"role": role,
               "device": _mic_name(getattr(ch, "device", None)),
               "aux": (_aux_label(ch.aux)
                       if getattr(ch, "aux", None) is not None else None),

               "device_aux": (_mic_name(getattr(ch, "aux_device", None))
                              if getattr(ch, "aux", None) is not None
                              else None),
               "sr": SR, "channels": chn,
               "bits": 16,
               "kbps": int(SR * chn * 16 / 1000),
               "bytes_s": SR * chn * 2,
               "block": BLOCK,
               "block_ms": round(1000.0 * BLOCK / SR, 1),
               "asr_src": getattr(ch, "_asr_src", None),
               "q_blocks": 0, "q_s": 0.0,
               "gap_blocks": int(getattr(ch, "_gap_dropped_n", 0) or 0),
               "replay": None,
               "rate": _cap_rate(getattr(ch, "_ppcm", None)),
               "rate_aux": _cap_rate(getattr(ch, "_apcm", None)),
               "lag_ms": _cap_lag_ms(getattr(ch, "_ppcm", None)),
               "lag_aux_ms": _cap_lag_ms(getattr(ch, "_apcm", None)),
               "db": _ring_db(getattr(ch, "_pq", None)),
               "db_aux": _ring_db(getattr(ch, "_aq", None))}
        try:
            n = int(ch.q.qsize())
            row["q_blocks"] = n
            row["q_s"] = round(n * BLOCK / SR, 2)
        except Exception:                   # noqa: BLE001
            pass
        cap = getattr(ch, "acap", None)
        p = getattr(cap, "path", None) if cap is not None else None
        if p and (hasattr(cap, "eof") or str(p).lower().endswith(".wav")):
            row["replay"] = str(p).replace("\\", "/").rsplit("/", 1)[-1]
        for key, attr in (("input_a", "cap"), ("input_b", "acap")):
            stream = getattr(ch, attr, None)
            if stream is not None and hasattr(stream, "health"):
                h = stream.health()
                row[key] = {k: h.get(k) for k in ("device", "path", "adc", "lost_blocks", "overflows",
                            "mono_channel", "callback_errors", "reopens", "blocks")}
                if h.get("device") is not None and not hasattr(stream, "eof"):
                    row["device" if attr == "cap" else "device_aux"] = _mic_name(h["device"])
        ac = getattr(ch, "ac", None)
        if hasattr(ac, "input_processing"):
            row["processing"] = ac.input_processing(time.monotonic())
        rows.append(row)
    return rows

def _proc_pid(obj) -> int | None:
    ""
    for a in ("proc", "_proc"):
        pr = getattr(obj, a, None)
        pid = getattr(pr, "pid", None)
        if pid:
            return int(pid)
    return None

def diag_snapshot() -> dict:
    ""
    vpid = _proc_pid(speaker) if speaker is not None else None
    return {
        "ok": True,
        "at": time.time(),
        "execution_mode": EXEC_MODE,
        "cpu_only": cpu_only(),
        "busy": overloaded(),
        "queue_relief_s": (round(max(0., _sat_t + CM_OVERLOAD_COOL - time.monotonic()), 1)
                           if overloaded() else 0.),
        "slow_preview_cooldown_s": round(max(0., getattr(asr, "preview_cooldown", 0.)
                                             - time.monotonic()), 1),
        "mic_aux": aux_state(),
        "active": bool(getattr(sess, "active", False)),
        "models": {
            "asr": asr_info(),
            "mt": (mt.info() if mt is not None else None),
            "mt_plan": (getattr(mt, "last_plan", None) if mt is not None
                        else None),
            "mt_pid": _proc_pid(mt) if mt is not None else None,
            "vp": ({"device": speaker.device,
                    "demoted": getattr(speaker, "demoted", "") or "",
                    "requested": ("gpu" if getattr(speaker, "gpu_requested",
                                                   False) else "cpu"),
                    "providers": list(getattr(speaker, "providers", [])
                                      or []),
                    "why": ((getattr(speaker, "demoted", "") or "")
                            or getattr(speaker, "why", "") or ""),
                    "pid": vpid,
                    "stats": vp_stats()}
                   if speaker is not None else None),
            "diar": diar_status(),
        },
        "gpu": vram_rows(),
        "mic": mic_diag_rows(),
        "pair_clock": pair_clock_state(),
        "mt_metrics": {k: (sorted(v)[-5:] if isinstance(v, deque) else v)
                       for k, v in MT_METRICS.items()},
    }

_GPU_WORDS = ("gpu", "vulkan", "cuda", "dml", "directml")

def _dev_class(value) -> str | None:
    ""
    if value is None:
        return None

    s = str(value).strip().lower().split(":")[0].strip()
    if s in _GPU_WORDS:
        return "gpu"
    if s == "cpu":
        return "cpu"
    return None

def _postload_compare(plan: dict | None, mt, speaker, asr_st: dict | None,
                      diar_st: dict | None, free_gb: float | None,
                      catalog: list, hw_dict: dict | None) -> dict:
    ""
    from . import hw as hwmod
    plan = plan or {}
    req = plan.get("requested") or {}
    mismatch: list[str] = []
    codes: list[dict] = []

    layers_req = (getattr(mt, "last_plan", None) or {}).get("layers")
    off = getattr(mt, "offload_eff", None) or {}
    lg, lt = off.get("layers_gpu"), off.get("layers_total")
    partial = bool(lg and lt and int(lg) < int(lt))
    if partial:
        mismatch.append(
            f"переводчик: на карте {lg} из {lt} слоёв — план не выполнен "
            f"целиком")
        codes.append({"code": "mt_partial", "lg": lg, "lt": lt})

    dev_raw = {"asr": (asr_st or {}).get("device"),
               "mt": getattr(mt, "backend", None) if mt is not None else None,
               "vp": getattr(speaker, "device", None) if speaker else None,
               "diar": (diar_st or {}).get("device")}
    dev_eff = {k: _dev_class(v) for k, v in dev_raw.items()}
    ru = {"asr": "распознаватель", "mt": "переводчик",
          "vp": "голосовой замок", "diar": "диаризация"}
    dev_ru = {"gpu": "видеокарта", "cpu": "процессор"}
    devices = {}
    for k in ("asr", "mt", "vp", "diar"):
        want = str(req.get(k) or "")
        want_cl = _dev_class(want)
        eff = dev_eff.get(k)
        st = asr_st if k == "asr" else (diar_st if k == "diar" else None)
        devices[k] = {"requested": want, "requested_class": want_cl,
                      "effective": eff, "raw": dev_raw.get(k),
                      "reason": (st or {}).get("reason"),
                      "adapter": (st or {}).get("adapter")}
        if want_cl and eff and want_cl != eff:
            mismatch.append(
                f"{ru[k]}: запрошено {dev_ru.get(want_cl, want_cl)}, "
                f"фактически {dev_ru.get(eff, eff)}")
            codes.append({"code": "dev_mismatch", "engine": k,
                          "requested": want_cl, "effective": eff})

    offer = None
    mt_failed = partial or bool(dev_eff["mt"] and req.get("mt")
                                and dev_eff["mt"] != req.get("mt"))
    cur = str(plan.get("mt_cur") or "")
    if mt_failed and mt is not None and hw_dict and cur in hwmod.MEM:
        me = {e["id"]: e["exists"] for e in catalog if e["kind"] == "mt"}
        ae = {e["id"]: e["exists"] for e in catalog if e["kind"] == "asr"}
        try:
            rec = hwmod.recommend(_with_vram_policy(hw_dict), me, ae, free_gb=free_gb,
                                  mt_sizes=_catalog_mt_sizes(catalog))
            best = str(rec.get("mt_model") or "")
            if (best and best != cur and best in hwmod.MEM
                    and hwmod.MEM[best][0] < hwmod.MEM[cur][0]):
                name = next((e.get("name", "") for e in catalog
                             if e["id"] == best), "")
                offer = {"model": best, "name": name}
        except Exception:
            offer = None

    return {"layers": {"requested": layers_req, "gpu": lg, "total": lt,
                       "partial": partial},
            "devices": devices, "mismatch": mismatch, "offer": offer,
            "codes": codes, "auto_reload": False}

def _postload_status(free_gb: float | None) -> dict:
    ""
    from . import hw as hwmod
    h = None
    if mt is not None and hwmod.warm_done():
        try:
            h = hwmod.probe()
        except Exception:
            h = None
    return _postload_compare(load_plan, mt, speaker, asr_info(),
                             diar_status(), _reload_budget(free_gb), CATALOG, h)

_GPU_CAPS: dict | None = None

def _gpu_caps_probe() -> dict:

    global _GPU_CAPS
    from app.asr import free_vram_gb
    from app import gpu
    free = float(free_vram_gb() or 0.0)
    m_vk = CFG["models"].get("llama_server_vulkan",
                             "runtime/llama-vulkan/llama-server.exe")
    caps = {"free": free, "cuda": free > 0,
            "vulk": (ROOT / m_vk).exists(),
            "onnx": bool(gpu.onnx_providers(True))}
    _GPU_CAPS = caps
    return caps

def _reload_budget(free):
    """Capacity for a replacement stack, not just unused memory after Load."""
    before = load_plan.get("free_gb")
    if before is None or not (loading or asr is not None or mt is not None):
        return free
    if loading or free is None:
        return before
    # Never claim more than we observed before loading. If another program
    # has since taken VRAM, allow for it without charging our models twice.
    costs = load_plan.get("vram") or {}
    held = costs.get("peak" if sess.active else "load", 0.)
    if sess.active:
        held -= costs.get("twin", 0.)
    if getattr(asr, "_preview_session", None) is not None:
        from . import hw as hwmod
        held += hwmod.TWIN_GB.get(getattr(asr, "device", ""), 0.)
    return round(min(before, free + held), 2)

def _catalog_mt_sizes(catalog):
    return {e["id"]: float(e.get("size_gb") or 0.) for e in catalog
            if e["kind"] == "mt" and e["exists"]}

def _with_vram_policy(hardware):
    """Copy probe data. Settings may increase the safety margin or reserve."""
    from .mt import _parse_reserve
    mt_cfg = CFG["mt"]
    return dict(hardware, vram_reserve_gb=_parse_reserve(mt_cfg.get("reserve_gb"))[1],
                vram_margin_gb=mt_cfg.get("margin_gb"))

def _settings_costs():
    from . import gpu, hw as hwmod
    info = gpu.info()
    h = _with_vram_policy({"gpu_kind": info.get("kind"), "gen": info.get("gen")})
    return hwmod.vram_costs(h, _catalog_mt_sizes(CATALOG))

def status_payload() -> dict:
    from app.asr import free_vram_gb
    from app import gpu
    g = gpu.info()

    if cpu_product_mode():
        caps = _GPU_CAPS if _GPU_CAPS is not None else \
            {"free": 0.0, "cuda": False, "vulk": False, "onnx": False}
        free, cuda, vulk, onnx_gpu = (caps["free"], caps["cuda"],
                                      caps["vulk"], caps["onnx"])
    else:
        free = _gpu_caps_probe()
        cuda = free["cuda"]
        vulk = free["vulk"]
        onnx_gpu = free["onnx"]
        free = free["free"]
    # A measured zero on NVIDIA must not be mistaken for a missing probe
    # and converted into 90% of the card by the installer policy.
    budget = round(free, 2) if cuda or (not cpu_product_mode() and g["kind"] == "nvidia") else None
    return {"ready": models_ready(), "loading": loading,
            "full_langs": supported_langs(),
            "auto_language": not _manual_cpu(),
            "lang_locked": _language_locked(),
            "load_state": dict(load_state),
            "load_epoch": load_epoch,
            "model_selection": dict(_model_selection),

            "free_vram_gb": budget,
            "vram_budget_gb": _reload_budget(budget),
            "vram_warning": _vram_warning(),
            "gpu": {"kind": g["kind"], "name": g["name"]},

            "gpu_ok": {"asr": (None if cpu_product_mode()
                               else nemotron_vulkan()),
                       "mt": cuda or vulk,
                       "vp": onnx_gpu, "diar": onnx_gpu},
            "asr": asr_info(),
            "mt": mt.info() if mt else {"state": "disk"},

            "mt_plan": (getattr(mt, "last_plan", None) if mt else None),

            "placement": dict(load_plan),

            "postload": _postload_status(free),

            "lang_mode": sess.lang_mode,
            "lang_rev": sess.lang_rev,
            "cust_lang_pending": sess.cust_lang_pending,

            "execution_mode": EXEC_MODE,

            "cpu_only": cpu_only(),
            "busy": overloaded(),

            "mic_aux": aux_state(),

            "pair_clock": pair_clock_state(),
            "diar": diar_status(),
            "vp": ({"device": speaker.device, "id": speaker_id,
                    "name": speaker_name,

                    "demoted": getattr(speaker, "demoted", "") or "",

                    "requested": ("gpu"
                                  if getattr(speaker, "gpu_requested", False)
                                  else "cpu"),
                    "providers": list(getattr(speaker, "providers", []) or []),
                    "why": ((getattr(speaker, "demoted", "") or "")
                            or getattr(speaker, "why", "") or ""),

                    "stats": vp_stats()}
                   if speaker is not None else None),
            "active": sess.active,
            "dialog": sess.dialog_state,

            "stages": {r: dict(v) for r, v in STAGE_VIEW.items()},
            "stages_done": [dict(s) for s in STAGE_DONE],

            "diag_tail": _diag_tail_snapshot(),
            "ver": APP_VER,
            "errors": load_errors}

def push_status():
    hub.set_state(ready=models_ready(), errors=load_errors)
    hub.broadcast(dict(status_payload(), type="status"))

# ---------------------------------------------------------------------------
app = FastAPI(title="Local STAFF", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(LocalUI)
WEB = ROOT / "app" / "web"

APP_VER = (ROOT / "VERSION").read_text("ascii").strip()

# Edge starts in a fresh profile on every launch. Keep a single empty flag
# alongside the installation settings, never any speech or operator details.
_guide_flag = ROOT / "runtime" / ".guide-seen"
_guide_seen = False

def _guide_due() -> bool:
    if _guide_seen or sess.active:
        return False
    installed = {item["kind"] for item in CATALOG if item.get("exists")}
    if not {"asr", "mt"} <= installed:
        return False
    try:
        return not _guide_flag.is_file()
    except OSError:
        return True

def _mark_guide_seen() -> None:
    global _guide_seen
    if not _guide_due():
        return
    _guide_seen = True
    try:
        _guide_flag.parent.mkdir(exist_ok=True)
        _guide_flag.touch(exist_ok=False)
    except OSError:
        # A read-only installation must still reach microphone setup.
        pass

# The desktop WebView is private. Persist only the operator's explicit ordering,
# never a detection result, a list of suggestions or a conversation language.
_order_path = ROOT / "runtime" / "customer-order.json"
_ORDER_BYTES = 1024

def _read_customer_order():
    try:
        with _order_path.open("rb") as f:
            data = f.read(_ORDER_BYTES + 1)
        if len(data) <= _ORDER_BYTES:
            order = json.loads(data)
            if tiny_languages.valid_customer_order(order):
                return order
    except (OSError, ValueError, RecursionError):
        pass
    return []

@app.post("/api/customer-order")
async def customer_order_settings(request: Request):
    import tempfile
    if (request.url.hostname not in ("127.0.0.1", "localhost", "::1")
            or request.headers.get("origin") != str(request.base_url).rstrip("/")
            or request.headers.get("x-localstaff") != "customer-order"
            or request.headers.get("content-type", "").split(";")[0] != "application/json"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        return Response(status_code=403)
    try:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > _ORDER_BYTES:
                return Response(status_code=413)
            body.extend(chunk)
        order = json.loads(body)
    except (ValueError, RecursionError):
        return Response(status_code=400)
    if order != [] and not tiny_languages.valid_customer_order(order):
        return Response(status_code=422)
    if sess.active:
        return Response(status_code=409)
    tmp = None
    try:
        _order_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=_order_path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(json.dumps(order, separators=(",", ":")).encode("ascii"))
        os.replace(tmp, _order_path)
    except OSError:
        if tmp:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return Response(status_code=500)
    return Response(status_code=204)

_dict_path = ROOT / "runtime" / "anglicisms.json"
try:
    _dictionary = Dictionary.read(_dict_path)
except (OSError, ValueError, RecursionError):
    _dictionary = None    # Keep the server usable and never overwrite an unreadable file.

@app.post("/api/models/{key}/download")
@app.post("/api/models/{key}/cancel/{job}")
async def model_download(request: Request, key: str, job: int | None = None):
    """Local operator action, never a WebSocket command or an arbitrary URL."""
    if (request.url.hostname not in ("127.0.0.1", "localhost", "::1")
            or request.headers.get("origin") != str(request.base_url).rstrip("/")
            or request.headers.get("x-localstaff") != "models"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        return Response(status_code=403)
    if "job" in request.path_params:
        code = _model_downloads.cancel(key, job)
    elif sess.active or loading or _load_guard["busy"] or _lc_q.unfinished_tasks:
        code = 409
    else:
        code = _model_downloads.start(key, CATALOG, cpu=request.query_params.get("mode") == "cpu")
    result = _model_downloads.snapshot()
    if result["phase"] == "ready":
        # A local pack can finish before this HTTP reply beats the WS notification.
        result["catalog"] = CATALOG
    return JSONResponse(result, status_code=code,
                        headers={"Cache-Control": "no-store"})

@app.get("/api/anglicisms")
@app.post("/api/anglicisms")
async def dictionary_settings(request: Request):
    """Explicit operator settings only. No conversation or audio enters this endpoint."""
    global _dictionary
    headers = {"Cache-Control": "no-store"}
    if (request.url.hostname not in ("127.0.0.1", "localhost", "::1")
            or request.headers.get("x-localstaff") != "dictionary"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        return Response(status_code=403)
    if _dictionary is None:
        return Response(status_code=500)
    if request.method == "POST":
        if (request.headers.get("origin") != str(request.base_url).rstrip("/")
                or request.headers.get("content-type", "").split(";")[0] != "application/json"):
            return Response(status_code=403)
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > DICT_MAX_BYTES:
                    return Response(status_code=413)
                body.extend(chunk)
            candidate = Dictionary(json.loads(body))
        except InvalidTerm as exc:
            return JSONResponse({"line": exc.line}, status_code=422, headers=headers)
        except (ValueError, RecursionError):
            return Response(status_code=400)
        with sess.lock:
            if sess.active or loading:
                return Response(status_code=409)
            try:
                candidate.save(_dict_path)
            except OSError:
                return Response(status_code=500)
            _dictionary = candidate
    return JSONResponse({"words": _dictionary.words}, headers=headers)

@app.get("/")
async def index():

    return FileResponse(WEB / "index.html",
                        headers={"Cache-Control": "no-store"})

@app.get("/guide/{name}")
async def guide_asset(name: str):
    types = {"guide.js": "text/javascript", "copy.js": "text/javascript",
             "style.css": "text/css"}
    if name not in types:
        return Response(status_code=404)
    path = WEB / "guide" / name
    if not path.is_file():
        return Response(status_code=404)
    return FileResponse(path, media_type=types[name], headers={"Cache-Control": "no-store"})

@app.get("/fonts.css")
async def fonts_css():
    p = WEB / "fonts.css"
    if not p.exists():
        return Response("", media_type="text/css")
    return FileResponse(p, media_type="text/css")

@app.get("/fonts/{fname}")
async def fonts_file(fname: str):

    if "/" in fname or "\\" in fname or ".." in fname:
        return Response("not found", status_code=404)
    p = (WEB / "fonts" / fname).resolve()
    if p.parent != (WEB / "fonts").resolve() or not p.is_file():
        return Response("not found", status_code=404)
    return FileResponse(p, media_type="font/woff2")

@app.get("/img/models/{fname}")
async def model_logo(fname: str):

    if "/" in fname or "\\" in fname or ".." in fname:
        return Response("not found", status_code=404)
    p = (WEB / "img" / "logos" / fname).resolve()
    if p.parent != (WEB / "img" / "logos").resolve() or not p.is_file():
        return Response("not found", status_code=404)

    media = "image/svg+xml" if fname.lower().endswith(".svg") else None
    return FileResponse(p, media_type=media, headers={"Cache-Control": "no-store"})

@app.get("/favicon.ico")
async def favicon():

    p = WEB / "img" / "logos" / "logo.ico"
    if not p.is_file():
        return Response("not found", status_code=404)
    return FileResponse(p, media_type="image/x-icon")

@app.get("/api/diag")
async def diag_api():
    ""
    try:
        return diag_snapshot()
    except Exception as exc:                # noqa: BLE001
        return {"ok": False, "why": str(exc)[:120]}

@app.get("/api/status")
async def status():
    return dict(status_payload(), active=sess.active,
                staff_lang=sess.staff_lang, cust_lang=sess.cust_lang)

@app.get("/api/devices")
async def devices():
    return list_input_devices()

@app.get("/api/hw")
async def hw_api():
    ""
    from . import hw as hwmod
    try:
        vram_cfg = float(CFG["mt"].get("vram_gb") or 0)
    except Exception:
        vram_cfg = 0.0
    if not hwmod.warm_done():
        hwmod.warm(cfg_vram=vram_cfg)
        return {"status": "collecting"}
    h = _with_vram_policy(hwmod.probe(cfg_vram=vram_cfg))
    me = {e["id"]: e["exists"] for e in CATALOG if e["kind"] == "mt"}
    ae = {e["id"]: e["exists"] for e in CATALOG if e["kind"] == "asr"}

    # free_source=estimate.

    try:
        from .asr import free_vram_age_s
        free_gb = _measure_free()
        free_age_s = free_vram_age_s()
    except Exception:
        free_gb = None
        free_age_s = None

    models = [{"id": e["id"], "kind": e["kind"], "name": e["name"],
               "quant": e.get("quant", ""), "size_gb": e["size_gb"],
               "gpu_gb": e.get("gpu_gb"), "cpu_gb": e.get("cpu_gb")}
              for e in CATALOG if e["exists"]]
    return {"hw": h, "rec": hwmod.recommend(h, me, ae, free_gb=_reload_budget(free_gb),
                                             mt_sizes=_catalog_mt_sizes(CATALOG)),
            "free_age_s": free_age_s, "models": models}

@app.post("/api/quit")
async def quit_api():
    ""
    def _bye():
        time.sleep(1.2)
        os._exit(0)
    threading.Thread(target=_bye, daemon=True).start()
    return {"bye": True}

def _startup_plan(status: dict) -> dict | None:
    """Resolve the untouched form before Load can be clicked."""
    from . import hw as hwmod, gpu
    if status.get("loading") or status.get("ready") or sess.active:
        return None
    try:
        cpu = cpu_product_mode()
        h = {} if cpu else hwmod.probe(cfg_vram=float(CFG["mt"].get("vram_gb") or 0))
        caps = dict(status.get("gpu_ok") or {})
        if h.get("gpu_kind") != "nvidia" or not gpu.cuda_ready():
            caps.update(vp=False, diar=False)
        if NO_DIAR or _DIA_DEV in ("cpu", "off") or os.getenv("LOCALSTAFF_DIAR_CPU", "") not in ("", "0"):
            caps["diar"] = False
        installed = {e["id"]: e["exists"] for e in CATALOG if e["kind"] == "mt"}
        sizes = _catalog_mt_sizes(CATALOG)
        return hwmod.startup_plan(_with_vram_policy(h), installed, mt_sizes=sizes,
                                  free_gb=status.get("free_vram_gb"),
                                  gpu_ok=caps, cpu_mode=cpu)
    except Exception as exc:
        dlg_log(f"startup plan unavailable: {type(exc).__name__}")
        return None

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    hub.clients.add(ws)
    try:
        hello = {
            "type": "hello", **status_payload(),
            "show_guide": _guide_due(),

            "epoch": sess.epoch,
            "model_download": _model_downloads.snapshot(),
            "catalog": CATALOG,
            "performance_selection": dict(_performance_selection),
            "diar_required": not NO_DIAR,
            "active": sess.active, "staff_lang": sess.staff_lang,
            "lang_suggestions": sess.lang_suggestions if sess.active and not sess.cust_lang else (),
            "lang_turn": (getattr(sess.tiny_opening, "uid", None)
                          if sess.active and not sess.cust_lang else None),
            "cust_lang": sess.cust_lang, "mic_mode": sess.mic_mode,
            "mic_profile": sess.mic_profile,

            "mic_aux": aux_state(),
            "mic_class_eff": sess.mic_class_eff,
            "currency": sess.currency,

            "client_voice": voice_client_on(),

            "cpu_only": cpu_only(),
            "busy": overloaded(),
            "diar_gpu": diar_gpu,
            "devices": list_input_devices(),
            "quick_langs": [c for c in CFG["langs"].get("quick", []) if c in supported_langs()],
            "customer_order": tiny_languages.CUSTOMER_ORDER,
            "saved_customer_order": _read_customer_order(),
            "full_langs": supported_langs(),

            "audio": {"sr": SR, "dtype": "float32", "ch": 1, "block": BLOCK},
        }
        # Reconnect can happen between utterances. Only send meter values,
        # never audio, speaker vectors or a previous conversation's state.
        with sess.lock:
            if sess.active and sess.epoch == hello["epoch"] and speaker is not None:
                hello["enrollment"] = [
                    {"role": r, "session": sess.epoch,
                     "pct": sess.meter.pct(r), "done": sess.voice[r]["emb"] is not None}
                    for r in ("staff", "client") if r == "staff" or voice_client_on()
                ]
        hello["startup_plan"] = _startup_plan(hello)
        hello["vram_costs"] = _settings_costs()
        await ws.send_text(json.dumps(hello, ensure_ascii=False))
        while True:
            msg = json.loads(await ws.receive_text())
            handle_cmd(msg)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.clients.discard(ws)

def _asr_currency_words():
    ""
    if isinstance(asr, (NemotronASR, asr_tiny.TinyASR)):
        asr.english_hints = sess.anglicisms.hints
        asr.dialog_languages = ((sess.staff_lang, sess.cust_lang)
                                if (sess.cust_lang and sess.staff_lang)
                                or isinstance(asr, asr_tiny.TinyASR) else ())
    if not (CUR_ASR_BOOST and asr is not None):
        return
    try:
        asr.cur_words = asr_words(sess.currency,
                                  [sess.staff_lang, sess.cust_lang])
    except Exception as e:
        dlg_log(f"cur vocab: перевес не задан ({e})")

# ---------------------------------------------------------------------------

_lc_q: "queue.Queue" = queue.Queue()
_lc_thr = None
_lc_lock = threading.Lock()

def _lc_run(fn, *args, **kw):
    ""
    global _lc_thr
    with _lc_lock:
        if _lc_thr is None or not _lc_thr.is_alive():
            _lc_thr = threading.Thread(target=_lc_loop, daemon=True,
                                       name="lifecycle")
            _lc_thr.start()
    _lc_q.put((fn, args, kw))

def _lc_loop():
    while True:
        fn, args, kw = _lc_q.get()
        try:
            fn(*args, **kw)
        except Exception as e:
            try:
                if fn is do_start:
                    do_stop(silent=True, vp_park=False)
                    notice("start_failed")
                dlg_log(f"lifecycle: ошибка операции ({e})")
            except Exception:
                pass
        finally:
            _lc_q.task_done()

def handle_cmd(msg: dict):

    global load_epoch
    cmd = msg.get("cmd")
    if cmd in ("load", "start") and _model_downloads.busy():
        hub.broadcast(dict(_model_downloads.snapshot(), type="model_download", blocked=True))
        return
    if cmd == "guide_seen":
        _mark_guide_seen()
        return
    if cmd == "start":

        if loading or _load_guard["busy"]:
            notice("loading_wait")
            return
        if not models_ready():
            notice("load_first")
            return
        _lc_run(do_start, msg)
    elif cmd == "stop":

        do_stop(teardown=False)
        _lc_run(_sess_teardown)
    elif cmd == "load":

        # «don't spawn unbounded independent threads»)
        if loading or _load_guard["busy"]:
            notice("loading_wait")
            return
        _load_guard["busy"] = True

        def _bg_load(m=msg):
            try:
                do_load(m)
            except Exception:
                do_unload()
                notice("load_failed")
                raise
            finally:
                _load_guard["busy"] = False
        _lc_run(_bg_load)
    elif cmd == "unload":

        # «unload during pending load», «guard model publication atomically

        load_epoch += 1
        _lc_run(do_unload)
    elif cmd == "staff_lang":

        if sess.active or msg.get("lang") not in supported_langs():
            hub.broadcast({"type": "state", "staff_lang": sess.staff_lang})
            return
        sess.staff_lang = msg["lang"]

        if not sess.currency_manual:
            code = cur_for_lang(sess.staff_lang, sess.currency)
            if code != sess.currency:
                sess.currency = code
                _asr_currency_words()
                hub.broadcast({"type": "state", "currency": code})
        retranslate("staff_lang")
        _asr_currency_words()
        hub.broadcast({"type": "state", "staff_lang": sess.staff_lang})
    elif cmd == "cust_lang":
        # Auto-confirmation and manual selection race on the first turn.
        # Check and set under the same lock used for the auto commit.
        raw = msg.get("lang") or ""
        code = norm_lang(str(raw)) if raw else None
        with sess.lock:
            if "turn" in msg and (not sess.active or msg.get("session") != sess.epoch
                                  or msg.get("rev") != sess.lang_rev):
                return
            locked = _language_locked()
            accepted = not locked and (not raw or code in supported_langs())
            ask_again = False
            if accepted:
                first = getattr(sess, "tiny_opening", None)
                sess.tiny_opening = None
                if (code and sess.active and tiny_selected() and not sess.cust_lang
                        and sess.lang_mode == "auto"
                        and (sess.lang_suggestions or first or msg.get("turn") is not None)):
                    if (first and first.epoch == sess.epoch and first.rev == sess.lang_rev
                            and first.uid == msg.get("turn", first.uid)
                            and first.engine is asr and time.monotonic() < first.expires
                            and code != sess.staff_lang and first.staff == sess.staff_lang
                            and first.uid not in sess.dropped and first.uid not in sess.final_ids):
                        sess.tiny_opening = first._replace(chosen=code)
                    else:
                        ask_again = True
                sess.cust_lang_pending = sess.cust_lang = code
                sess.lang_suggestions = ()
                sess.lang_mode = "manual" if code else "auto"
                sess.lang_rev += 1
                sess.short_drops = 0
                _asr_currency_words()
        if locked:
            notice("lang_locked")
        if accepted:
            if code:
                hint_save(code)
            retranslate("cust_lang")
        hub.broadcast({"type": "lang", "lang": sess.cust_lang,
                       "auto": sess.lang_mode == "auto", "session": sess.epoch,
                       "rev": sess.lang_rev, "mode": sess.lang_mode,
                       "locked": _language_locked(), **({"repeat": True} if ask_again else {})})
    elif cmd == "ui_lang":
        if msg.get("lang") in ("ru", "ja", "en"):
            sess.ui_lang = msg["lang"]
    elif cmd == "retry_entry":

        _retry_entry(msg)
    elif cmd == "currency":
        code = str(msg.get("cur", "")).upper()
        if code in CURRENCIES:
            sess.currency_manual = True
        if code in CURRENCIES and code != sess.currency:
            sess.currency = code
            _asr_currency_words()

            retranslate("currency")
            hub.broadcast({"type": "state", "currency": code})
    elif cmd == "mic_profile":
        _apply_mic_profile(sess, msg.get("mode", ""))
    elif cmd == "mic_mode":

        if msg.get("mode") in ("dual", "single"):
            p = ("single" if msg["mode"] == "single" else
                 ("dual_cardioid" if sess.mic_profile == "dual_cardioid"
                  else "dual_omni"))
            _apply_mic_profile(sess, p)
    elif cmd == "devices":

        if msg.get("refresh") or msg.get("force"):
            devs = refresh_input_devices(
                min_gap=0.0 if msg.get("force") else 3.0)
        else:
            devs = list_input_devices()
        hub.broadcast({"type": "devices", "devices": devs})
    elif cmd == "levels":

        _probe_start(msg.get("indices") or [])
    elif cmd == "levels_stop":
        _probe_stop()
    elif cmd == "voice_reset":

        role = msg.get("role")
        # A delayed click must never reset the next conversation. Legacy
        # callers may omit the role to explicitly clear both voices.
        if role is not None and role not in ("staff", "client"):
            return
        if "session" in msg and (not sess.active or msg["session"] != sess.epoch):
            return
        _wipe_voices(role)
        notice(("vp_reset_" + role) if role else "voice_reset_done")
    elif cmd == "client_voice":

        global client_voice_mem
        client_voice_mem = bool(msg.get("on"))
        if not client_voice_mem:
            _wipe_voices("client")
        else:
            _wipe_voices(None)
        hub.broadcast({"type": "state", "client_voice": client_voice_mem})
    elif cmd == "vp_stats":

        hub.broadcast({"type": "vp_stats", "stats": vp_stats(),
                       "device": (getattr(speaker, "device", "")
                                  if speaker is not None else ""),
                       "id": speaker_id, "name": speaker_name})
    elif cmd == "diar_gpu":

        global diar_gpu
        diar_gpu = bool(msg.get("on"))
        hub.broadcast({"type": "state", "diar_gpu": diar_gpu})
    elif cmd == "bubble_close":

        _close_bubble(msg.get("id"), msg.get("chan"))

_probe: LevelProbe | None = None

def _probe_stop():
    ""
    global _probe
    if _probe is not None:
        try:
            _probe.stop()
        except Exception:
            pass
        try:
            _probe.join(0.6)
        except Exception:
            pass
        _probe = None

def _probe_start(indices):
    ""
    global _probe
    _probe_stop()
    if replay_mode():
        return
    idx = []
    for i in indices:
        try:
            idx.append(int(i))
        except (TypeError, ValueError):
            continue
    if not idx:
        return
    if _probe is not None and _probe.is_alive() and list(_probe.indices) == idx:

        return
    _probe = LevelProbe(idx, hub.broadcast)
    _probe.start()

_vp_warm_thr = None

def _vp_warm_kick():
    ""
    global _vp_warm_thr
    sp = speaker
    fn = getattr(sp, "warm", None)
    if sp is None or fn is None or getattr(sp, "stopped", False):
        return
    if getattr(sp, "_sock", None) is not None:
        return
    th = _vp_warm_thr
    if th is not None and th.is_alive():
        return
    def _run():
        try:
            fn()
        except Exception:
            pass
    _vp_warm_thr = threading.Thread(target=_run, daemon=True,
                                    name="vp-warm")
    _vp_warm_thr.start()

_overdue_thr = None
_overdue_stop = threading.Event()

def _overdue_watch():
    while not _overdue_stop.is_set():
        _overdue_stop.wait(5.0)
        try:
            for ch in list(sess.channels.values()):
                ch._watch_overdue()
        except Exception:
            pass

def _overdue_kick():
    ""
    global _overdue_thr
    _overdue_stop.clear()
    if _overdue_thr is not None and _overdue_thr.is_alive():
        return
    _overdue_thr = threading.Thread(target=_overdue_watch, daemon=True,
                                    name="overdue-watch")
    _overdue_thr.start()

def do_start(msg: dict):
    if loading:
        notice("loading_wait")
        return
    if not models_ready():
        notice("load_first")
        return

    # customer language in the payload itself — validated BEFORE
    # do_stop(silent), queue clearing, input streams and sess.active.
    # Empty/auto/__manual/unsupported/malformed — a localized reason,
    # cheap and side-effect free; a stale pending value does not fix it.
    if cpu_product_mode():
        raw = str(msg.get("cust_lang") or "").strip()
        pick0 = norm_lang(raw) if raw else ""
        auto = tiny_selected() and raw in ("", "auto")
        if not auto and (not raw or pick0 in ("", "auto", "__manual")
                         or pick0 not in supported_langs()):
            notice("lang_required")
            dlg_log(f"start(cpu): язык клиента не выбран "
                    f"(raw=«{raw[:24]}»)")
            return

    # the same physical microphone is rejected — early, with a localized
    # reason, before do_stop and any side effect (the former
    # warn-and-continue behavior is invalid in both modes). Single in CPU
    # mode is unavailable.
    mode_pre = (sess.mic_mode
                if sess.mic_mode in ("dual", "single") else "dual")
    if cpu_product_mode() and mode_pre != "dual":
        notice("cpu_single_mic")
        return
    for side in (("staff", "client") if mode_pre == "dual" else ("staff",)):
        expected = msg.get(side + "_endpoint")
        if expected is not None and not endpoint_matches(pick_device(msg.get(side + "_mic")), expected):
            notice("mic_missing")
            return
    if mode_pre == "dual":
        _m1 = msg.get("staff_mic")
        _m2 = msg.get("client_mic")
        _d1 = pick_device(None if _m1 in (None, "", "default", -1) else _m1)
        _d2 = pick_device(None if _m2 in (None, "", "default", -1) else _m2)

        if _d1 is None or _d2 is None:
            notice("mic_missing")
            return
        if (resolve_index(_d1) == resolve_index(_d2)
                or same_physical(_d1, _d2)):
            notice("mic_same_reject")
            return

    snap = (sess.cust_lang_pending, sess.lang_mode)
    if tiny_selected() and "cust_lang" in msg and msg.get("cust_lang") in ("", "auto", None):
        snap = (None, "auto")
        msg = dict(msg, cust_lang="")

    do_stop(silent=True, vp_park=False)
    with sess.lock:

        if sess.lang_mode == "auto":
            sess.cust_lang = None
        pend, pmode = snap
        if tiny_selected() and pmode == "auto":
            sess.lang_mode = "auto"
            sess.cust_lang_pending = sess.cust_lang = None
        if pend in supported_langs() and pmode == "manual":
            sess.cust_lang_pending = pend
            sess.lang_mode = "manual"
            sess.cust_lang = pend
            sess.lang_rev += 1

        pick = norm_lang(str(msg.get("cust_lang") or "")) or None
        if pick:
            if pick in supported_langs():
                if pick != sess.cust_lang:
                    sess.cust_lang_pending = pick
                    sess.lang_mode = "manual"
                    sess.cust_lang = pick
                    sess.lang_rev += 1
            else:
                dlg_log(f"start: cust_lang «{pick}» не в списке "
                        f"поддерживаемых — сохранён прежний выбор")
        # Freeze one settings snapshot for recognition, translation and round trip.
        sess.anglicisms = _dictionary or Dictionary([])
        if isinstance(asr, asr_tiny.TinyASR):
            order = msg["customer_order"] if "customer_order" in msg else _read_customer_order()
            asr.customer_weights = asr_tiny.customer_weights(order)
    _asr_currency_words()
    _probe_stop()
    dlg_log("=== new session (START) ===")
    dlg_log(path_note(2 if msg.get("mode") == "dual" else 1))

    if not cpu_product_mode():
        _vp_warm_kick()

    _overdue_kick()
    for role in ("staff", "client"):
        dev = msg.get(f"{role}_mic")

        dev = pick_device(None if dev in (None, "", "default", -1) else dev)
        if (role == "staff" or mode_pre == "dual") and not endpoint_matches(
                dev, msg.get(role + "_endpoint")):
            notice("mic_missing")
            do_stop(silent=True, vp_park=False)
            return
        sess.mics[role] = dev
        dlg_log(f"mic[{role}]: {device_label(dev) or dev}")

    acc = mic_access()
    if acc.get("allow") is False or acc.get("desktop") is False:
        notice("mic_access_denied")
        dlg_log(f"mic access: {acc.get('text') or 'запрет'}")

    mode = sess.mic_mode if sess.mic_mode in ("dual", "single") else "dual"
    same = resolve_index(sess.mics["staff"]) == resolve_index(
        sess.mics["client"]) or same_physical(sess.mics["staff"],
                                                sess.mics["client"])

    if mode == "dual" and same:
        dlg_log("оба выбора — один микрофон: второй поток на него не открывается")
        notice("mic_same_reject")
        do_stop(silent=True, vp_park=False)
        return
    aux = sess.mics["client"] if (mode == "dual" and not same) else None

    if mode == "dual" and not same and aux is None:
        notice("mic_open_fail", e="второй микрофон исчез")
        dlg_log("dual: второй вход пропал (горячее отключение) — профиль "
                "«два микрофона» молча в single не сворачивается")
        do_stop(silent=True, vp_park=False)
        return
    try:

        # hand off ownership when registration completes»)
        sess.merge_turns = msg.get("merge_turns") is not False
        _configure_hybrid(asr, getattr(sess, "mic_profile", None), msg)
        sess.channels["shared"] = Channel("shared", sess.mics["staff"],
                                          aux_device=aux)
    except Exception as e:
        notice("mic_open_fail", e=e)

        do_stop(silent=True, vp_park=False)
        return
    shared = True
    sess.active = True

    v2 = any(getattr(ch, "diar", None) is not None
             for ch in sess.channels.values())

    # diar_required does not block Start
    if not v2 and not NO_DIAR and not cpu_product_mode():
        notice("diar_required")

        do_stop(silent=True, vp_park=False)
        return
    hub.broadcast({"type": "session", "active": True, "shared": shared,
                   "mic_mode": mode, "mic_profile": sess.mic_profile,
                   "mic_class_eff": sess.mic_class_eff, "v2": v2,

                   "cust_lang": sess.cust_lang,
                   "lang_mode": sess.lang_mode,
                   "engines": {"diar": v2, "asr": getattr(asr, "device", ""),

                                "mt": (getattr(mt, "backend", "") if mt else ""),
                                "vp": (getattr(speaker, "device", "")
                                       if speaker else ""),

                                "diar_dev": (_diar_dev_fields()["device"]
                                             if v2 else "")},
                   "mics": sess.mics, "staff_lang": sess.staff_lang,

                   "epoch": sess.epoch})

    for mic in sess.channels:
        hub.broadcast({"type": "scores", "mic": mic, "staff": 0.0,
                       "client": 0.0, "decided": None, "on": False})
    for r in ("staff", "client"):
        hub.broadcast({"type": "enroll", "role": r, "pct": 0, "done": False,
                       "session": sess.epoch})

    hub.broadcast({"type": "lang", "lang": sess.cust_lang,
                    "auto": sess.lang_mode == "auto", "rev": sess.lang_rev,
                    "mode": sess.lang_mode,

                   "locked": _language_locked()})

    hub.broadcast({"type": "dialog", "state": "wait_client"})

def do_stop(silent=False, vp_park=True, teardown=True):

    if _dlg_file_on():
        try:
            _dlg_flush()
        except Exception:
            pass
    with _dlg_lock:
        _dlg_buf.clear()
    if not silent:
        dlg_log("=== STOP (session closed) ===")

    with sess.lock:
        sess.active = False

        sess.clear(keep_cust=silent)

    _asr_currency_words()

    _loud_reset("сессия остановлена")

    if teardown:
        _sess_teardown(vp_park)
    if not silent:
        hub.broadcast({"type": "cleared", "epoch": sess.epoch})

        hub.broadcast({"type": "lang", "lang": None, "auto": False})

        hub.broadcast({"type": "dialog", "state": "wait_client"})
    hub.broadcast({"type": "session", "active": False,

                   "epoch": sess.epoch})

def _sess_teardown(vp_park: bool = True) -> None:
    """Join stopped channels outside sess.lock. Queue cleanup ran at invalidation."""
    with sess.lock:
        channels = [(k, ch) for k, ch in sess.channels.items()
                    if not sess.active or getattr(ch, "epoch", sess.epoch) != sess.epoch]
    for key, ch in channels:
        try:
            ch.shutdown()
        except Exception:
            pass
        with sess.lock:
            if sess.channels.get(key) is ch:
                sess.channels.pop(key, None)

    if speaker is not None and vp_park and not sess.active:

        fn = getattr(speaker, "park", None)
        if fn is not None:
            try:
                fn()
            except Exception:
                pass

# ---------------------------------------------------------------------------
def _app_profile_root() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "localstaff-app")

def _app_profile_dir() -> str:
    ""
    return os.path.join(_app_profile_root(), "run-%d" % os.getpid())

def _edge_exe():
    ""
    if sys.platform != "win32":
        return None
    pf = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    pf2 = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    for p in (os.path.join(pf, r"Microsoft\Edge\Application\msedge.exe"),
              os.path.join(pf2, r"Microsoft\Edge\Application\msedge.exe")):
        if os.path.exists(p):
            return p
    return None

_EDGE_BANNED = ("Translate,AutoTranslate,EdgeTranslation,EdgeTranslate,"
                "msBrowserSignIn,BrowserSignin,EdgeSigninPromo,"
                "EdgeSigninDialogOnStartup,EdgeSyncPromo,EdgeSyncConfirm,"
                "EdgeImportPromo,EdgeImport,EdgeNotificationsPromo,"
                "EdgeShoppingAssistant,EdgeCollections,EdgeFollow,"
                "SpotlightExperiencesAndRecommendations")

def _edge_quiet_args() -> list:
    ""
    return ["--no-first-run", "--no-default-browser-check",
            "--disable-sync", "--disable-features=" + _EDGE_BANNED,

            "--disable-extensions",
            "--disable-component-extensions-with-background-pages"]

def open_browser(url: str):
    """Wait for the local listener, then use the EXE window or isolated Edge."""
    from .bootstrap import port_open, notify_window, native_window
    from urllib.parse import urlsplit
    # FastAPI invokes the startup hook just before uvicorn begins listening.
    # This function runs on its own thread, so never block the event loop.
    port = urlsplit(url).port
    deadline = time.monotonic() + 10.0
    while port and not port_open(port):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.04)
    if native_window(url):
        return
    url += f"?v={APP_VER}"
    exe = _edge_exe()
    if exe:
        try:
            proc = subprocess.Popen(
                [exe, f"--app={url}", f"--user-data-dir={_app_profile_dir()}",
                 "--window-size=1280,860"] + _edge_quiet_args(),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            notify_window(proc.pid)
            print("[browser] interface window opened (profile per run)")
            return
        except Exception:
            pass
    notify_window()
    for host in ("127.0.0.1", "localhost"):
        u = url.replace("127.0.0.1", host)
        try:
            flags = 0x08000000 if sys.platform == "win32" else 0
            subprocess.Popen(
                ["cmd", "/c", "start", "msedge", f"--app={u}",
                 "--window-size=1280,860"] + _edge_quiet_args(),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=flags)
            return
        except Exception:
            continue
    webbrowser.open(url)

@app.on_event("startup")
async def on_startup():
    global CATALOG
    hub.loop = asyncio.get_running_loop()
    CATALOG = build_catalog()
    hint_load()
    start_watcher()
    threading.Thread(target=mt_worker, daemon=True).start()

    threading.Thread(target=_gpu_caps_probe, daemon=True,
                     name="gpucaps").start()
    threading.Thread(target=fix_worker, daemon=True,
                     name="fixq").start()
    threading.Thread(target=rt_worker, daemon=True,
                     name="rtq").start()

    try:
        vcfg = float(CFG["mt"].get("vram_gb") or 0)
    except Exception:
        vcfg = 0.0
    from . import hw as hwmod

    try:
        _pin = hwmod.pin_index(CFG["mt"].get("gpu_index"))
    except Exception:
        _pin = None
    try:
        _early = hwmod.early_index()
    except Exception:
        _early = None
    if _pin is not None and _early is not None and _pin != _early:

        dlg_log(f"gpu pin: настройки просят карту {_pin}, а движки поднялись "
                f"на {_early} — полный переезд после перезапуска")
    if _pin is None:

        try:
            _gpulist = hwmod.gpu_list()
        except Exception:
            _gpulist = []
        try:
            _pin = hwmod.default_pin()
        except Exception:
            _pin = None
        if _pin is not None:
            _cards = ", ".join(f"{i} «{nm}» своб. {fr:.1f} ГБ"
                               for i, nm, fr, _t in _gpulist)
            dlg_log(f"gpu pin: карт {len(_gpulist)} [{_cards}] — "
                    f"берём {_pin}, модели на одной карте")
    try:
        _pin_note = hwmod.apply_pin(_pin)
    except Exception as e:
        _pin_note = f"не задан ({e})"
    dlg_log(f"gpu pin: {_pin_note}"
            + (f", карта «{hwmod.gpu_name(_pin)}»" if _pin is not None else ""))
    hwmod.warm(cfg_vram=vcfg, gpu_index=_pin)

    def _boot_log():
        dlg_log(f"=== Local STAFF v{APP_VER}: старт, python "
                f"{sys.version.split()[0]} ===")

        note = mic_access_note()
        if note:
            dlg_log(f"mic access: {note}")
        try:
            from . import gpu as gpum
            g = gpum.info()
            if gpum.ort_gpu_attached():
                ort = "прикреплён"
            elif gpum.ort_gpu_present():

                ort = "есть, но не прикреплён"
            else:
                ort = "нет"
            dlg_log(f"boot: gpu={g['kind']} "

                    f"«{g['name'] or (g['kind'] + '-карта без имени')}» "
                    f"gen={g['gen'] or '?'}, "

                    f"igpu=«{g.get('igpu') or 'нет'}», "
                    f"vulkan_vram={gpum.vulkan_vram_gb()} ГБ, "
                    f"vram_cfg={vcfg or 'нет'}, ortgpu={ort}")
        except Exception as e:
            dlg_log(f"boot: gpu не определился: {e}")
    threading.Thread(target=_boot_log, daemon=True).start()
    if CFG["server"].get("open_browser", True) \
            and not os.environ.get("LOCALSTAFF_NO_BROWSER"):
        threading.Thread(
            target=open_browser, daemon=True,
            args=(f"http://127.0.0.1:{CFG['server']['port']}/",)).start()
    elif not os.environ.get("LOCALSTAFF_NO_BROWSER"):
        # open_browser=false deliberately starts only the local server.
        from .bootstrap import notify_window
        notify_window()

# ---------------------------------------------------------------------------
_JOB_HANDLE = None

def attach_kill_job():
    ""
    global _JOB_HANDLE
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", ctypes.c_uint32),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", ctypes.c_uint32),
                        ("SchedulingClass", ctypes.c_uint32)]

        class IOCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount",
                "OtherOperationCount", "ReadTransferCount",
                "WriteTransferCount", "OtherTransferCount")]

        class ExtLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits),
                        ("IoInfo", IOCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        KILL_ON_CLOSE = 0x00002000
        SILENT_BREAKAWAY = 0x00200000
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, ctypes.c_uint32]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        hjob = k32.CreateJobObjectW(None, None)
        if not hjob:
            return

        def _set(flags):
            info = ExtLimits()
            info.BasicLimitInformation.LimitFlags = flags
            return k32.SetInformationJobObject(
                hjob, 9, ctypes.byref(info), ctypes.sizeof(info))

        if not _set(KILL_ON_CLOSE):
            k32.CloseHandle(hjob)
            return
        cur = wintypes.HANDLE(k32.GetCurrentProcess())
        if not k32.AssignProcessToJobObject(hjob, cur):

            if not _set(KILL_ON_CLOSE | SILENT_BREAKAWAY) or \
                    not k32.AssignProcessToJobObject(hjob, cur):
                k32.CloseHandle(hjob)
                return
        _JOB_HANDLE = hjob
    except Exception:
        pass

def main():
    global EXEC_MODE
    attach_kill_job()

    EXEC_MODE = _mode_default()
    # Session is created before hardware detection. Resolve the unusable
    # single default once, before hello. Never replace a configured pair.
    if cpu_product_mode() and sess.mic_profile == "single":
        _apply_mic_profile(sess, "dual_omni")
    dlg_log(f"execution mode default: {EXEC_MODE}")
    import uvicorn
    print("Local STAFF - local translation server")
    print(f"Open in browser: http://127.0.0.1:{CFG['server']['port']}/")
    uvicorn.run(app, host=CFG["server"]["host"], proxy_headers=False,
                port=int(CFG["server"]["port"]), log_level="warning")

if __name__ == "__main__":
    main()
