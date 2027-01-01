# -*- coding: utf-8 -*-
""
from __future__ import annotations

import re

OVERHEAD_EST_GB = {"cuda": 0.30, "vulkan": 2.2, "cpu": 0.0}

MARGIN_GB = 0.15

CTX_LADDER = (6144, 4096, 3072, 2048)

KV_UNKNOWN_GB = 0.8

MIN_SLOT_CTX = 1024
MAX_SLOTS = 8

RS_MIB_PER_LAYER_SEQ = 0.80

def rs_layers(shape, layers):
    ""
    rl = (shape or {}).get("recurrent_layers")
    if isinstance(rl, dict):
        try:
            t = int(rl.get("trues") or 0)
        except (TypeError, ValueError):
            t = 0
        if t > 0:
            tot = int(layers or 0)
            return min(t, max(1, tot))
    return 0

def rs_gb(shape, layers, slots):
    ""
    t = rs_layers(shape, layers)
    if not t:
        return 0.0
    return t * max(1, int(slots or 1)) * RS_MIB_PER_LAYER_SEQ / 1024.0

def kv_gb(shape, ctx, layers, dtype_bytes: int = 2):
    ""
    if not ctx or int(ctx) <= 0 or not shape or not layers:
        return None
    hkv = shape.get("attention.head_count_kv")
    if isinstance(hkv, list):
        hkv = hkv[0] if hkv else 0
    dim = shape.get("attention.head_dim")
    if isinstance(dim, list):
        dim = dim[0] if dim else 0
    heads = shape.get("attention.head_count")
    if isinstance(heads, list):
        heads = heads[0] if heads else 0
    emb = shape.get("embedding_length")
    if isinstance(emb, list):
        emb = emb[0] if emb else 0
    if not dim and heads and emb:
        dim = float(emb) / float(heads)
    if not hkv or not dim:
        return None
    att = int(layers) - rs_layers(shape, layers)
    if att < 1:
        att = 1
    per_tok = 2 * att * int(hkv) * float(dim) * int(dtype_bytes)
    return per_tok * int(ctx) / 2 ** 30

def kv_for_ctx(shape, layers, ctx):
    ""
    v = kv_gb(shape, ctx, layers)
    if v is not None:
        return v, True
    bound = KV_UNKNOWN_GB * max(1, int(ctx)) / 6144.0
    return bound, False

_OFFLOAD_RX = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers")
_KVBUF_RX = re.compile(
    r"llama_kv_cache[^\n]*?buffer size\s*=\s*([\d.]+)\s*MiB")

_RSBUF_RX = re.compile(
    r"llama_memory_recurrent[^\n]*?buffer size\s*=\s*([\d.]+)\s*MiB")

def parse_offload(text: str) -> dict:
    ""
    out: dict = {}
    if not text:
        return out
    m = _OFFLOAD_RX.search(text)
    if m:
        out["layers_gpu"] = int(m.group(1))
        out["layers_total"] = int(m.group(2))
    kvs = [float(x) for x in _KVBUF_RX.findall(text)]
    if kvs:
        out["kv_mib"] = round(sum(kvs), 2)
    rs = [float(x) for x in _RSBUF_RX.findall(text)]
    if rs:
        out["rs_mib"] = round(sum(rs), 2)
    return out

_TIMING_RX = re.compile(
    r"=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    r"(?:.*?([\d.]+)\s*tokens per second)?")

def _timing_nums(line: str):
    m = _TIMING_RX.search(line or "")
    if not m:
        return None
    tok_s = m.group(3)
    return {"ms": float(m.group(1)), "tokens": int(m.group(2)),
            "tok_s": float(tok_s) if tok_s else None}

def parse_timings(text: str):
    ""
    pre = dec = None
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s.startswith("prompt eval time"):
            pre = _timing_nums(s)
        elif s.startswith("eval time"):
            dec = _timing_nums(s)
    if pre is None and dec is None:
        return None
    return {"prefill": pre, "decode": dec}

def plan_mt(*, backend: str = "cuda", free_gb, free_source: str = "unknown",
            free_age_s=None, model_bytes: int = 0, shape=None, layers: int = 0,
            ctx: int = 6144, parallel="auto", reserve_mode: str = "auto",
            reserve_gb: float = 0.0, pending_gb: float = 0.0,
            overhead_gb=None, overhead_measured: bool = False,
            margin_gb=None, np_supported: bool = True,
            explicit_ctx: bool = False, explicit_parallel: bool = False,
            explicit_layers=None, ctx_ladder=CTX_LADDER):
    ""
    conflicts: list[str] = []
    ctx = int(ctx or 6144)

    layers_eff = int(layers or 0)
    if not layers_eff and shape:
        try:
            layers_eff = int(shape.get("block_count") or 0)
        except (TypeError, ValueError):
            layers_eff = 0

    layers_total = max(1, layers_eff + 1) if layers_eff else 1

    if overhead_gb is None:
        overhead = float(OVERHEAD_EST_GB.get(backend, 0.30))
        overhead_source = "measured" if overhead_measured else "estimate"
    else:
        overhead = float(overhead_gb)
        overhead_source = "measured" if overhead_measured else "config"
    margin = MARGIN_GB if margin_gb is None else float(margin_gb)
    pending = max(0.0, float(pending_gb or 0.0))

    model_gb = (float(model_bytes) / 2 ** 30) if model_bytes else 0.0

    reserve_gb = float(reserve_gb or 0.0)
    if reserve_mode != "fixed" or reserve_gb <= 0:
        reserve_mode = "auto"
    if reserve_mode == "fixed" and reserve_gb <= 0:
        reserve_mode = "auto"

    want = parallel
    if isinstance(want, str) and want.strip().isdigit():
        want = int(want.strip())
    if isinstance(want, int) and want > 0:
        slots = min(want, MAX_SLOTS)
    elif backend == "cpu":
        slots = 1
    elif not np_supported:
        slots = 1
    else:
        slots = 2

    rs_sel = rs_gb(shape, layers_eff, slots)
    rs_n = rs_layers(shape, layers_eff)

    out = {
        "backend": backend, "free_gb": free_gb, "free_source": free_source,
        "free_age_s": free_age_s, "model_bytes": int(model_bytes),
        "layers_total": layers_total,
        "overhead_gb": overhead, "overhead_source": overhead_source,
        "margin_gb": margin, "pending_gb": pending,
        "reserve_mode": reserve_mode, "reserve_gb": reserve_gb,
        "np_supported": bool(np_supported),
        "slots_requested": parallel, "slots_selected": slots,
        "ctx_requested": ctx,
    }

    if free_gb is None:
        out.update(layers=0, full_gpu=False, ctx_selected=ctx,
                   slot_ctx=ctx // max(1, slots), kv_gb=0.0, kv_known=False,
                   kv_basis="unknown", rs_gb=0.0, rs_layers=rs_n,
                   headroom_gb=0.0,
                   reason="free-unknown: замер отсутствует, слоёв на карту "
                          "не просим", conflicts=conflicts)
        return out

    free = float(free_gb)
    usable = free - reserve_gb if reserve_mode == "fixed" else free
    per_layer = (model_gb / layers_total) if model_gb > 0 else 0.0

    if explicit_layers is not None:
        el = int(explicit_layers)
        el = -1 if el < 0 else min(el, layers_total)
        kv_sel, known = kv_for_ctx(shape, layers_eff, ctx)
        full = el == -1
        if full:
            need = model_gb + kv_sel + rs_sel + overhead + margin + pending
            if usable < need - 1e-9:
                conflicts.append(
                    f"ручное «всё на карту» не влезает: нужно "
                    f"{need:.2f} ГиБ, доступно {usable:.2f} ГиБ — движок "
                    f"выльется в общую память")
        gpu_bytes = model_gb if full else max(0, el) * per_layer
        out.update(layers=el, full_gpu=full, ctx_selected=ctx,
                   slot_ctx=ctx // max(1, slots), kv_gb=round(kv_sel, 4),
                   kv_known=known,
                   kv_basis="gguf" if known else "unknown-bound",
                   rs_gb=round(rs_sel, 4), rs_layers=rs_n,
                   headroom_gb=round(usable - gpu_bytes - kv_sel - rs_sel
                                     - overhead - margin - pending, 4),
                   reason="explicit-layers", conflicts=conflicts)
        return out

    if explicit_ctx:
        ctxs = [ctx]
    else:
        ctxs = sorted({ctx, *(int(c) for c in ctx_ladder if int(c) <= ctx)},
                      reverse=True)
    full_ctx = None
    if backend != "cpu":
        for c in ctxs:
            v, _known = kv_for_ctx(shape, layers_eff, c)
            need = model_gb + v + rs_sel + overhead + margin + pending
            if usable >= need - 1e-9:
                full_ctx = c
                break

    if full_ctx is not None:
        kv_sel, known = kv_for_ctx(shape, layers_eff, full_ctx)
        ctx_selected = full_ctx
        layers, full_gpu = -1, True
        reason = f"full-gpu@{ctx_selected}"
        headroom = usable - model_gb - kv_sel - rs_sel - overhead - margin \
            - pending
    else:
        ctx_selected = ctxs[0]
        kv_sel, known = kv_for_ctx(shape, layers_eff, ctx_selected)
        layers, full_gpu = 0, False
        if backend == "cpu":
            reason = "cpu"
        elif per_layer <= 0:
            reason = "no-model-bytes"
        else:
            avail = usable - overhead - margin - pending - kv_sel - rs_sel
            n = int(avail / per_layer) if avail > 0 else 0
            n = max(0, min(layers_eff or (layers_total - 1), n))
            layers = n
            reason = f"partial@{ctx_selected}:{n}"
            if usable <= overhead + margin + pending:
                conflicts.append(
                    f"накладные не покрываются: есть {usable:.2f} ГиБ, "
                    f"нужно {overhead + margin + pending:.2f} ГиБ")
            elif explicit_ctx:
                conflicts.append(
                    f"явный контекст {ctx_selected} целиком не влезает: "
                    f"{n} из {layers_eff or '?'} слоёв")
        gpu_bytes = max(0, layers) * per_layer
        headroom = usable - gpu_bytes - kv_sel - rs_sel - overhead - margin \
            - pending

    slot_ctx = ctx_selected // max(1, slots)
    if slots > 1 and slot_ctx < MIN_SLOT_CTX:
        conflicts.append(
            f"слот {slot_ctx} < {MIN_SLOT_CTX} токенов: уменьшите число "
            f"слотов или увеличьте контекст")
    out.update(layers=layers, full_gpu=full_gpu, ctx_selected=ctx_selected,
               slot_ctx=slot_ctx, kv_gb=round(kv_sel, 4), kv_known=known,
               kv_basis="gguf" if known else "unknown-bound",
               rs_gb=round(rs_sel, 4), rs_layers=rs_n,
               headroom_gb=round(headroom, 4), reason=reason,
               conflicts=conflicts)
    return out
