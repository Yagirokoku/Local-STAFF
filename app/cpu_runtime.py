"""Small, load-time CPU planner for the two local, CPU-only inference pools."""
from __future__ import annotations

import ctypes as c
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

@dataclass(frozen=True)
class Topology:
    # Physical core counts per Windows efficiency class, fastest class first.
    classes: tuple[int, ...]
    logical: int
    # Candidate CPU Set IDs on the second tier, never a mask of logical indices.
    efficient_ids: tuple[int, ...] = ()
    # Only for a restricted mask in processor group zero. PDH indexes
    # logical processors, independent of CPU Set IDs and SMT siblings.
    indices: tuple[int, ...] = field(default=(), compare=False, repr=False)

    @property
    def physical(self):
        return sum(self.classes)

# SYSTEM_CPU_SET_INFORMATION has variable-size entries. Only the stable prefix
# through AllFlags is needed. Id, CoreIndex and LogicalProcessorIndex differ.
_CPU = struct.Struct("<IIIH6B")

def _layout(raw, groups, mask, selected=()) -> Topology | None:
    pos = 0
    cores, siblings, seen = {}, {}, set()
    while pos < len(raw):
        if len(raw) - pos < 8:
            return None
        size, kind = struct.unpack_from("<II", raw, pos)
        if size < 8 or pos + size > len(raw):
            return None
        offset, pos = pos, pos + size
        if kind != 0:
            continue
        if size < _CPU.size:
            return None
        _, _, uid, group, index, core, _, _, rank, flags = _CPU.unpack_from(raw, offset)
        if group not in groups or (mask is not None and not mask & (1 << index)):
            continue
        if (selected and uid not in selected) or (flags & 2 and not flags & 4):
            continue  # Reserved to another process. Parking alone is temporary.
        key = group, core
        if (group, index) in seen or cores.setdefault(key, rank) != rank:
            return None
        seen.add((group, index))
        siblings.setdefault(key, []).append(uid)
    if not cores:
        return None
    ranks = sorted(set(cores.values()), reverse=True)
    classes = tuple(sum(v == rank for v in cores.values()) for rank in ranks)
    efficient = ()
    if len(ranks) > 1 and len(groups) == 1 and not selected:
        efficient = tuple(uid for key, ids in siblings.items()
                          if cores[key] == ranks[1] for uid in ids)
    indices = tuple(sorted(i for g, i in seen)) if groups == {0} else ()
    return Topology(classes, len(seen), efficient, indices)

_U = c.c_uint32
_MAX_IDS = 65536

def _defaults(kernel, handle):
    count = _U()
    read = kernel.GetProcessDefaultCpuSets
    if read(handle, None, 0, c.byref(count)) and not count.value:
        return ()
    if not 0 < count.value <= _MAX_IDS:
        raise OSError("CPU set query failed")
    ids = (_U * count.value)()
    if not read(handle, ids, len(ids), c.byref(count)):
        raise OSError("CPU set query failed")
    return tuple(ids[:count.value])

def detect() -> Topology | None:
    """Read the current process restrictions afresh on every CPU model load."""
    if os.name != "nt":
        return None
    try:
        k = c.WinDLL("kernel32", use_last_error=True)
        process, n = c.c_void_p(-1), _U()
        k.GetSystemCpuSetInformation(None, 0, c.byref(n), process, 0)
        if not _CPU.size <= n.value <= 4 * 1024 * 1024:
            return None
        raw = c.create_string_buffer(n.value)
        if not k.GetSystemCpuSetInformation(raw, len(raw), c.byref(n), process, 0):
            return None
        count = c.c_ushort(k.GetActiveProcessorGroupCount())
        groups = (c.c_ushort * count.value)()
        if not k.GetProcessGroupAffinity(process, c.byref(count), groups):
            return None
        groups = set(groups[:count.value])
        proc, system = c.c_size_t(), c.c_size_t()
        if not k.GetProcessAffinityMask(process, c.byref(proc), c.byref(system)):
            return None
        # Never repeat a single group's affinity bits across other groups.
        if len(groups) > 1 and proc.value not in (0, system.value):
            return None
        mask = proc.value if len(groups) == 1 else None
        return _layout(raw.raw[:n.value], groups, mask, set(_defaults(k, process)))
    except (AttributeError, OSError, ValueError, OverflowError, c.ArgumentError):
        return None  # old Windows, unavailable API or concurrent topology change

def tune(topology: Topology, base: dict) -> dict:
    """ASR scales with workers. Small, memory-bound MT saturates much sooner."""
    fast, *other = topology.classes
    # Leave a third, very low power tier for capture, display and the OS.
    efficient = other[0] if other else 0
    cores = fast + efficient
    smt = min(cores, topology.logical - topology.physical)
    # Thresholds in *physical* cores to give MT its next worker. On 8C/8T
    # the 6+2 split beats 5+3 on all three turns in the two-input replay.
    # SMT can absorb more MT work, but not another full pair of pools.
    if efficient:
        thresholds = (1, 4, 8, 11, 16)
    elif smt >= max(2, cores // 2):
        thresholds = (1, 4, 6, 8, 12, 16)
    else:
        thresholds = (1, 5, 9, 12, 16, 24)
    mt = sum(cores >= n for n in thresholds)
    if efficient:
        if 2 <= efficient < mt:
            mt = efficient
        # Don't count an E or an SMT sibling as another fast core. Use some E
        # capacity on thin 2P/4P machines rather than starving the decoder.
        asr = min(cores - mt, fast + (max(0, efficient - mt) + 1) // 2)
    else:
        # On 4C/8T, limiting the decoder to 4 instead of 6 made the first
        # translation over a second later. Larger SMT pools have diminishing
        # returns, so don't occupy every hardware thread on big CPUs.
        asr = min(cores + smt - mt, cores + min(2, cores // 2))
    # Both engines need at least one worker even on a single logical CPU.
    asr = max(1, min(18, asr))
    result = dict(base, asr_threads=asr, mt_threads=mt,
                  rule="cpu-sets " + "+".join(map(str, topology.classes))
                       + f"/{topology.logical} ({base['rule']})")
    if topology.indices and topology.logical < (os.cpu_count() or 0) <= 64:
        result["cpu_subset"] = topology.indices
    if efficient >= max(3, mt) and topology.efficient_ids:
        result["mt_overlap_sets"] = topology.efficient_ids
    elif not efficient and asr < min(cores, 18):
        # A single non-SMT workload can use cores reserved for translation.
        # Never grow into unused SMT siblings or across heterogeneous tiers.
        result["asr_idle_threads"] = min(cores, 18)
    return result

def configure_pools(plan, recognizer, translator, busy, queue):
    """Link only the local CPU engines from this load, never the audio loop."""
    if getattr(translator, "external_url", None):
        return
    ids = plan.get("mt_overlap_sets")
    if ids:
        recognizer._cpu_overlap = partial(during_decode, translator, ids)
    if plan.get("cpu_subset") and getattr(recognizer, "_cpu_counter", None) is None:
        # Only masked processes need per-CPU counters. Open once at model
        # load, never from an audio callback or at each conversation.
        from .vram_watch import Counters
        try:
            recognizer._cpu_counter = Counters(paths=(r"\Processor(*)\% Processor Time",))
        except (OSError, AttributeError, ValueError, c.ArgumentError):
            pass
    idle = plan.get("asr_idle_threads", 0)
    if plan.get("asr_threads"):
        # All live requests count, including reverse translation and retries.
        pending = translator._cpu_requests = set()
        base = plan["asr_threads"]

        def threads():
            return base if (not idle or pending or busy.is_set() or not queue.empty()) else idle

        recognizer._cpu_threads = threads

def _select(kernel, handle, ids):
    # SetProcessDefaultCpuSets takes a *count* of IDs, not a buffer length.
    buf = (_U * len(ids))(*ids) if ids else None
    return bool(kernel.SetProcessDefaultCpuSets(handle, buf, len(ids)))

@contextmanager
def during_decode(translator, ids):
    """Temporary, soft placement on our own llama child. Called under ASR lock.

    Outside the overlap the translator can use the fast cores as well. Do
    not change the Python process, browser, system power plan or any user
    CPU set selection. Hold the Popen object through restore, never open a PID.
    """
    changed = False
    try:
        proc = getattr(translator, "proc", None)
        if ids and proc is not None and proc.poll() is None:
            handle = c.c_void_p(int(proc._handle))
            kernel = c.WinDLL("kernel32", use_last_error=True)
            if not _defaults(kernel, handle):
                changed = _select(kernel, handle, ids)
    except (AttributeError, OSError, ValueError, OverflowError, c.ArgumentError):
        pass  # optional scheduler API, including a racing llama restart
    try:
        yield
    finally:
        if changed:
            try:
                if proc.poll() is None and set(_defaults(kernel, handle)) == set(ids):
                    _select(kernel, handle, ())
            except (OSError, ValueError, OverflowError, c.ArgumentError):
                pass
