"""Low-frequency, read-only VRAM monitoring for an active desktop session.

The Windows adapter counter includes other applications. Only compare shared
memory for our own processes on that adapter. Shared allocations are normal
even at idle and by themselves are not evidence of paging.
"""
from __future__ import annotations

import ctypes as ct
import os
import re
from dataclasses import dataclass

MIB = 1024 ** 2
_PID = re.compile(r"pid_(\d+)_(luid_.+)")
_MORE_DATA = 0x800007D2
_FMT_LARGE = 0x400

@dataclass(frozen=True)
class Sample:
    adapter: str
    free_mb: float
    shared_mb: float | None = None

class _Value(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]

class _Item(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("counter", _Value)]

def _sample(total_mb, pids, used, dedicated, shared):
    """Join PDH counters on the adapter ID. Never sum a second GPU's capacity."""
    app, host = {}, {}
    for rows, target in ((dedicated, app), (shared, host)):
        for name, value in rows.items():
            m = _PID.fullmatch(name)
            if m and int(m[1]) in pids and m[2] in used:
                target[m[2]] = target.get(m[2], 0) + value
    if not app:
        return None
    adapter = max(app, key=app.get)
    if app[adapter] <= 0:
        return None
    free = max(0., total_mb - used[adapter] / MIB)
    return Sample(adapter, free, host[adapter] / MIB if adapter in host else None)

class Counters:
    """One PDH query, independent of the user's Windows display language."""

    def __init__(self, *, paths=None):
        self._dll = ct.WinDLL("pdh.dll", winmode=0x800)  # System32
        self._query = ct.c_void_p()
        self._counters = []
        if self._dll.PdhOpenQueryW(None, None, ct.byref(self._query)):
            raise OSError("PDH unavailable")
        try:
            for path in paths or (r"\GPU Adapter Memory(*)\Dedicated Usage",
                                  r"\GPU Process Memory(*)\Dedicated Usage",
                                  r"\GPU Process Memory(*)\Shared Usage"):
                h = ct.c_void_p()
                if self._dll.PdhAddEnglishCounterW(self._query, path, None, ct.byref(h)):
                    if paths or len(self._counters) != 2:
                        raise OSError("Performance counters unavailable")
                    h = None  # Shared usage may be unavailable on older drivers.
                self._counters.append(h)
        except Exception:
            self.close()
            raise

    def _values(self, counter):
        read = self._dll.PdhGetFormattedCounterArrayW
        size, count = ct.c_uint32(), ct.c_uint32()
        rc = read(counter, _FMT_LARGE, ct.byref(size), ct.byref(count), None)
        if (rc & 0xffffffff) != _MORE_DATA or not 0 < size.value <= 4 * MIB:
            return {}
        # A process can start/stop between the size query and the read.
        size.value += 2048
        buf = ct.create_string_buffer(size.value)
        if read(counter, _FMT_LARGE, ct.byref(size), ct.byref(count), buf):
            return {}
        rows = ct.cast(buf, ct.POINTER(_Item))
        return {rows[i].name: rows[i].counter.value for i in range(count.value)
                if rows[i].name and rows[i].counter.status in (0, 1)}

    def read(self):
        if not self._query or self._dll.PdhCollectQueryData(self._query):
            return None
        return tuple(self._values(h) if h else {} for h in self._counters)

    def sample(self, total_mb, pids):
        rows = self.read()
        return _sample(total_mb, pids, *rows) if rows else None

    def close(self):
        if self._query:
            self._dll.PdhCloseQuery(self._query)
            self._query = None

class Pressure:
    """Two consecutive samples to warn. Three healthy samples to clear."""

    def __init__(self):
        self.adapter = None
        self.baseline = None
        self.level = ""
        self.high = self.normal = self.spikes = self.unshared = 0

    def update(self, sample, total_mb, active):
        if sample is None:
            if not active:
                self.__init__()
            self.high = self.normal = self.spikes = self.unshared = 0
            return self.level
        if sample.adapter != self.adapter or not active:
            self.__init__()
            self.adapter = sample.adapter
        if sample.shared_mb is not None:
            if self.baseline is None or sample.shared_mb < self.baseline:
                self.baseline = sample.shared_mb
        if not active:
            return ""
        # A small fixed buffer is too late for a busy 8-10 GiB adapter.
        # Require both pressure and growth for the shared-memory warning.
        limit = min(640., max(320., total_mb * .055))
        growth = (sample.shared_mb or 0.) - (self.baseline or 0.)
        shared = growth >= 192 and sample.free_mb <= min(1536., total_mb * .12)
        low = sample.free_mb <= limit or shared
        self.high = self.high + 1 if low else 0
        self.spikes = self.spikes + 1 if shared else 0
        self.unshared = 0 if shared else self.unshared + 1
        self.normal = self.normal + 1 if not shared and sample.free_mb > limit + 192 else 0
        if self.spikes >= 2:
            self.level = "shared"
        elif self.high >= 2 and not self.level:
            self.level = "low"
        elif self.normal >= 3:
            self.level = ""
        elif self.level == "shared" and self.unshared >= 3:
            self.level = "low"
        return self.level

class Watch:
    """Owned by the existing load watcher. No work inside capture or inference."""

    def __init__(self):
        self.key = self.session = self.query = None
        self.pressure = Pressure()
        self.baselined = False
        self.failed = False

    def close(self):
        if self.query is not None:
            self.query.close()
        self.__init__()

    def tick(self, key, session, total_gb, pids, fallback=None):
        if key != self.key:
            self.close()
            self.key = key
        if key is None:
            return ""
        if self.session != session:
            if self.session is not None:
                self.pressure = Pressure()
                self.baselined = False
            self.session = session
        if session is None and self.baselined:
            return ""  # One idle baseline only, including after Stop.
        sample = None
        if not self.failed and os.name == "nt":
            try:
                if self.query is None:
                    self.query = Counters()
                sample = self.query.sample(total_gb * 1024, pids)
            except (AttributeError, OSError, ValueError):
                self.failed = True
        if sample is None and fallback and session is not None:
            free = fallback()
            if free is not None and 0 <= free <= total_gb:
                sample = Sample(self.pressure.adapter or "adapter", free * 1024)
        self.baselined = True
        return self.pressure.update(sample, total_gb * 1024, session is not None)
