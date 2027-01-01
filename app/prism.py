"""Optional Prism transport. The installer owns policy, verification and publication."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

HELPER = Path(__file__).resolve().parent / "native/staff-download.exe"
# The request setup cost outweighed segmentation on small models on the test PC.
MIN_SIZE = 96 << 20
# The native engine also has a timeout. Cover hangs, including a live stdout pipe.
STALL_SECONDS = 20.0

def enabled():
    return os.name == "nt" and os.environ.get("LOCALSTAFF_PRISM", "1") != "0" and HELPER.is_file()

def _checkpoint(dest, urls):
    meta = dest.with_name(dest.name + ".prism.json")
    part = dest.with_name(dest.name + ".prism.prismpart")
    try:
        if (meta.is_file() and not meta.is_symlink() and meta.stat().st_size < 1 << 20
                and part.is_file() and not part.is_symlink()):
            state = json.loads(meta.read_text("utf8"))
            if state["url"] in urls:
                return state
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}

def resume_first(dest, urls):
    """Prioritize a previously reached mirror only if it is still listed."""
    url = _checkpoint(dest, urls).get("url")
    return [url, *(u for u in urls if u != url)] if url else urls

def saved_bytes(dest, urls, size):
    """A sparse partial can look full. Only count bytes recorded by the engine."""
    stage = dest.with_name(dest.name + ".prism")
    if stage.is_file() and not stage.is_symlink() and stage.stat().st_size == size:
        return size
    state = _checkpoint(dest, urls)
    if state.get("total_size") != size:
        return 0
    try:
        saved = sum(s["pos"] - s["start"] for s in state["segments"]
                    if 0 <= s["start"] <= s["pos"] <= size)
        return saved if isinstance(saved, int) and saved <= size else 0
    except (ValueError, KeyError, TypeError):
        return 0

def cleanup(dest):
    for suffix in (".prism", ".prism.prismpart", ".prism.json", ".prism.json.new"):
        try:
            dest.with_name(dest.name + suffix).unlink(missing_ok=True)
        except OSError:
            pass

def transfer(url, dest, size, progress, base, *, connections=8):
    """Return True only for a complete staging file. Never mix sparse and linear parts."""
    stage = dest.with_name(dest.name + ".prism").absolute()
    q = queue.SimpleQueue()
    with subprocess.Popen(
        [str(HELPER), url, str(stage), str(size), str(connections)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as proc:
        def reader():
            try:
                for line in proc.stdout:
                    q.put(line)
            finally:
                q.put(None)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        high_water = 0
        deadline = time.monotonic() + STALL_SECONDS
        pausing = False
        try:
            while time.monotonic() < deadline:
                if progress.stopped() and not pausing:
                    pausing = True
                    proc.stdin.close()  # asks the helper for a durable checkpoint
                    deadline = time.monotonic() + 8
                try:
                    line = q.get(timeout=0.25)
                except queue.Empty:
                    continue
                if line is None:
                    return proc.wait(timeout=5) == 0 and stage.is_file()
                done, active = map(int, line.split())
                if not (0 <= done <= size and 0 <= active <= 64):
                    return False
                if not pausing:
                    if done > high_water:
                        high_water = done
                        deadline = time.monotonic() + STALL_SECONDS
                    progress.update(base + min(done, size), size,
                                    f"Prism · {url.split('/')[2]} · ×{active}" if active else "Prism", url)
            return False
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            thread.join(timeout=1)

def accelerate(url, dest, size, digest, head, tail, progress, base, verify, connections=8):
    if not (enabled() and size and size >= MIN_SIZE and digest
            and url.startswith(("https://", "http://127.0.0.1:"))):
        return False
    stage = dest.with_name(dest.name + ".prism")
    try:
        if progress.stopped() or stage.is_symlink():
            return False
        progress.update(None, size, "Prism", url)
        if not stage.is_file() and not transfer(url, dest, size, progress, base, connections=connections):
            return False
        if progress.stopped():
            return False
        valid = verify(stage, size, digest, head, tail)[0]
        if progress.stopped():
            return False  # keep the staging file for a fresh checksum on resume
        if not valid:
            cleanup(dest)
            return False
        os.replace(stage, dest)
        cleanup(dest)
        progress.update(base + size, size, "Prism · ✓", url)
        return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
