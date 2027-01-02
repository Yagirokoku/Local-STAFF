# -*- coding: utf-8 -*-
""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import dl, model_trust

from .bootmsg import m, plain
from . import integrity as ic
from .downloader import host_of
from .local_ui import local_request, RESPONSE_HEADERS

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "app" / "web"
APP_PORT_DEFAULT = 8756

LAUNCH_WAIT_S = 120.0

def load_manifest() -> dict:
    p = ROOT / "manifest.json"
    if not p.is_file():
        raise SystemExit(plain(m("no_manifest")))
    return model_trust.manifest(ROOT)

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def row_hosts(row: dict) -> list[str]:
    ""
    urls = list(row.get("mirrors") or []) + list(row.get("indexes") or [])
    for f in row.get("files") or []:
        urls += list(f.get("mirrors") or []) + list(f.get("url") or [])
    out: list[str] = []
    for u in urls:
        h = host_of(u)
        if h and h not in out:
            out.append(h)
    return out[:5]

def detect_install_profile(probe=None) -> str:
    ""
    try:
        from . import hw as hwmod
        h = (probe or hwmod.probe)()
    except Exception:
        return "standard"
    if isinstance(h, dict) and "gpu" in h and not str(h.get("gpu") or "").strip():
        return "cpu"
    return "standard"

def _mt_defaults(rows: list[dict], hardware: dict, profile: str) -> None:
    """Change only the per-run checkboxes, leaving the manifest intact."""
    from . import hw
    mts = [r for r in rows if r.get("group") == "mt" and r["id"] in hw.MT_BY_SIZE]
    if not mts or not hardware or "gpu_kind" not in hardware:
        return
    available = {r["id"]: r["status"] == "ok" for r in mts}
    budget = hardware.get("free_vram_gb")
    target = hw.startup_plan(hardware, dict.fromkeys(available, True),
                             free_gb=budget, cpu_mode=profile == "cpu")["mt_model"]
    if profile != "cpu" and any(available.values()):
        chosen = hw.startup_plan(hardware, available, free_gb=budget)
        if target != hw.MT_LITE and chosen["mt_dev"] == "gpu":
            target = chosen["mt_model"]
    if target in available:
        for r in mts:
            r["default"] = r["id"] == target

def default_pick(rows: list[dict], profile: str = "standard") -> list[dict]:
    """Required files and one hardware-selected translator by default.
    Without a hardware probe, keep the manifest default. CPU uses Index 2B.
    """
    rows = [r for r in rows if not r.get("settings_only")]
    if profile == "cpu":

        return [r for r in rows
                if r["status"] not in ("ok", "skip")
                and "cpu" in (r.get("profiles") or ["standard"])]
    out = []
    for r in rows:
        if r["status"] in ("ok", "skip"):
            continue
        if r.get("tier") in ("required", "conditional", "nvidia") or r.get("default"):
            out.append(r)
    return out

def _ram_gb() -> float:
    ""
    try:
        import ctypes

        class _MSX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = _MSX()
        m.dwLength = ctypes.sizeof(_MSX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return round(m.ullTotalPhys / 2 ** 30, 1)
    except Exception:                       # noqa: BLE001
        pass
    return 0.0

class State:
    def __init__(self, manifest: dict):
        self.manifest = manifest
        self.rows: list[dict] = []
        self.install_hw: dict = {}
        self.rep = dl.Report()
        self.phase = "ask"           # ask | running | ready | error
        self.results: dict[str, dict] = {}
        self.nvidia = False
        self.vc_needed = False
        self.profile = "standard"      # «cpu» | «standard» (§1)
        self.profile_src = "auto"     # auto | manual
        self.free = 0.0
        self.lock = threading.Lock()
        self.worker: threading.Thread | None = None
        self.stop = {"stop": False}

        self.gen = 0

    def refresh(self) -> None:
        self.rows = ic.plan(self.manifest, ROOT, ic.load_receipt(ROOT),
                            self.nvidia, self.vc_needed)
        _mt_defaults(self.rows, self.install_hw, self.profile)

    def _required_ids(self, profile: str | None = None) -> set:
        ""
        profile = profile or self.profile
        out = set()
        for r in self.rows:
            if r.get("settings_only"):
                continue
            if profile != "cpu":
                if r.get("tier") == "required":
                    out.add(r["id"])
            elif ("cpu" in (r.get("profiles") or [])
                  and r.get("tier") in ("required", "conditional", "optional",
                                        "recommended")):
                out.add(r["id"])
        return out

    def missing_for_launch(self) -> list[str]:
        """Required components plus one usable translator for this profile."""
        req = self._required_ids()
        missing = sorted(r["id"] for r in self.rows
                         if r["id"] in req and r.get("status") != "ok")
        # Standard accepts any installed translator. CPU already requires
        # its own small model even if a larger GPU model is present.
        if self.profile != "cpu":
            mts = [r for r in self.rows if r.get("group") == "mt"
                   and r.get("status") != "skip"]
            if mts and not any(r.get("status") == "ok" for r in mts):
                pick = next((r for r in mts if r.get("default")), mts[0])
                if pick["id"] not in missing:
                    missing.append(pick["id"])
        return missing

    def cpu_fallback(self) -> dict | None:
        """Offer a usable CPU install, never bypass the shared prerequisites."""
        if self.profile != "standard" or self.phase not in ("ask", "error"):
            return None
        required = self._required_ids("cpu")
        if "mt_idx2b" not in required:
            return None
        missing = {r["id"] for r in self.rows if r["status"] not in ("ok", "skip")}
        if not missing.intersection({"langid", "titanet", "titanet_notice", "diar"}):
            return None
        pending = [r for r in self.rows if r["id"] in required and r["status"] != "ok"]
        # A fresh machine, a broken Python or a missing ASR still need the installer.
        if any(r["id"] != "mt_idx2b" or r["status"] == "skip" for r in pending):
            return None
        return {"ids": [r["id"] for r in pending],
                "size_mb": round(sum(r["size"] for r in pending) / 2**20, 1)}

    def need_rows(self) -> list[dict]:
        ""
        return default_pick(self.rows, self.profile)

    def snapshot(self) -> dict:
        with self.lock:
            items = []
            for r in self.rows:
                items.append({
                    "id": r["id"], "group": r.get("group"), "tier": r.get("tier"),
                    "kind": r.get("kind"), "name": r.get("name"), "desc": r.get("desc"),
                    "license": r.get("license"), "size_mb": round((r.get("size") or 0) / 2 ** 20, 1),
                    "status": r["status"], "detail": r.get("detail") or "",

                    "err": (self.results.get(r["id"]) or {}).get("why") or "",
                    "hosts": row_hosts(r), "source": model_trust.provider(r),
                    "files": len(r.get("files") or []) or len(r.get("expect") or []),

                    "required": r.get("tier") == "required"
                                if self.profile != "cpu" else (
                                "cpu" in (r.get("profiles") or [])
                                and r.get("tier") in ("required", "conditional",
                                                      "optional", "recommended")),
                    "cpu_note": (self.profile == "cpu" and
                                 (r.get("profiles") or ["standard"]) == ["standard"]),
                    "default": bool(r.get("default")),
                })
            need = self.need_rows()
            need_bytes = sum(int(r.get("size") or 0) for r in need)
            return {
                "phase": self.phase,
                "items": items,
                "need_ids": [r["id"] for r in need],
                "need_mb": round(need_bytes / 2 ** 20, 1),
                "total_mb": round(sum(int(r.get("size") or 0) for r in self.rows) / 2 ** 20, 1),
                "free_gb": round(self.free, 1),

                "ram_gb": round(getattr(self, "ram", 0.0), 1),
                "nvidia": self.nvidia,
                "vc_needed": self.vc_needed,
                "profile": self.profile,
                "profile_src": self.profile_src,
                "cpu_fallback": self.cpu_fallback(),
                "license_note": self.manifest.get("license_note"),
                "app_port": int(os.environ.get("LOCALSTAFF_APP_PORT", APP_PORT_DEFAULT)),
                "boot_port": int(self.manifest.get("boot_port", 8755)),
                "progress": self.rep.snapshot(),
                "results": self.results,
                "python": self.manifest.get("python"),
            }

    def start_download(self, ids: list[str]) -> bool:
        with self.lock:
            if self.worker and self.worker.is_alive():
                return False
            # No implicit defaults. Only the identifiers shown and accepted by the caller.
            if (not isinstance(ids, list) or not ids or len(ids) > len(self.rows)
                    or not all(isinstance(key, str) for key in ids)
                    or len(set(ids)) != len(ids) or not set(ids) <= {r["id"] for r in self.rows}):
                raise ValueError("Explicit component selection required")
            pick = ids.copy()

            todo = [r for r in self.rows if r["id"] in pick]
            self.rep.total_bytes = sum(int(r.get("size") or 0) for r in todo)
            self.rep.base = 0
            self.rep.done_bytes = 0
            self.rep.cur = ""
            self.rep.cur_msg = ""
            self.rep.cur_host = ""
            self.rep.steps = len(todo)
            self.rep.step = 0
            self.gen += 1
            gen = self.gen
            self.phase = "running"
            self.results = {}
            self.stop["stop"] = False
            self.worker = threading.Thread(target=self._work,
                                           args=(pick, gen), daemon=True)
            self.worker.start()
            return True

    def _work(self, ids: list[str], gen: int | None = None) -> None:
        try:
            self.results = dl.run_installs(self.rows, ids, ROOT, self.rep, self.stop)
            bad = [k for k, v in self.results.items() if not v.get("ok")]
            self.refresh()

            missing = self.missing_for_launch()
            with self.lock:

                if gen is not None and gen != self.gen:
                    self.phase = "ask"
                    self.rep.say(m("stale_worker"))
                    return
                if self.stop.get("stop"):
                    self.phase = "ask"
                    return
                self.phase = "error" if (bad or missing) else "ready"
                if bad:
                    self.rep.say(m("not_downloaded", ids=", ".join(sorted(bad))))
                if missing:
                    self.rep.say(m("not_downloaded", ids=", ".join(missing)))
        except Exception as e:
            self.rep.say(m("crash", type=type(e).__name__, msg=e))
            with self.lock:
                self.phase = "error"

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def _launcher_window():
    if sys.platform != "win32" or "--launcher" not in sys.argv:
        return None
    import ctypes
    user = ctypes.WinDLL("user32")
    user.FindWindowW.restype = ctypes.c_void_p
    hwnd = ctypes.c_void_p(user.FindWindowW("StaffTranslatorSplash", None))
    owner = ctypes.c_ulong()
    if hwnd and user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner)) and owner.value == os.getppid():
        return user, hwnd
    return None

def native_window(url: str) -> bool:
    """Offer only a loopback port to the parent. Old launchers use Edge."""
    parent = _launcher_window()
    if not parent:
        return False
    import ctypes
    from urllib.parse import urlsplit
    loc = urlsplit(url)
    if loc.scheme != "http" or loc.hostname != "127.0.0.1" or not loc.port:
        return False
    user, hwnd = parent
    result = ctypes.c_size_t()
    return bool(user.SendMessageTimeoutW(hwnd, 0x8000 + 22, loc.port, 0,
                                         0x0002, 2500, ctypes.byref(result)) and result.value)

def notify_window(pid: int = 0) -> None:
    """Tell the EXE which Edge process to watch when WebView2 is unavailable."""
    parent = _launcher_window()
    if parent:
        user, hwnd = parent
        user.PostMessageW(hwnd, 0x8000 + 20, pid, 0)

def edge_app(url: str, profile: Path) -> bool:
    ""
    exe = None
    for cand in ("msedge", "edge"):
        p = shutil_which(cand)
        if p:
            exe = p
            break
    if not exe:
        for cand in (os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                     os.environ.get("PROGRAMFILES", r"C:\Program Files")):
            p = Path(cand) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.is_file():
                exe = str(p)
                break
    if not exe:
        return False
    profile.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.Popen([exe, "--app=" + url, f"--user-data-dir={profile}",
                          "--no-first-run", "--no-default-browser-check",

                          "--disable-extensions",
                          "--disable-component-extensions-with-background-pages"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        notify_window(proc.pid)
        return True
    except OSError:
        return False

def shutil_which(name: str) -> str | None:
    import shutil
    return shutil.which(name)

def open_page(url: str) -> None:
    if os.environ.get("LOCALSTAFF_NO_BROWSER"):
        return
    prof = ROOT / "runtime" / ".boot-profile"
    if not native_window(url) and not edge_app(url, prof):
        notify_window()
        try:
            webbrowser.open(url)
        except Exception:
            print(plain(m("l_console", url=url)))

# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

LAUNCH: dict = {"phase": "idle", "port": APP_PORT_DEFAULT, "err": None,
                "started_at": 0.0}

def make_handler(state: State, continue_event: threading.Event):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def parse_request(self):
            if not super().parse_request():
                return False
            navigation = self.command == "GET" and self.path.split("?")[0] in ("/", "/index.html", "/boot.html")
            if (self.client_address[0] != "127.0.0.1" or
                    not local_request(self.headers.items(), self.server.server_port, navigation=navigation)):
                self.send_error(403)
                return False
            lengths = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or len(lengths) > 1
                    or lengths and (len(lengths[0]) > 6 or not lengths[0].isascii()
                                    or not lengths[0].isdigit() or int(lengths[0]) > 65536)):
                self.send_error(400)
                return False
            return True

        def end_headers(self):
            for key, value in RESPONSE_HEADERS:
                self.send_header(key, value)
            super().end_headers()

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _html(self, text: str):
            body = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _img(self, name: str, ctype: str):
            ""
            p = WEB / "img" / "logos" / name
            if not p.is_file():
                self._json({"error": plain(m("no_icon"))}, 404)
                return
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}
            return data if isinstance(data, dict) else {}

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html", "/boot.html"):
                p = WEB / "boot.html"
                if p.is_file():
                    self._html(p.read_text(encoding="utf-8"))
                else:
                    self._json({"error": plain(m("no_boot"))}, 500)
                return
            if path == "/logo.svg":
                self._img("logo.svg", "image/svg+xml")
                return
            if path == "/favicon.ico":
                self._img("logo.ico", "image/x-icon")
                return
            if path in ("/logo16.png", "/logo32.png"):

                self._img(path[1:], "image/png")
                return
            if path == "/api/state":
                self._json(state.snapshot())
                return
            if path == "/api/log":
                self._json({"log": state.rep.lines[-60:]})
                return
            if path == "/api/launch":

                self._json(LAUNCH)
                return
            self._json({"error": plain(m("no_route"))}, 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/api/start":
                body = self._body()
                try:
                    started = state.start_download(body.get("ids", []))
                except ValueError:
                    self._json({"started": False, "why": "invalid_selection"}, 400)
                    return
                if started:
                    self._json({"started": True})
                else:
                    self._json({"started": False, "why": m("busy")}, 409)
                return
            if path == "/api/profile":

                body = self._body()
                p = str(body.get("profile") or "auto")
                if p not in ("auto", "cpu", "standard"):
                    self._json({"error": plain(m("no_route"))}, 400)
                    return
                target = detect_install_profile() if p == "auto" else p

                with state.lock:
                    if state.phase == "running" or continue_event.is_set():
                        self._json({"started": False, "why": m("busy")}, 409)
                        return
                    state.profile = target
                    state.profile_src = "auto" if p == "auto" else "manual"
                    os.environ["LOCALSTAFF_EXEC_MODE"] = p
                    state.gen += 1
                    state.phase = "ask"
                    state.refresh()
                self._json(state.snapshot())
                return
            if path == "/api/stop":
                state.stop["stop"] = True
                self._json({"stopping": True})
                return
            if path == "/api/quit":
                self._json({"bye": True})
                threading.Timer(1.2, lambda: os._exit(0)).start()
                return
            if path == "/api/continue":

                # Explicitly skipping optional downloads can leave the
                # chooser open. Never start a worker just to download zero
                # files. Recheck the actual files for either route.
                existing = self._body().get("existing") is True
                with state.lock:
                    if state.phase != "ready" and not (existing and state.phase in ("ask", "error")):
                        self._json({"go": False, "phase": state.phase})
                        return
                    state.refresh()
                    missing = state.missing_for_launch()
                    if missing:

                        state.phase = "ask"
                        self._json({"go": False, "phase": "ask",
                                    "missing": missing})
                        return
                    # The server imports its mode once, before probing for a GPU.
                    # Freeze the exact profile whose requirements were just checked.
                    os.environ["LOCALSTAFF_EXEC_MODE"] = state.profile
                    LAUNCH["phase"] = "booting"
                    continue_event.set()
                self._json({"go": True})
                return
            self._json({"error": plain(m("no_route"))}, 404)

    return H

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
def app_port() -> int:
    try:
        cfg = (ROOT / "app" / "config.yaml").read_text(encoding="utf-8")
    except OSError:
        return APP_PORT_DEFAULT
    import re
    m = re.search(r'^\s*port:\s*(\d+)', cfg, re.M)
    if m:
        return int(m.group(1))
    return APP_PORT_DEFAULT

def port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False

_app_thread: threading.Thread | None = None
state_server: ThreadingHTTPServer | None = None

def _startup_failure(exc: BaseException) -> None:
    # Keep this JSON-safe. The boot UI runs without a console on normal EXE starts.
    import traceback
    frames = traceback.extract_tb(exc.__traceback__)
    where = ""
    if frames:
        last = frames[-1]
        where = f" ({Path(last.filename).name}:{last.lineno})"
    reason = str(exc).strip()[:900] + where
    err = m("l_crash", type=type(exc).__name__, msg=reason)
    LAUNCH.update(err=err, phase="failed")
    if sys.stderr:
        traceback.print_exception(exc)

def launch_app() -> bool:
    ""
    global _app_thread
    if _app_thread and _app_thread.is_alive():
        return True
    sys.path.insert(0, str(ROOT))

    try:
        from .gpu import ort_gpu_setup
        ort_gpu_setup()
    except Exception:
        pass
    try:
        # pip and Prism installed modules after this process started.
        import importlib
        importlib.invalidate_caches()
        from app.server import main as server_main
    except Exception as e:
        _startup_failure(e)
        return False
    def run_server():
        try:
            server_main()
        except BaseException as exc:
            _startup_failure(exc)

    _app_thread = threading.Thread(target=run_server, daemon=True)
    _app_thread.start()
    return True

def _launcher_controls(boot_port: int) -> None:
    """Windows tray events. Closing the launcher also stops its local server."""
    import _winapi as win
    no_browser = bool(os.environ.get("LOCALSTAFF_NO_BROWSER"))
    parent = win.OpenProcess(win.SYNCHRONIZE, False, os.getppid())
    quit_event, show_event = [
        win.OpenEventW(win.SYNCHRONIZE, False, fr"Local\StaffTranslator.{name}.8755")
        for name in ("Quit", "Open")
    ]

    def watch():
        while True:
            event = win.WaitForMultipleObjects([parent, quit_event, show_event], False)
            if event != win.WAIT_OBJECT_0 + 2:

                os._exit(0)
            if no_browser:
                continue
            # Reopening the UI must not run the startup cleanup of older Edge profiles.
            try:
                if _app_thread and _app_thread.is_alive() and LAUNCH["phase"] != "failed":
                    server = sys.modules["app.server"]
                    url = f"http://127.0.0.1:{app_port()}/?v={server.APP_VER}"
                    profile = Path(server._app_profile_dir())
                elif state_server:
                    url = f"http://127.0.0.1:{boot_port}/"
                    profile = ROOT / "runtime" / ".boot-profile"
                else:
                    continue
                if not native_window(url) and not edge_app(url, profile):
                    notify_window()
                    webbrowser.open(url)
            except OSError as exc:
                notify_window()
                print(f"Could not reopen interface: {exc}")

    threading.Thread(target=watch, name="launcher-controls", daemon=True).start()

def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    force = "--force" in argv
    check_only = "--check" in argv
    manifest = load_manifest()
    if "--launcher" in argv and sys.platform == "win32":
        _launcher_controls(int(manifest.get("boot_port", 8755)))

    st = State(manifest)
    try:
        from . import hw
        st.install_hw = dict(hw.probe())
        # Free memory is volatile. Never store it in the hardware cache.
        if st.install_hw.get("gpu_kind") == "nvidia":
            index = st.install_hw.get("gpu_pin")
            cards = [c for c in hw.gpu_list() if index is None or c[0] == index]
            if cards:
                card = max(cards, key=lambda c: (c[2], c[3]))
                st.install_hw["free_vram_gb"] = card[2]
                if len(cards) > 1:
                    st.install_hw["vram_gb"] = card[3]
    except Exception:
        st.install_hw = {}
    st.profile = detect_install_profile(lambda: st.install_hw)
    st.profile_src = "auto"
    st.nvidia = dl.have_nvidia()
    st.vc_needed = dl.vc_redist_needed()
    st.free = dl.free_gb(ROOT)
    st.ram = _ram_gb()
    st.refresh()

    need = st.need_rows()
    # An upgrade must not force a working offline installation back into
    # setup just for a different optional MT. --force still offers it.
    if (st.profile == "standard" and need and
            all(r.get("group") == "mt" and r.get("tier") == "recommended" for r in need) and
            any(r.get("group") == "mt" and r["status"] == "ok" for r in st.rows)):
        need = []
    if not need and not force:
        print("everything is downloaded and intact — starting the app")
        if check_only:
            return 0
        if launch_app() and _app_thread:
            while _app_thread.is_alive():
                time.sleep(1.0)
        failed = LAUNCH["phase"] == "failed"
        if failed and "--launcher" in argv and sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, plain(LAUNCH["err"]), "Local STAFF", 0x10)
        return int(failed)
    if check_only:
        for r in need:
            print(f"  need: {r['id']:14s} {(r.get('size') or 0) / 2 ** 20:8.1f} MB  {r['detail']}")
        print(f"total: {sum(int(r.get('size') or 0) for r in need) / 2 ** 30:.2f} GB")
        return 1 if need else 0

    port = int(manifest.get("boot_port", 8755))
    url = f"http://127.0.0.1:{port}/"
    continue_event = threading.Event()
    handler = make_handler(st, continue_event)
    global state_server
    try:
        state_server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as e:
        print(f"boot window could not bind port {port}: {e}")
        return 1
    threading.Thread(target=state_server.serve_forever, daemon=True).start()
    print(f"boot window: {url} ({len(need)} items to download)")
    open_page(url)

    while not continue_event.wait(0.5):
        pass
    print("downloaded — starting the main app")
    os.environ["LOCALSTAFF_NO_BROWSER"] = "1"
    LAUNCH["port"] = app_port()
    LAUNCH["phase"] = "booting"
    LAUNCH["started_at"] = time.time()
    launch_app()  # failures already include the original import exception

    deadline = time.time() + LAUNCH_WAIT_S
    while LAUNCH["phase"] == "booting" and time.time() < deadline:
        if _app_thread and not _app_thread.is_alive():
            LAUNCH["phase"] = "failed"
            LAUNCH["err"] = LAUNCH["err"] or m("l_fail2")
            break
        if port_open(LAUNCH["port"]):
            LAUNCH["phase"] = "ready"
            break
        time.sleep(0.35)
    if LAUNCH["phase"] == "ready":
        time.sleep(2.0)
    else:

        fail_deadline = time.time() + 300
        while time.time() < fail_deadline:
            time.sleep(1.0)
    try:
        state_server.shutdown()
        state_server.server_close()
    except OSError:
        pass
    if _app_thread:
        while _app_thread.is_alive():
            time.sleep(1.0)
    return 0

if __name__ == "__main__":
    sys.exit(main())
