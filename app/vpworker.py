# -*- coding: utf-8 -*-
""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import time
import threading

_HDR = struct.Struct("<I")
_CONNECT_S = 120.0
_HANDSHAKE_S = 30.0

def _send(sock, tag: bytes, data: bytes) -> None:
    sock.sendall(_HDR.pack(len(data) + 1) + tag + data)

def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("worker closed the channel")
        buf += chunk
    return bytes(buf)

def _recv_frame(sock) -> tuple[bytes, bytes]:
    n = _HDR.unpack(_recv_exact(sock, 4))[0]
    payload = _recv_exact(sock, n)
    return payload[:1], payload[1:]

# ---------------------------------------------------------------- worker side
def _worker_main(port: int, path: str, prefer_gpu: bool, frontend: str) -> int:
    ""
    import numpy as np
    from .speaker import SpeakerEngine
    eng = SpeakerEngine(path, prefer_gpu=prefer_gpu, frontend=frontend)
    sock = socket.create_connection(("127.0.0.1", port), timeout=_CONNECT_S)

    sock.settimeout(None)
    try:
        _send(sock, b"j", json.dumps({
            "device": eng.device,
            "honest": bool(getattr(eng, "honest", True)),
            "frontend": eng.frontend,

            "providers": list(getattr(eng, "providers", []) or []),
            "why": str(getattr(eng, "why", "") or "")}).encode("utf-8"))
        while True:
            try:
                tag, data = _recv_frame(sock)
            except (ConnectionError, socket.timeout, OSError):

                break
            if tag == b"q":
                break
            if tag != b"a":
                _send(sock, b"x", b"bad request")
                continue
            try:
                e = eng.embed(np.frombuffer(data, dtype=np.float32))
                _send(sock, b"e", np.ascontiguousarray(e, dtype=np.float32).tobytes())
            except Exception as ex:
                _send(sock, b"x", str(ex).encode("utf-8", "replace"))
    finally:
        try:
            sock.close()
        except Exception:
            pass
    return 0

# ---------------------------------------------------------------- client side
class VpProxy:
    ""

    def __init__(self, path, prefer_gpu: bool = False, frontend: str = "nemo",
                 root=None, log=None, reply_timeout: float = 6.0,
                 spawn_timeout: float = 20.0, embed_budget_s: float = 10.0,
                 max_restarts: int = 3, worker=None):
        self.path = str(path)

        self.worker = list(worker) if worker else ["-X", "utf8=1", "-m", "app.vpworker"]
        self.frontend = str(frontend or "nemo")
        self.gpu_requested = bool(prefer_gpu)
        self.gpu = bool(prefer_gpu)
        self.root = root
        self.log = log or (lambda s: None)
        self.reply_timeout = float(reply_timeout)
        self.max_restarts = int(max_restarts)

        self.spawn_timeout = float(spawn_timeout)
        self.embed_budget_s = float(embed_budget_s)
        self.restarts = 0

        self.spawns = 0
        self.stopped = False
        self.demoted = ""

        self.providers: list[str] = []
        self.why = ""
        self.device = "cpu"
        self.honest = True
        self._lock = threading.Lock()
        self._proc = None
        self._sock = None
        self._spawn()

    # ------------------------------------------------------------------ spawn
    def _spawn(self, deadline: float | None = None) -> None:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        err = None
        try:
            if self.root is not None:
                logs = self.root / "logs"
                logs.mkdir(exist_ok=True)
                err = open(logs / "vpworker.log", "ab")
        except Exception:
            err = None
        cmd = [sys.executable] + self.worker + [
            str(port), self.path, "gpu" if self.gpu else "cpu", self.frontend]
        self._proc = subprocess.Popen(
            cmd, cwd=(str(self.root) if self.root is not None else None),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=err if err is not None else subprocess.DEVNULL,
            creationflags=0x08000000 if os.name == "nt" else 0)
        conn = None
        try:

            to = self.spawn_timeout
            if deadline is not None:
                to = max(0.2, min(to, deadline - time.monotonic()))
            listener.settimeout(to)
            try:
                conn, _ = listener.accept()
            except socket.timeout as e:
                raise RuntimeError(f"vpworker: потомок не подключился за "
                                   f"{self.spawn_timeout:.0f} с") from e
            conn.settimeout(_HANDSHAKE_S)
            tag, data = _recv_frame(conn)
            if tag != b"j":
                raise RuntimeError("vpworker: нет рукопожатия")
            info = json.loads(data.decode("utf-8", "replace"))
            self.device = str(info.get("device") or "cpu")
            self.honest = bool(info.get("honest", True))
            self.frontend = str(info.get("frontend") or self.frontend)

            self.providers = [str(x) for x in (info.get("providers") or [])]
            self.why = str(info.get("why") or "")
            conn.settimeout(self.reply_timeout)
            self._sock = conn
            self.spawns += 1
        except Exception:

            self._cleanup_spawn(conn)
            raise
        finally:
            listener.close()
            if err is not None:
                try:
                    err.close()
                except Exception:
                    pass

    def _cleanup_spawn(self, conn) -> None:
        ""
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.kill()
                p.wait(timeout=5)
            except Exception:
                pass

    def _kill(self) -> None:
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.kill()

                p.wait(timeout=5)
            except Exception:
                pass

    def _restart(self, why: Exception,
                 deadline: float | None = None) -> None:
        if self.stopped:
            raise RuntimeError("голосовой воркер остановлен") from why
        self._kill()
        if self.gpu:

            self.gpu = False
            self.demoted = f"{type(why).__name__}: {why}"
            self.log(f"voice: замок оборвался на видеокарте ({self.demoted}) — "
                     f"переехал на процессор, программа жива")
        self.restarts += 1
        if self.restarts > self.max_restarts:
            raise RuntimeError(f"голосовой воркер умер {self.restarts} раз: {why}")

        self._spawn(deadline=deadline)

    # ------------------------------------------------------------------- calls
    def embed(self, x) -> "object":
        ""
        import numpy as np
        if self.stopped:
            raise RuntimeError("голосовой воркер остановлен")
        payload = np.ascontiguousarray(np.asarray(x, dtype=np.float32).reshape(-1)).tobytes()

        t_end = time.monotonic() + self.embed_budget_s
        if not self._lock.acquire(
                timeout=max(0.1, t_end - time.monotonic())):
            raise TimeoutError(
                f"vpworker: захват замка сверх дедлайна "
                f"{self.embed_budget_s:.0f} с")
        try:
            if self._sock is None:
                self._spawn(deadline=t_end)
            last: Exception | None = None
            for _ in range(self.max_restarts + 1):
                if time.monotonic() > t_end:

                    raise TimeoutError(
                        f"vpworker: {self.embed_budget_s:.0f} с на "
                        f"подпись голоса — поток речи не ждёт")
                try:

                    if self._sock is not None:
                        self._sock.settimeout(
                            max(0.2, min(self.reply_timeout,
                                         t_end - time.monotonic())))
                    _send(self._sock, b"a", payload)
                    tag, data = _recv_frame(self._sock)
                except Exception as e:
                    last = e
                    self._restart(e, deadline=t_end)
                    continue
                if tag == b"e":

                    self.restarts = 0
                    return np.frombuffer(data, dtype=np.float32)
                raise RuntimeError(data.decode("utf-8", "replace") or "vpworker error")
            raise RuntimeError(f"voice worker dead: {last}")
        finally:
            self._lock.release()

    def park(self) -> None:
        ""
        with self._lock:
            if self._sock is not None:
                try:
                    _send(self._sock, b"q", b"")
                except Exception:
                    pass
            self._kill()

    def warm(self) -> bool:
        ""
        if self.stopped:
            return False
        with self._lock:
            if self._sock is not None:
                return True
            try:
                self._spawn()
                return True
            except Exception as e:
                self.log(f"voice: прогрев не удался ({e}) — первая "
                         f"подпись поднимет замок сама")
                return False

    def stop(self) -> None:
        with self._lock:
            self.stopped = True
            if self._sock is not None:
                try:
                    _send(self._sock, b"q", b"")
                except Exception:
                    pass
            self._kill()

def main(argv: list[str]) -> int:
    ""
    if len(argv) < 4:
        print("usage: python -m app.vpworker <port> <model.onnx> <cpu|gpu> <nemo>",
              file=sys.stderr)
        return 2
    from pathlib import Path
    from .model_trust import models
    models().verify("titanet", Path(argv[1]))
    return _worker_main(int(argv[0]), argv[1], argv[2] == "gpu", argv[3])

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
