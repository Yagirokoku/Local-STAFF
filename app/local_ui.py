"""Browser boundary shared by the first-run installer and the conversation UI.

Only the loopback UI may control the app from a browser. This is not user
authentication. Other trusted local processes can still use the native APIs.
"""
from __future__ import annotations

HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
RESPONSE_HEADERS = (
    ("X-Frame-Options", "DENY"),
    ("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; object-src 'none'"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)
ASGI_HEADERS = tuple((key.lower().encode("ascii"), value.encode("ascii"))
                     for key, value in RESPONSE_HEADERS)

def local_request(headers, port, *, navigation=False):
    """Match a browser's Origin to the exact local authority, including its port."""
    fields = {}
    for key, value in headers:
        key = key.lower()
        if key in {"host", "origin", "sec-fetch-site", "sec-fetch-mode"}:
            if key in fields:
                return False
            fields[key] = value.lower()
    host = fields.get("host", "")
    tail = "" if port == 80 else f":{port}"
    if host not in {"127.0.0.1" + tail, "localhost" + tail, "[::1]" + tail}:
        return False
    origin = fields.get("origin")
    if origin is not None and origin != "http://" + host:
        return False
    site = fields.get("sec-fetch-site")
    if site in (None, "same-origin"):
        return True
    # The setup window navigates to the app on a different loopback port.
    return navigation and fields.get("sec-fetch-mode") == "navigate"

class LocalUI:
    """Reject foreign browser requests before dispatch, including WebSocket handshakes."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        server = scope.get("server")
        client = scope.get("client")
        headers = ((k.decode("latin-1"), v.decode("latin-1")) for k,v in scope.get("headers", []))
        navigation = scope.get("method") == "GET" and scope["path"] == "/"
        if not (server and client and client[0] in HOSTS
                and local_request(headers, server[1], navigation=navigation)):
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await send({"type": "http.response.start", "status": 403, "headers": list(ASGI_HEADERS)})
                await send({"type": "http.response.body", "body": b"Local UI only"})
            return
        if kind == "websocket":
            return await self.app(scope, receive, send)

        async def with_headers(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *ASGI_HEADERS]}
            await send(message)
        return await self.app(scope, receive, with_headers)
