"""
seren_probe.mcp.inprocess - call one of Probe's own routes without a socket.

The MCP tools reach the routes through this: a plain ASGI call into the app
object, through its whole middleware stack (the bearer check included), on
the caller's own event loop. Nothing here can open a connection - there is no
client in it, only the app it is handed - which is why it is written out
rather than borrowed from httpx's ASGITransport: httpx is confined to the
live layer (tests/test_layering.py, "only the live layer speaks http"), and
that guard stays absolute rather than gaining an exception for a module that
never needed the network.

THE ONE SUBTLETY, mirrored from httpx's transport: `receive` hands over the
body once and then WAITS until the response is complete before it says
http.disconnect. A receive that reports a disconnect straight away tells any
middleware listening for one (Starlette's BaseHTTPMiddleware does) that the
client hung up, and a route hours into a regrade would be cancelled for it.
"""
from __future__ import annotations

import asyncio
import json as _json
from typing import Any, Optional
from urllib.parse import quote, urlencode


async def call(app: Any, method: str, path: str, *, params: Optional[dict] = None,
               json: Any = None, headers: Optional[dict] = None) -> tuple[int, Any]:
    """Run one request through *app*. Returns (status, body): the body parsed
    as JSON when it is JSON, else the text."""
    body = b"" if json is None else _json.dumps(json).encode("utf-8")
    hdrs = [(b"host", b"127.0.0.1"), (b"content-length", str(len(body)).encode())]
    if json is not None:
        hdrs.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        hdrs.append((k.lower().encode("latin-1"), str(v).encode("latin-1")))
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": method.upper(), "scheme": "http",
        "path": path, "raw_path": quote(path).encode("ascii"), "root_path": "",
        "query_string": urlencode(params or {}, doseq=True).encode("ascii"),
        "headers": hdrs, "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 80),
    }
    request_sent = False
    response_done = asyncio.Event()
    status = 500
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await response_done.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                response_done.set()

    try:
        await app(scope, receive, send)
    finally:
        response_done.set()
    raw = b"".join(chunks)
    try:
        return status, _json.loads(raw) if raw else None
    except ValueError:
        return status, raw.decode("utf-8", "replace")


def segment(value: str) -> str:
    """One path segment from a caller (a run id, a bundle id). Refuses anything
    that could make it more than one segment, so an id can never steer the
    call to another route."""
    v = str(value or "")
    if not v or any(c in v for c in "/\\?#") or v in (".", ".."):
        raise ValueError(f"not an id: {value!r}")
    return v
