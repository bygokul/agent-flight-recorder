"""HTTP interception.

We intercept at the transport layer rather than wrapping SDK methods. That one
decision buys a lot: a single implementation covers the Anthropic, OpenAI,
Gemini and Ollama SDKs, and it does not break when an SDK renames a method or
restructures its client — because it never touches the SDK's Python surface at
all.

The subtlety that makes this actually work: **there is more than one httpx.**
The OpenAI SDK moved to `httpx2`, a separate distribution with the same API, so
patching `httpx.HTTPTransport` alone silently misses every OpenAI call — it
doesn't error, it just quietly hits the network during what you believed was an
offline replay. So we patch every installed httpx-compatible library we can
find, and :func:`patched_libraries` reports which ones, because "silently
recorded nothing" is the failure mode worth engineering against.

Both the sync and async transports are patched; an async agent is the common
case, not the exotic one.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Protocol

#: Distributions exposing the httpx API. Order is irrelevant; all are patched.
HTTP_LIBRARIES: tuple[str, ...] = ("httpx", "httpx2")


@dataclass(slots=True)
class Exchange:
    """A request we are about to make, or have just made."""

    url: str
    method: str
    headers: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None
    raw_body: bytes = b""


@dataclass(slots=True)
class Reply:
    """A response, real or replayed."""

    status: int = 200
    body: dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    raw: bytes = b""


class Handler(Protocol):
    """What the recorder and the replayer both implement."""

    def before(self, exchange: Exchange) -> Reply | None:
        """Return a canned reply to serve offline, or None to hit the network."""

    def after(self, exchange: Exchange, reply: Reply, elapsed_ms: int) -> None:
        """Observe a real reply."""


def available_libraries() -> list[str]:
    """Installed httpx-compatible libraries, in import order."""
    found = []
    for name in HTTP_LIBRARIES:
        try:
            importlib.import_module(name)
        except ImportError:
            continue
        found.append(name)
    return found


@contextmanager
def intercept(handler: Handler, *, only_providers: bool = True) -> Iterator[list[str]]:
    """Patch every installed HTTP library for the duration of the block.

    Yields the list of libraries actually patched — callers surface it, because
    an empty list means nothing will be recorded.
    """
    undo: list[Callable[[], None]] = []
    patched: list[str] = []

    for name in HTTP_LIBRARIES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        undo.extend(_patch_module(module, handler, only_providers))
        patched.append(name)

    try:
        yield patched
    finally:
        for restore in reversed(undo):
            restore()


def _patch_module(
    module: ModuleType, handler: Handler, only_providers: bool
) -> list[Callable[[], None]]:
    from flightrec import providers

    undo: list[Callable[[], None]] = []

    def should_handle(url: str) -> bool:
        # Shape-based detection needs the body, which we only have after
        # reading the request, so the URL check here is intentionally broad:
        # it filters obvious non-model traffic, and the recorder/replayer
        # re-checks with the body before acting.
        return True if not only_providers else _plausible(url)

    def _plausible(url: str) -> bool:
        if providers.detect(url) is not None:
            return True
        lowered = url.lower()
        return any(
            fragment in lowered
            for fragment in (
                "/messages",
                "/chat/completions",
                "/responses",
                ":generatecontent",
                "/api/chat",
                "/api/generate",
            )
        )

    # -- sync --------------------------------------------------------------
    sync_transport = getattr(module, "HTTPTransport", None)
    if sync_transport is not None:
        original_sync = sync_transport.handle_request

        def handle_request(self: Any, request: Any) -> Any:
            url = str(request.url)
            if not should_handle(url):
                return original_sync(self, request)

            exchange = _to_exchange(request)
            if (canned := handler.before(exchange)) is not None:
                return _to_response(module, canned, request)

            started = time.perf_counter()
            response = original_sync(self, request)
            reply = _to_reply(response)
            handler.after(exchange, reply, int((time.perf_counter() - started) * 1000))
            return _to_response(module, reply, request)

        sync_transport.handle_request = handle_request
        undo.append(lambda: setattr(sync_transport, "handle_request", original_sync))

    # -- async -------------------------------------------------------------
    async_transport = getattr(module, "AsyncHTTPTransport", None)
    if async_transport is not None:
        original_async = async_transport.handle_async_request

        async def handle_async_request(self: Any, request: Any) -> Any:
            url = str(request.url)
            if not should_handle(url):
                return await original_async(self, request)

            exchange = await _to_exchange_async(request)
            if (canned := handler.before(exchange)) is not None:
                return _to_response(module, canned, request)

            started = time.perf_counter()
            response = await original_async(self, request)
            reply = await _to_reply_async(response)
            handler.after(exchange, reply, int((time.perf_counter() - started) * 1000))
            return _to_response(module, reply, request)

        async_transport.handle_async_request = handle_async_request
        undo.append(lambda: setattr(async_transport, "handle_async_request", original_async))

    return undo


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def _to_exchange(request: Any) -> Exchange:
    raw = request.read()
    return Exchange(
        url=str(request.url),
        method=request.method,
        headers={k.lower(): v for k, v in request.headers.items()},
        body=_decode(raw),
        raw_body=raw,
    )


async def _to_exchange_async(request: Any) -> Exchange:
    raw = await request.aread()
    return Exchange(
        url=str(request.url),
        method=request.method,
        headers={k.lower(): v for k, v in request.headers.items()},
        body=_decode(raw),
        raw_body=raw,
    )


def _to_reply(response: Any) -> Reply:
    # Buffer the body even when the caller asked to stream. Recording is a
    # development-time activity, and a partially-read stream is not a cassette.
    raw = response.read()
    return Reply(
        status=response.status_code,
        body=_decode_response(raw, response.headers.get("content-type", "")),
        headers={k.lower(): v for k, v in response.headers.items()},
        raw=raw,
    )


async def _to_reply_async(response: Any) -> Reply:
    raw = await response.aread()
    return Reply(
        status=response.status_code,
        body=_decode_response(raw, response.headers.get("content-type", "")),
        headers={k.lower(): v for k, v in response.headers.items()},
        raw=raw,
    )


def _to_response(module: ModuleType, reply: Reply, request: Any) -> Any:
    """Build a library-native response the SDK can parse as if it were real."""
    headers = dict(reply.headers)
    # Drop hop-by-hop and length headers: the body we hand back may differ in
    # length from the recorded one, and a stale Content-Length wedges the client.
    for stale in ("content-length", "content-encoding", "transfer-encoding"):
        headers.pop(stale, None)

    if reply.raw:
        content = reply.raw
    else:
        content = json.dumps(reply.body or {}).encode()
        headers.setdefault("content-type", "application/json")

    return module.Response(reply.status, content=content, headers=headers, request=request)


def _decode(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _decode_response(raw: bytes, content_type: str) -> dict[str, Any] | None:
    """Decode a response body, aggregating SSE into a single message object.

    Agents stream, so a recorder that only understands `application/json`
    records nothing useful from the runs people actually have.
    """
    if "text/event-stream" in content_type.lower():
        from flightrec.streaming import aggregate_sse

        return aggregate_sse(raw.decode("utf-8", "replace"))
    return _decode(raw)
