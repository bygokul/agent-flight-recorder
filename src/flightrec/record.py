"""Recording a run.

Two entry points, because agents come in two shapes:

* **In-process** — ``with record("name") as rec:`` around your own agent code.
* **Subprocess** — ``afr record -- python my_agent.py``, for an agent you don't
  want to (or can't) import. A separate process can't be patched from the
  outside, so we inject a ``sitecustomize.py`` via ``PYTHONPATH``; Python
  imports it during interpreter startup, before any user code runs. It is the
  same mechanism coverage.py uses, and it means the recorded program needs no
  awareness of the recorder at all.

Tool calls get their own spans even though they never cross the wire. A model's
request to call a tool is visible in its response, and the *result* shows up in
the next request's message history — so a linking pass stitches the two halves
together. That is what makes `tool_call_count` and per-tool assertions possible
from pure HTTP interception, with no instrumentation in the agent.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flightrec import providers
from flightrec.cassette import store
from flightrec.cassette.redact import Redactor
from flightrec.models import Cassette, Outcome, RunMeta, Span, ToolCall
from flightrec.transport import Exchange, Reply, intercept

#: Environment contract for subprocess recording.
ENV_CASSETTE = "FLIGHTREC_CASSETTE"
ENV_DIR = "FLIGHTREC_DIR"
ENV_REDACT = "FLIGHTREC_REDACT"


@dataclass(slots=True)
class Recorder:
    """A :class:`~flightrec.transport.Handler` that writes into a cassette."""

    cassette: Cassette
    redactor: Redactor = field(default_factory=Redactor)
    started: float = field(default_factory=time.perf_counter)
    skipped: int = 0

    def before(self, exchange: Exchange) -> Reply | None:
        """Recording never short-circuits: always hit the real network."""
        return None

    def after(self, exchange: Exchange, reply: Reply, elapsed_ms: int) -> None:
        provider = providers.detect(exchange.url, exchange.body)
        if provider is None:
            return
        if exchange.body is None:
            # A generation endpoint with an unparseable body is worth counting
            # rather than dropping — a silently short cassette is the bug this
            # project exists to prevent.
            self.skipped += 1
            return

        request = self.redactor.scrub(exchange.body)
        response = self.redactor.scrub(reply.body) if reply.body else None
        model = providers.model_of(provider, request, response)

        span = Span(
            id=self.cassette.next_span_id(),
            kind="llm",
            name=f"{provider}.messages",
            start_ms=self._offset_ms() - elapsed_ms,
            duration_ms=elapsed_ms,
            provider=provider,
            model=model,
            request=request,
            response=response,
            usage=providers.usage_of(provider, response),
            stop_reason=providers.stop_reason_of(provider, response),
            outcome=_outcome_of(reply.status, providers.stop_reason_of(provider, response)),
            error=None if reply.status < 400 else f"HTTP {reply.status}",
        )
        self.cassette.add(span)

        # Emit a span per tool the model asked for. Results arrive later, in
        # the next request's history, and are linked in `link_tool_results`.
        for call in providers.tool_calls_of(provider, response):
            self.cassette.add(
                Span(
                    id=self.cassette.next_span_id(),
                    kind="tool",
                    name=call.name or "tool",
                    parent_id=span.id,
                    start_ms=span.start_ms + span.duration_ms,
                    # Tool arguments are model-authored text and can carry a
                    # secret the model was handed; scrub them like any payload.
                    tool=ToolCall(
                        name=call.name,
                        arguments=self.redactor.scrub(call.arguments),
                        call_id=call.call_id,
                    ),
                )
            )

    def _offset_ms(self) -> int:
        return int((time.perf_counter() - self.started) * 1000)


@contextmanager
def record(
    name: str,
    *,
    root: Path | str = store.DEFAULT_DIR,
    redact: bool = True,
    labels: dict[str, str] | None = None,
    save_on_exit: bool = True,
) -> Iterator[Cassette]:
    """Record every model call made inside the block.

    >>> with record("smoke") as cassette:
    ...     agent.run("hello")
    >>> cassette.usage.output
    """
    from flightrec import __version__

    cassette = Cassette(
        meta=RunMeta(
            name=name,
            kind="interactive",
            recorded_at=_utc_now(),
            source="transport",
            recorder_version=__version__,
            labels=labels or {},
        )
    )
    recorder = Recorder(cassette=cassette, redactor=Redactor(enabled=redact))
    wall_started = time.perf_counter()

    with intercept(recorder) as patched:
        cassette.meta.labels.setdefault("http_libraries", ",".join(patched) or "none")
        try:
            yield cassette
        finally:
            cassette.meta.wall_duration_ms = int((time.perf_counter() - wall_started) * 1000)
            cassette.meta.redactions = recorder.redactor.count
            link_tool_results(cassette)
            _summarize(cassette)
            if save_on_exit:
                store.save(cassette, root)


def link_tool_results(cassette: Cassette) -> int:
    """Attach each tool result to the span that requested it.

    A tool result is not an HTTP call — it appears in the *next* request's
    message history, keyed by the id the model issued. Walking requests in
    order and matching on that id recovers the full tool round-trip from pure
    transport interception, with nothing instrumented inside the agent.
    """
    pending: dict[str, Span] = {
        span.tool.call_id: span for span in cassette.tool_calls if span.tool and span.tool.call_id
    }
    if not pending:
        return 0

    linked = 0
    for span in cassette.llm_calls:
        for result_id, result, is_error in _tool_results_in(span.request):
            target = pending.pop(result_id, None)
            if target is None or target.tool is None:
                continue
            target.tool = ToolCall(
                name=target.tool.name,
                arguments=target.tool.arguments,
                result=result,
                is_error=is_error,
                call_id=result_id,
            )
            if is_error:
                target.outcome = Outcome.ERROR
            linked += 1
    return linked


def _tool_results_in(request: dict[str, Any] | None) -> Iterator[tuple[str, Any, bool]]:
    """Yield (tool_use_id, result, is_error) from a request's message history."""
    if not request:
        return
    for message in request.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            # Anthropic
            if block.get("type") == "tool_result" and block.get("tool_use_id"):
                yield str(block["tool_use_id"]), block.get("content"), bool(block.get("is_error"))
            # OpenAI puts results in their own role="tool" message
        if message.get("role") == "tool" and message.get("tool_call_id"):
            yield str(message["tool_call_id"]), message.get("content"), False


def _summarize(cassette: Cassette) -> None:
    """Fill manifest fields derivable from the spans."""
    models = cassette.models
    if models:
        cassette.meta.model = models[0] if len(models) == 1 else ",".join(models)
    providers_seen = sorted({s.provider for s in cassette.llm_calls if s.provider})
    if providers_seen:
        cassette.meta.provider = providers_seen[0]


def _outcome_of(status: int, stop_reason: str | None) -> Outcome:
    if status >= 400:
        return Outcome.ERROR
    match stop_reason:
        case "refusal":
            return Outcome.REFUSAL
        case "max_tokens" | "length":
            return Outcome.TRUNCATED
    return Outcome.OK


def _utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# subprocess recording
# ---------------------------------------------------------------------------


def bootstrap_dir() -> Path:
    """Directory holding the injected ``sitecustomize.py``."""
    return Path(__file__).resolve().parent / "_bootstrap"


def subprocess_env(
    name: str, root: Path | str, *, redact: bool = True, base: dict[str, str] | None = None
) -> dict[str, str]:
    """Environment that makes a child Python process record itself.

    ``PYTHONPATH`` is *prepended* to, never replaced — clobbering a caller's
    PYTHONPATH would break the very agent we're trying to record.
    """
    env = dict(base if base is not None else os.environ)
    existing = env.get("PYTHONPATH", "")
    injected = str(bootstrap_dir())
    env["PYTHONPATH"] = f"{injected}{os.pathsep}{existing}" if existing else injected
    env[ENV_CASSETTE] = name
    env[ENV_DIR] = str(root)
    env[ENV_REDACT] = "1" if redact else "0"
    return env


def install_from_env() -> Cassette | None:
    """Called by the injected ``sitecustomize``; starts recording if configured.

    Registers an ``atexit`` hook so the cassette is written even when the agent
    exits via an exception — a crashed run is exactly the one worth having.
    """
    name = os.environ.get(ENV_CASSETTE)
    if not name:
        return None

    import atexit

    root = os.environ.get(ENV_DIR, str(store.DEFAULT_DIR))
    redact = os.environ.get(ENV_REDACT, "1") != "0"

    manager = record(name, root=root, redact=redact)
    cassette = manager.__enter__()
    atexit.register(lambda: manager.__exit__(None, None, None))
    return cassette
