"""Ingest a Claude Code session as an observed cassette.

``claude -p "…" --output-format stream-json --verbose`` emits a JSONL event
stream carrying everything a trace needs: the model, per-turn token usage split
by cache tier, every tool call with its arguments and result, and a terminal
record with duration and cost. Ingesting it gives real agent traces — real tool
sequences, real cache behaviour, real spend — from a Claude Code subscription,
with no API key and no per-token cost.

The result is deliberately marked ``kind="observed"``. A Claude Code trace has
no request payloads, so it cannot drive a live agent offline; it can be
evaluated, diffed, costed and viewed. Modelling that honestly is better than
producing a cassette that looks replayable and fails confusingly at replay
time — see :class:`~flightrec.replay.ReplayNotSupportedError`.

Event shapes handled::

    {"type": "system",    "subtype": "init", "model": …, "tools": [...], "cwd": …}
    {"type": "assistant", "message": {"model": …, "usage": {...},
                                      "content": [{"type": "text"|"tool_use", …}]}}
    {"type": "user",      "message": {"content": [{"type": "tool_result", …}]}}
    {"type": "result",    "subtype": "success", "duration_ms": …,
                          "total_cost_usd": …, "usage": {...}, "num_turns": …}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from flightrec.cassette.redact import Redactor
from flightrec.models import Cassette, Outcome, RunMeta, Span, TokenUsage, ToolCall

SOURCE = "claude-code"


def parse_stream(
    lines: Iterable[str],
    *,
    name: str,
    redact: bool = True,
    labels: dict[str, str] | None = None,
) -> Cassette:
    """Build a cassette from Claude Code's `stream-json` output."""
    from flightrec import __version__

    redactor = Redactor(enabled=redact)
    cassette = Cassette(
        meta=RunMeta(
            name=name,
            kind="observed",
            source=SOURCE,
            recorder_version=__version__,
            labels=dict(labels or {}),
        )
    )

    pending_tools: dict[str, Span] = {}
    turn = 0

    for event in _iter_events(lines):
        match event.get("type"):
            case "system" if event.get("subtype") == "init":
                _apply_init(cassette, event)

            case "assistant":
                turn += 1
                message = event.get("message") or {}
                span = cassette.add(
                    Span(
                        id=cassette.next_span_id(),
                        kind="llm",
                        name=f"claude-code.turn.{turn}",
                        provider="anthropic",
                        model=message.get("model"),
                        # No request payload: this is an observed trace. The
                        # response is kept so text assertions and the viewer work.
                        response=redactor.scrub(_response_of(message)),
                        usage=_usage_of(message.get("usage")),
                        stop_reason=message.get("stop_reason"),
                    )
                )
                for call in _tool_uses(message):
                    tool_span = cassette.add(
                        Span(
                            id=cassette.next_span_id(),
                            kind="tool",
                            name=call.name,
                            parent_id=span.id,
                            tool=ToolCall(
                                name=call.name,
                                arguments=redactor.scrub(call.arguments),
                                call_id=call.call_id,
                            ),
                        )
                    )
                    if call.call_id:
                        pending_tools[call.call_id] = tool_span

            case "user":
                for call_id, result, is_error in _tool_results(event.get("message") or {}):
                    target = pending_tools.pop(call_id, None)
                    if target is None or target.tool is None:
                        continue
                    target.tool = ToolCall(
                        name=target.tool.name,
                        arguments=target.tool.arguments,
                        result=redactor.scrub(_truncate(result)),
                        is_error=is_error,
                        call_id=call_id,
                    )
                    if is_error:
                        target.outcome = Outcome.ERROR

            case "result":
                _apply_result(cassette, event)

    cassette.meta.redactions = redactor.count
    return cassette


def load_file(path: Path | str, *, name: str | None = None, redact: bool = True) -> Cassette:
    """Ingest a saved `stream-json` file."""
    target = Path(path)
    return parse_stream(
        target.read_text(encoding="utf-8").splitlines(),
        name=name or target.stem,
        redact=redact,
        labels={"ingested_from": target.name},
    )


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------


def _iter_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        stripped = line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            yield parsed


def _apply_init(cassette: Cassette, event: dict[str, Any]) -> None:
    cassette.meta.provider = "anthropic"
    cassette.meta.agent = "claude-code"
    if model := event.get("model"):
        cassette.meta.model = str(model)
    for key in ("claude_code_version", "permissionMode", "session_id"):
        if value := event.get(key):
            cassette.meta.labels[key] = str(value)
    if tools := event.get("tools"):
        cassette.meta.labels["available_tools"] = str(len(tools))


def _apply_result(cassette: Cassette, event: dict[str, Any]) -> None:
    if duration := event.get("duration_ms"):
        cassette.meta.wall_duration_ms = int(duration)
    for key, label in (
        ("session_id", "session_id"),
        ("num_turns", "num_turns"),
        ("subtype", "result"),
    ):
        if (value := event.get(key)) is not None:
            cassette.meta.labels[label] = str(value)
    # Claude Code reports its own cost. Keep it as a label rather than as the
    # cassette's cost: it is subscription-billed and priced differently from
    # the public API rates our own accounting uses, and quietly mixing the two
    # would make a cost comparison meaningless.
    if (cost := event.get("total_cost_usd")) is not None:
        cassette.meta.labels["reported_cost_usd"] = f"{float(cost):.6f}"
    if event.get("is_error"):
        cassette.meta.labels["is_error"] = "true"


def _response_of(message: dict[str, Any]) -> dict[str, Any]:
    """Keep the response in Anthropic Messages shape so downstream code is uniform."""
    return {
        "id": message.get("id"),
        "model": message.get("model"),
        "role": message.get("role", "assistant"),
        "content": message.get("content") or [],
        "stop_reason": message.get("stop_reason"),
        "usage": message.get("usage") or {},
    }


def _usage_of(usage: dict[str, Any] | None) -> TokenUsage:
    from flightrec.providers import anthropic_usage

    return anthropic_usage(usage or {})


def _tool_uses(message: dict[str, Any]) -> Iterator[ToolCall]:
    for block in message.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            yield ToolCall(
                name=str(block.get("name", "tool")),
                arguments=block.get("input") or {},
                call_id=block.get("id"),
            )


def _tool_results(message: dict[str, Any]) -> Iterator[tuple[str, Any, bool]]:
    content = message.get("content")
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            call_id = block.get("tool_use_id")
            if call_id:
                yield str(call_id), block.get("content"), bool(block.get("is_error"))


#: Tool results can be entire file contents. Cassettes are committed, so cap
#: them — the assertion surface is "what did the tool return", not every byte.
_MAX_RESULT_CHARS = 4000


def _truncate(result: Any) -> Any:
    if isinstance(result, str) and len(result) > _MAX_RESULT_CHARS:
        return result[:_MAX_RESULT_CHARS] + f"\n…[truncated {len(result)} chars]"
    if isinstance(result, list):
        return [_truncate(item) for item in result]
    if isinstance(result, dict):
        return {k: _truncate(v) for k, v in result.items()}
    return result
