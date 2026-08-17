"""Cassette factories shared by the tests.

A module rather than conftest fixtures because several tests need to build
*several* cassettes in one test (comparing two runs, checking hash stability),
which fixtures make awkward.
"""

from __future__ import annotations

from flightrec.models import Cassette, RunMeta, Span, TokenUsage, ToolCall


def make_span(span_id: int = 1, **kwargs: object) -> Span:
    defaults: dict[str, object] = {
        "kind": "llm",
        "name": "anthropic.messages",
        "provider": "anthropic",
        "model": "claude-opus-5",
        "request": {"model": "claude-opus-5", "messages": [{"role": "user", "content": "hi"}]},
        "response": {
            "model": "claude-opus-5",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
        },
        "usage": TokenUsage(input=100, output=20),
    }
    defaults.update(kwargs)
    return Span(id=span_id, **defaults)  # type: ignore[arg-type]


def make_cassette(
    name: str = "sample",
    *,
    turns: int = 2,
    tools: list[str] | None = None,
    kind: str = "interactive",
) -> Cassette:
    """A small, fully-formed cassette with predictable numbers."""
    cassette = Cassette(meta=RunMeta(name=name, kind=kind, recorded_at="2026-08-17T12:00:00Z"))
    for turn in range(turns):
        cassette.add(
            make_span(
                cassette.next_span_id(),
                request={
                    "model": "claude-opus-5",
                    "messages": [{"role": "user", "content": f"turn {turn}"}],
                },
                response={
                    "model": "claude-opus-5",
                    "content": [{"type": "text", "text": f"answer {turn}"}],
                    "stop_reason": "end_turn",
                },
                usage=TokenUsage(input=100, output=20, cache_read=50),
            )
        )
    for tool_name in tools or []:
        cassette.add(
            Span(
                id=cassette.next_span_id(),
                kind="tool",
                name=tool_name,
                tool=ToolCall(name=tool_name, arguments={"q": "x"}, result="ok"),
            )
        )
    return cassette
