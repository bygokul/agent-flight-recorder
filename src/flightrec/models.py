"""Core value types.

Two design decisions are load-bearing and worth stating up front.

**One span model, not two.** An LLM call, a tool call and an agent turn are the
same shape with different attributes, so they share :class:`Span`. That keeps the
cassette a flat, greppable event log instead of a nested structure that every
consumer has to re-walk, and it means the OpenTelemetry export is a field
mapping rather than a translation layer.

**Logical time, not wall time.** Spans carry millisecond offsets from the run's
start, never absolute timestamps. A cassette recorded on Tuesday and replayed on
Friday produces byte-identical spans, which is what makes "did the agent's
behaviour change?" a question about the agent rather than about the clock. The
wall-clock start is kept once, in the manifest, where it is metadata rather than
something a diff trips over.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal, Self

SpanKind = Literal["llm", "tool", "agent", "task"]

#: How a cassette may be used. The distinction is honest rather than cosmetic:
#: only `interactive` cassettes carry the request payloads needed to serve a
#: live agent offline. An `observed` cassette (e.g. ingested from a Claude Code
#: session) is a faithful trace you can evaluate, diff and view — but you cannot
#: re-drive the original agent from it, and the CLI says so rather than failing
#: mysteriously at replay time.
CassetteKind = Literal["interactive", "observed"]


class Outcome(StrEnum):
    OK = "ok"
    ERROR = "error"
    REFUSAL = "refusal"
    TRUNCATED = "truncated"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token counts, split by how they are actually priced.

    Cache tiers are separate fields rather than one lumped number because they
    differ by an order of magnitude in cost: a cache read is ~0.1x the input
    rate while a 1-hour cache write is 2x it. Collapsing them makes a cost
    report that is wrong by more than the number it reports.
    """

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0

    @property
    def total(self) -> int:
        return (
            self.input + self.output + self.cache_read + self.cache_write_5m + self.cache_write_1h
        )

    @property
    def billable_input(self) -> int:
        """Every token charged at some input-side rate."""
        return self.input + self.cache_read + self.cache_write_5m + self.cache_write_1h

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_write_5m=self.cache_write_5m + other.cache_write_5m,
            cache_write_1h=self.cache_write_1h + other.cache_write_1h,
        )

    def to_dict(self) -> dict[str, int]:
        return {k: v for k, v in _asdict(self).items() if v}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> TokenUsage:
        if not raw:
            return cls()
        return cls(**{k: int(v) for k, v in raw.items() if k in _USAGE_FIELDS})


_USAGE_FIELDS = frozenset(TokenUsage.__slots__)


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool the model asked for, and what came back."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    is_error: bool = False
    call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.arguments:
            out["arguments"] = self.arguments
        if self.result is not None:
            out["result"] = self.result
        if self.is_error:
            out["is_error"] = True
        if self.call_id:
            out["call_id"] = self.call_id
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolCall:
        return cls(
            name=raw["name"],
            arguments=raw.get("arguments") or {},
            result=raw.get("result"),
            is_error=bool(raw.get("is_error")),
            call_id=raw.get("call_id"),
        )


@dataclass(slots=True)
class Span:
    """One event in a run.

    ``request`` and ``response`` are the raw provider payloads. They are what
    makes replay possible, and they are also the reason redaction is not
    optional -- see :mod:`flightrec.cassette.redact`.
    """

    id: int
    kind: SpanKind
    name: str
    parent_id: int | None = None
    #: Milliseconds from the start of the run. Logical, not wall-clock.
    start_ms: int = 0
    duration_ms: int = 0
    outcome: Outcome = Outcome.OK

    # -- LLM-call fields ----------------------------------------------------
    provider: str | None = None
    model: str | None = None
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    stop_reason: str | None = None

    # -- tool-call fields ---------------------------------------------------
    tool: ToolCall | None = None

    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def is_llm(self) -> bool:
        return self.kind == "llm"

    @property
    def is_tool(self) -> bool:
        return self.kind == "tool"

    def redacted(self, **changes: Any) -> Span:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "start_ms": self.start_ms,
            "duration_ms": self.duration_ms,
        }
        if self.parent_id is not None:
            out["parent_id"] = self.parent_id
        if self.outcome is not Outcome.OK:
            out["outcome"] = self.outcome.value
        for key in ("provider", "model", "stop_reason", "error"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.request is not None:
            out["request"] = self.request
        if self.response is not None:
            out["response"] = self.response
        if usage := self.usage.to_dict():
            out["usage"] = usage
        if self.tool is not None:
            out["tool"] = self.tool.to_dict()
        if self.attributes:
            out["attributes"] = self.attributes
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Span:
        return cls(
            id=int(raw["id"]),
            kind=raw["kind"],
            name=raw["name"],
            parent_id=raw.get("parent_id"),
            start_ms=int(raw.get("start_ms", 0)),
            duration_ms=int(raw.get("duration_ms", 0)),
            outcome=Outcome(raw.get("outcome", "ok")),
            provider=raw.get("provider"),
            model=raw.get("model"),
            request=raw.get("request"),
            response=raw.get("response"),
            usage=TokenUsage.from_dict(raw.get("usage")),
            stop_reason=raw.get("stop_reason"),
            tool=ToolCall.from_dict(raw["tool"]) if raw.get("tool") else None,
            error=raw.get("error"),
            attributes=raw.get("attributes") or {},
        )


@dataclass(slots=True)
class RunMeta:
    """Everything about a run that is not a span."""

    name: str
    kind: CassetteKind = "interactive"
    #: Wall-clock start, kept once so span offsets can stay logical.
    recorded_at: str = ""
    source: str = "transport"
    command: list[str] = field(default_factory=list)
    agent: str | None = None
    provider: str | None = None
    model: str | None = None
    wall_duration_ms: int = 0
    format_version: int = 1
    recorder_version: str = ""
    labels: dict[str, str] = field(default_factory=dict)
    redactions: int = 0
    #: sha256 over the span log; a cassette that fails this has been edited.
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in _asdict(self).items() if v not in (None, "", [], {})}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunMeta:
        known = {k: v for k, v in raw.items() if k in _RUNMETA_FIELDS}
        return cls(**known)


_RUNMETA_FIELDS = frozenset(RunMeta.__slots__)


@dataclass(slots=True)
class Cassette:
    """A recorded run: metadata plus an ordered span log."""

    meta: RunMeta
    spans: list[Span] = field(default_factory=list)

    # -- derived views -------------------------------------------------------

    @property
    def llm_calls(self) -> list[Span]:
        return [s for s in self.spans if s.is_llm]

    @property
    def tool_calls(self) -> list[Span]:
        return [s for s in self.spans if s.is_tool]

    @property
    def usage(self) -> TokenUsage:
        total = TokenUsage()
        for span in self.spans:
            total = total + span.usage
        return total

    @property
    def models(self) -> list[str]:
        seen = {s.model for s in self.spans if s.model}
        return sorted(seen)

    @property
    def tool_names(self) -> list[str]:
        return [s.tool.name for s in self.tool_calls if s.tool]

    @property
    def final_text(self) -> str:
        """The last assistant text in the run -- what a user would call 'the answer'."""
        for span in reversed(self.spans):
            if span.is_llm and (text := extract_text(span.response)):
                return text
        return ""

    @property
    def replayable(self) -> bool:
        return self.meta.kind == "interactive" and any(
            s.request is not None for s in self.llm_calls
        )

    def next_span_id(self) -> int:
        return max((s.id for s in self.spans), default=0) + 1

    def add(self, span: Span) -> Span:
        self.spans.append(span)
        return span

    def compute_hash(self) -> str:
        """Content hash over the span log, excluding the manifest.

        Canonical JSON (sorted keys, no incidental whitespace) so the hash is a
        property of the *content*, not of how it happened to be serialised.
        """
        digest = hashlib.sha256()
        for span in self.spans:
            digest.update(
                json.dumps(span.to_dict(), sort_keys=True, separators=(",", ":")).encode()
            )
            digest.update(b"\n")
        return digest.hexdigest()

    def finalize(self) -> Self:
        self.meta.content_hash = self.compute_hash()
        return self


# ---------------------------------------------------------------------------
# payload helpers
# ---------------------------------------------------------------------------


def extract_text(response: dict[str, Any] | None) -> str:
    """Pull assistant text out of a provider response, whatever its shape.

    Handles the Anthropic ``content`` block list and the OpenAI
    ``choices[].message.content`` shape, so downstream code (assertions,
    reports, judges) never branches on provider.
    """
    if not response:
        return ""

    content = response.get("content")
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "\n".join(p for p in parts if p)
    if isinstance(content, str):
        return content

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(message, dict):
            text = message.get("content")
            if isinstance(text, str):
                return text
    return ""


def _asdict(obj: Any) -> dict[str, Any]:
    """dataclasses.asdict without the deep copy, for slotted frozen types."""
    return {name: getattr(obj, name) for name in obj.__slots__}
