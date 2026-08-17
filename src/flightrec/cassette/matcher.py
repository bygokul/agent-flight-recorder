"""Matching a live request against a recorded one.

This is the hard part of record/replay, and the part most VCR-style tools do
badly. An agent re-run is not a deterministic sequence of identical requests:
prompts carry timestamps, tool results carry fresh UUIDs, and a retry reorders
things. A matcher that only does exact-hash comparison fails on the second run
and reports nothing more useful than "no match".

So matching is a cascade, and **failure is diagnosed rather than announced**:

    exact       byte-identical canonical request        strongest
    normalized  identical after dropping volatile paths
    sequence    next unconsumed call in recorded order  weakest, opt-in

Each recorded call is consumed once, so a loop that calls the model five times
replays five distinct responses rather than the same one repeatedly.

When nothing matches, :class:`MatchFailure` carries a JSON-path diff against
the closest recorded candidate — the difference between "your agent changed"
and "your prompt has a timestamp in it" is usually one line of that diff.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from flightrec.models import Cassette, Span

Strategy = Literal["exact", "normalized", "sequence"]

#: Request fields that legitimately differ between runs and must not defeat a
#: match. Dotted paths; `*` matches any list index or mapping key.
DEFAULT_VOLATILE_PATHS: tuple[str, ...] = (
    "metadata.user_id",
    "metadata.request_id",
    "metadata",
    "extra_headers",
    "stream",
)

#: How much of a payload to show in a diff before truncating.
_DIFF_VALUE_CHARS = 120
_MAX_DIFF_LINES = 12


@dataclass(slots=True)
class MatchFailure:
    """Why no recorded call matched, with enough detail to act on."""

    reason: str
    diff: list[str] = field(default_factory=list)
    closest_span_id: int | None = None
    remaining: int = 0

    def render(self) -> str:
        lines = [self.reason]
        if self.closest_span_id is not None:
            lines.append(f"closest recorded call: span {self.closest_span_id}")
        lines.extend(f"  {d}" for d in self.diff[:_MAX_DIFF_LINES])
        if len(self.diff) > _MAX_DIFF_LINES:
            lines.append(f"  … {len(self.diff) - _MAX_DIFF_LINES} more differences")
        if self.remaining:
            lines.append(f"{self.remaining} recorded call(s) still unconsumed")
        return "\n".join(lines)


class NoMatchError(RuntimeError):
    """Raised in strict replay when a live request has no recorded counterpart."""

    def __init__(self, failure: MatchFailure) -> None:
        super().__init__(failure.render())
        self.failure = failure


@dataclass(slots=True)
class Matcher:
    """Serves recorded responses to live requests.

    ``allow_sequence`` is the interesting knob. With it on, an unrecognised
    request still gets the next recorded response in order, which keeps a
    lightly-drifted agent replayable. With it off, drift is a hard error. CI
    gates want it off; local iteration usually wants it on.
    """

    cassette: Cassette
    allow_sequence: bool = True
    volatile_paths: tuple[str, ...] = DEFAULT_VOLATILE_PATHS
    _consumed: set[int] = field(default_factory=set)
    matched_by: dict[int, Strategy] = field(default_factory=dict)
    # Declared rather than assigned in __post_init__: `slots=True` forbids
    # setting an attribute the class never declared.
    _exact: dict[str, list[Span]] = field(default_factory=dict, init=False, repr=False)
    _normal: dict[str, list[Span]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        for span in self.cassette.llm_calls:
            if span.request is None:
                continue
            self._exact.setdefault(fingerprint(span.request), []).append(span)
            self._normal.setdefault(
                fingerprint(normalize(span.request, self.volatile_paths)), []
            ).append(span)

    @property
    def pending(self) -> list[Span]:
        return [
            s
            for s in self.cassette.llm_calls
            if s.request is not None and s.id not in self._consumed
        ]

    def match(self, request: dict[str, Any]) -> Span:
        """Return the recorded call for ``request``, or raise :class:`NoMatchError`."""
        for strategy, table, key in (
            ("exact", self._exact, fingerprint(request)),
            (
                "normalized",
                self._normal,
                fingerprint(normalize(request, self.volatile_paths)),
            ),
        ):
            for span in table.get(key, ()):
                if span.id not in self._consumed:
                    return self._take(span, strategy)  # type: ignore[arg-type]

        if self.allow_sequence and (pending := self.pending):
            return self._take(pending[0], "sequence")

        raise NoMatchError(self._explain(request))

    # -- internals -----------------------------------------------------------

    def _take(self, span: Span, strategy: Strategy) -> Span:
        self._consumed.add(span.id)
        self.matched_by[span.id] = strategy
        return span

    def _explain(self, request: dict[str, Any]) -> MatchFailure:
        pending = self.pending
        if not pending:
            return MatchFailure(
                reason=(
                    "the agent made more model calls than the cassette recorded "
                    f"({len(self.cassette.llm_calls)} recorded, all consumed). "
                    "Re-record, or check for an added retry/step."
                )
            )

        closest = min(pending, key=lambda s: _distance(request, s.request or {}))
        return MatchFailure(
            reason="no recorded call matches this request",
            diff=diff_payloads(closest.request or {}, request),
            closest_span_id=closest.id,
            remaining=len(pending),
        )


# ---------------------------------------------------------------------------
# canonicalisation
# ---------------------------------------------------------------------------


def fingerprint(payload: Any) -> str:
    """Stable hash of a payload, independent of key order and formatting."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def normalize(payload: Any, volatile_paths: tuple[str, ...] = DEFAULT_VOLATILE_PATHS) -> Any:
    """Drop volatile fields so incidental churn doesn't break a match."""
    return _copy_without(payload, [p.split(".") for p in volatile_paths], [])


def _copy_without(value: Any, drops: list[list[str]], path: list[str]) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            child = [*path, key]
            if any(_path_matches(child, drop) for drop in drops):
                continue
            out[key] = _copy_without(item, drops, child)
        return out
    if isinstance(value, list):
        return [_copy_without(item, drops, [*path, "*"]) for item in value]
    return value


def _path_matches(path: list[str], pattern: list[str]) -> bool:
    if len(path) != len(pattern):
        return False
    return all(p == "*" or p == actual for actual, p in zip(path, pattern, strict=True))


# ---------------------------------------------------------------------------
# diffing
# ---------------------------------------------------------------------------


def diff_payloads(expected: Any, actual: Any) -> list[str]:
    """Human-readable JSON-path diff, ordered by where it appears."""
    out: list[str] = []
    _diff_into(expected, actual, "", out)
    return out


def _diff_into(expected: Any, actual: Any, path: str, out: list[str]) -> None:
    where = path or "(root)"
    if type(expected) is not type(actual) and not (
        isinstance(expected, int | float) and isinstance(actual, int | float)
    ):
        out.append(f"{where}: type {_tname(expected)} → {_tname(actual)}")
        return

    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else key
            if key not in actual:
                out.append(f"{child}: missing in live request")
            elif key not in expected:
                out.append(f"{child}: unexpected in live request")
            else:
                _diff_into(expected[key], actual[key], child, out)
        return

    if isinstance(expected, list):
        if len(expected) != len(actual):
            out.append(f"{where}: length {len(expected)} → {len(actual)}")
        for index, (e, a) in enumerate(zip(expected, actual, strict=False)):
            _diff_into(e, a, f"{path}[{index}]", out)
        return

    if expected != actual:
        out.append(f"{where}: {_short(expected)} → {_short(actual)}")


def _distance(a: dict[str, Any], b: dict[str, Any]) -> int:
    """Cheap dissimilarity score, used only to pick the closest candidate."""
    return len(diff_payloads(b, a))


def _tname(value: Any) -> str:
    return type(value).__name__


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    if len(text) <= _DIFF_VALUE_CHARS:
        return repr(text) if isinstance(value, str) else text
    return f"{text[:_DIFF_VALUE_CHARS]}… ({len(text)} chars)"


#: Kept so existing `except NoMatch` code keeps working.
NoMatch = NoMatchError
