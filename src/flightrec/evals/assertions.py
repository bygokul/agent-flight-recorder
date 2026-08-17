"""Deterministic assertions over a recorded run.

Every check here is a pure function of the cassette — no model call, no
network, no key. That is deliberate: an eval suite that needs an LLM to grade it
is an eval suite that cannot run on every pull request. LLM-as-judge has its
place (see :mod:`flightrec.evals.judge`) but it belongs *on top of* a
deterministic base, not instead of one.

Assertions answer "is this run acceptable?" and gate the build. Metrics
(:mod:`flightrec.evals.metrics`) answer "how did this run compare to last
time?" and gate regressions. Keeping the two separate matters: a run can be
perfectly acceptable and still be twice as expensive as yesterday, and you want
to hear about that without failing the build.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from flightrec import pricing
from flightrec.models import Cassette, Outcome, extract_text


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    #: `error` fails the suite; `warn` is reported but does not.
    severity: str = "error"

    @property
    def fails(self) -> bool:
        return not self.passed and self.severity == "error"


AssertionFn = Callable[[Cassette, dict[str, Any]], CheckResult]

REGISTRY: dict[str, AssertionFn] = {}


def assertion(name: str) -> Callable[[AssertionFn], AssertionFn]:
    def register(fn: AssertionFn) -> AssertionFn:
        REGISTRY[name] = fn
        return fn

    return register


def run_all(cassette: Cassette, specs: list[dict[str, Any]]) -> list[CheckResult]:
    """Evaluate every assertion spec against a cassette."""
    results: list[CheckResult] = []
    for spec in specs:
        name, config = _split(spec)
        fn = REGISTRY.get(name)
        if fn is None:
            results.append(
                CheckResult(
                    name=name,
                    passed=False,
                    detail=(
                        f"unknown assertion '{name}'. Available: " + ", ".join(sorted(REGISTRY))
                    ),
                )
            )
            continue
        results.append(fn(cassette, config))
    return results


def _split(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Accept both `{tool_budget: {max: 6}}` and `{type: tool_budget, max: 6}`."""
    if "type" in spec:
        config = {k: v for k, v in spec.items() if k != "type"}
        return str(spec["type"]), config
    if len(spec) == 1:
        name, config = next(iter(spec.items()))
        return name, config if isinstance(config, dict) else {"value": config}
    raise ValueError(f"cannot interpret assertion spec: {spec!r}")


def _severity(config: dict[str, Any]) -> str:
    return "warn" if config.get("warn_only") else "error"


# ---------------------------------------------------------------------------
# tool behaviour
# ---------------------------------------------------------------------------


@assertion("tool_budget")
def tool_budget(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    """Bound how many tools the agent called.

    The single most useful agent assertion: a loop that starts thrashing shows
    up here long before it shows up in output quality.
    """
    count = len(cassette.tool_calls)
    low = int(config.get("min", 0))
    high = config.get("max")
    ok = count >= low and (high is None or count <= int(high))
    bound = f"{low}–{high}" if high is not None else f"≥{low}"
    return CheckResult(
        "tool_budget", ok, f"{count} tool call(s), expected {bound}", _severity(config)
    )


@assertion("tool_used")
def tool_used(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    name = str(config.get("name") or config.get("value", ""))
    used = cassette.tool_names
    ok = name in used
    return CheckResult(
        "tool_used",
        ok,
        f"'{name}' {'used' if ok else 'never called'}; saw {used or 'none'}",
        _severity(config),
    )


@assertion("tool_not_used")
def tool_not_used(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    name = str(config.get("name") or config.get("value", ""))
    ok = name not in cassette.tool_names
    return CheckResult(
        "tool_not_used", ok, f"'{name}' {'not called' if ok else 'was called'}", _severity(config)
    )


@assertion("tool_sequence")
def tool_sequence(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    """Require an ordered subsequence of tool calls.

    A subsequence rather than an exact match, so an agent that inserts an extra
    lookup still passes — the thing being pinned is the *order of the steps
    that matter*, not the absence of any others.
    """
    expected = [str(n) for n in (config.get("contains") or config.get("value") or [])]
    actual = cassette.tool_names
    remaining = list(expected)
    for name in actual:
        if remaining and name == remaining[0]:
            remaining.pop(0)
    ok = not remaining
    detail = f"expected order {expected}, saw {actual}"
    if not ok:
        detail += f"; never reached {remaining[0]!r}"
    return CheckResult("tool_sequence", ok, detail, _severity(config))


@assertion("no_tool_errors")
def no_tool_errors(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    failed = [s.name for s in cassette.tool_calls if s.tool and s.tool.is_error]
    return CheckResult(
        "no_tool_errors",
        not failed,
        "no failing tool calls" if not failed else f"tool errors: {failed}",
        _severity(config),
    )


# ---------------------------------------------------------------------------
# output content
# ---------------------------------------------------------------------------


@assertion("contains")
def contains(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    needle = str(config.get("text") or config.get("value", ""))
    haystack = _target_text(cassette, config)
    if config.get("ignore_case", True):
        ok = needle.lower() in haystack.lower()
    else:
        ok = needle in haystack
    return CheckResult(
        "contains",
        ok,
        f"{needle!r} {'found' if ok else 'not found'} in output",
        _severity(config),
    )


@assertion("not_contains")
def not_contains(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    needle = str(config.get("text") or config.get("value", ""))
    haystack = _target_text(cassette, config)
    ok = needle.lower() not in haystack.lower()
    return CheckResult(
        "not_contains",
        ok,
        f"{needle!r} {'absent' if ok else 'present'} in output",
        _severity(config),
    )


@assertion("matches")
def matches(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    pattern = str(config.get("pattern") or config.get("value", ""))
    haystack = _target_text(cassette, config)
    try:
        ok = re.search(pattern, haystack, re.MULTILINE | re.DOTALL) is not None
    except re.error as exc:
        return CheckResult("matches", False, f"invalid regex {pattern!r}: {exc}")
    return CheckResult(
        "matches", ok, f"/{pattern}/ {'matched' if ok else 'did not match'}", _severity(config)
    )


@assertion("json_output")
def json_output(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    """The final answer parses as JSON, optionally with required keys."""
    text = _target_text(cassette, config).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return CheckResult(
            "json_output", False, f"output is not valid JSON: {exc}", _severity(config)
        )

    required = [str(k) for k in (config.get("required_keys") or [])]
    if isinstance(parsed, dict) and required:
        missing = [k for k in required if k not in parsed]
        return CheckResult(
            "json_output",
            not missing,
            "all required keys present" if not missing else f"missing keys: {missing}",
            _severity(config),
        )
    return CheckResult(
        "json_output", True, f"valid JSON ({type(parsed).__name__})", _severity(config)
    )


# ---------------------------------------------------------------------------
# run health
# ---------------------------------------------------------------------------


@assertion("no_errors")
def no_errors(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    bad = [s for s in cassette.spans if s.outcome is Outcome.ERROR]
    return CheckResult(
        "no_errors",
        not bad,
        "no errored spans"
        if not bad
        else f"{len(bad)} errored span(s): "
        + ", ".join(f"{s.name}({s.error or 'tool error'})" for s in bad[:3]),
        _severity(config),
    )


@assertion("no_refusal")
def no_refusal(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    refused = [s for s in cassette.spans if s.outcome is Outcome.REFUSAL]
    return CheckResult(
        "no_refusal",
        not refused,
        "no refusals" if not refused else f"{len(refused)} refusal(s)",
        _severity(config),
    )


@assertion("not_truncated")
def not_truncated(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    """Catch answers cut off by `max_tokens` — a silent quality killer."""
    cut = [s for s in cassette.spans if s.outcome is Outcome.TRUNCATED]
    return CheckResult(
        "not_truncated",
        not cut,
        "no truncated responses" if not cut else f"{len(cut)} response(s) hit the token cap",
        _severity(config),
    )


@assertion("max_turns")
def max_turns(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    limit = int(config.get("max") or config.get("value", 0))
    count = len(cassette.llm_calls)
    return CheckResult(
        "max_turns", count <= limit, f"{count} model call(s), limit {limit}", _severity(config)
    )


@assertion("cost_budget")
def cost_budget(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    limit = float(config.get("max_usd") or config.get("value", 0))
    actual = total_cost(cassette)
    unknown = pricing.unknown_models(cassette.models)
    detail = f"{pricing.format_usd(actual)} of {pricing.format_usd(limit)} budget"
    if unknown:
        # A $0 line for an unpriced model would look like a pass. Say so.
        detail += f" (no rates for {', '.join(unknown)} — cost is a lower bound)"
    return CheckResult("cost_budget", actual <= limit, detail, _severity(config))


@assertion("token_budget")
def token_budget(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    usage = cassette.usage
    checks = {
        "output": (config.get("max_output"), usage.output),
        "input": (config.get("max_input"), usage.billable_input),
        "total": (config.get("max_total"), usage.total),
    }
    breaches = [
        f"{label} {actual} > {int(limit)}"
        for label, (limit, actual) in checks.items()
        if limit is not None and actual > int(limit)
    ]
    return CheckResult(
        "token_budget",
        not breaches,
        "within token budget" if not breaches else "; ".join(breaches),
        _severity(config),
    )


@assertion("latency")
def latency(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    limit = int(config.get("max_ms") or config.get("value", 0))
    actual = cassette.meta.wall_duration_ms or sum(s.duration_ms for s in cassette.llm_calls)
    return CheckResult(
        "latency", actual <= limit, f"{actual}ms, limit {limit}ms", _severity(config)
    )


@assertion("model_is")
def model_is(cassette: Cassette, config: dict[str, Any]) -> CheckResult:
    """Pin the model. Catches an accidental downgrade in a config change."""
    expected = str(config.get("name") or config.get("value", ""))
    actual = cassette.models
    ok = actual == [expected] or (len(actual) == 1 and actual[0].startswith(expected))
    return CheckResult(
        "model_is", ok, f"expected {expected}, ran {actual or 'nothing'}", _severity(config)
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def total_cost(cassette: Cassette) -> float:
    """Cost of a run at public list rates, priced on its recording date."""
    on = _recorded_date(cassette)
    return sum(pricing.cost_usd(s.usage, s.model, on) for s in cassette.spans)


def _recorded_date(cassette: Cassette) -> Any:
    from datetime import date

    raw = cassette.meta.recorded_at
    if not raw:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _target_text(cassette: Cassette, config: dict[str, Any]) -> str:
    """Which text a content assertion looks at.

    Defaults to the final answer, because that is what a user sees. `scope: all`
    searches every assistant turn, which is what you want when checking that
    the agent *mentioned* something along the way.
    """
    scope = str(config.get("scope", "final"))
    if scope == "all":
        return "\n".join(extract_text(s.response) for s in cassette.llm_calls)
    if scope == "tools":
        return "\n".join(
            json.dumps(s.tool.to_dict(), default=str) for s in cassette.tool_calls if s.tool
        )
    return cassette.final_text
