"""Metrics extracted from a run.

Metrics are numbers tracked *over time*; assertions are pass/fail gates on a
single run. The split matters because most agent regressions are not failures —
the agent still answers correctly, it just now takes nine tool calls instead of
four, or costs 3x more. An assertion-only suite is blind to exactly the class
of problem that makes agents expensive.
"""

from __future__ import annotations

from collections.abc import Callable

from flightrec.evals.assertions import total_cost
from flightrec.models import Cassette, Outcome

MetricFn = Callable[[Cassette], float]

#: Every metric is a float so the regression gate has one comparison rule.
METRICS: dict[str, MetricFn] = {
    "llm_calls": lambda c: float(len(c.llm_calls)),
    "tool_calls": lambda c: float(len(c.tool_calls)),
    "distinct_tools": lambda c: float(len(set(c.tool_names))),
    "cost_usd": total_cost,
    "input_tokens": lambda c: float(c.usage.billable_input),
    "output_tokens": lambda c: float(c.usage.output),
    "cache_read_tokens": lambda c: float(c.usage.cache_read),
    "total_tokens": lambda c: float(c.usage.total),
    "duration_ms": lambda c: float(
        c.meta.wall_duration_ms or sum(s.duration_ms for s in c.llm_calls)
    ),
    "error_count": lambda c: float(sum(1 for s in c.spans if s.outcome is Outcome.ERROR)),
    "tool_error_count": lambda c: float(sum(1 for s in c.tool_calls if s.tool and s.tool.is_error)),
    "final_length": lambda c: float(len(c.final_text)),
}

#: Direction used when a suite doesn't state one. Everything here is a cost or
#: a failure count, so lower is better; quality scores must opt in explicitly.
DEFAULT_DIRECTIONS: dict[str, str] = dict.fromkeys(METRICS, "lower_is_better")


def collect(cassette: Cassette, names: list[str] | None = None) -> dict[str, float]:
    """Compute metrics for a run. Unknown names are skipped, not invented."""
    wanted = names or list(METRICS)
    return {name: METRICS[name](cassette) for name in wanted if name in METRICS}


def unknown(names: list[str]) -> list[str]:
    return [n for n in names if n not in METRICS]
