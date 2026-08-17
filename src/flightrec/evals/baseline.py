"""The regression gate.

A baseline is a committed snapshot of a suite's metrics. The gate compares a
fresh run against it and fails the build on a *meaningful* move.

Two rules keep it honest, and both exist because the naive version of this tool
is worse than no tool at all:

**Statistical honesty.** LLM agents are nondeterministic. With a single sample
per case you cannot distinguish a regression from noise, so a baseline records
the spread it observed, and a change inside that spread is reported as *noise*
rather than a failure. A gate that cries wolf gets disabled within a week, and
then nothing is watching.

**Direction and budget are different questions.** ``direction`` asks "did this
get worse than last time?" — relative, tolerant, baseline-dependent.
``budget`` asks "is this over the line?" — absolute, and it fails whether or
not the baseline agrees. A cost budget must hold even if the baseline was
already over it, otherwise a bad baseline silently becomes the new normal.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from flightrec.evals.metrics import DEFAULT_DIRECTIONS

#: Relative change tolerated before a move counts as a regression.
DEFAULT_TOLERANCE = 0.20
#: Absolute floor, so tiny numbers don't trip the relative test. A tool count
#: going 1 -> 2 is +100% relative but rarely a real regression.
DEFAULT_MIN_DELTA = 1e-9


class Verdict(StrEnum):
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    NOISE = "noise"
    REGRESSED = "regressed"
    OVER_BUDGET = "over_budget"
    NEW = "new"

    @property
    def fails(self) -> bool:
        return self in (Verdict.REGRESSED, Verdict.OVER_BUDGET)


@dataclass(frozen=True, slots=True)
class MetricRule:
    direction: str = "lower_is_better"
    tolerance: float = DEFAULT_TOLERANCE
    #: Absolute cap, enforced independently of the baseline.
    budget: float | None = None
    min_delta: float = DEFAULT_MIN_DELTA

    @classmethod
    def parse(cls, name: str, raw: Any) -> MetricRule:
        if raw is None:
            return cls(direction=DEFAULT_DIRECTIONS.get(name, "lower_is_better"))
        if isinstance(raw, int | float):  # bare number means a budget
            return cls(direction=DEFAULT_DIRECTIONS.get(name, "lower_is_better"), budget=float(raw))
        return cls(
            direction=str(raw.get("direction", DEFAULT_DIRECTIONS.get(name, "lower_is_better"))),
            tolerance=float(raw.get("tolerance", DEFAULT_TOLERANCE)),
            budget=float(raw["budget"]) if raw.get("budget") is not None else None,
            min_delta=float(raw.get("min_delta", DEFAULT_MIN_DELTA)),
        )


@dataclass(frozen=True, slots=True)
class Sample:
    """A baseline observation: the value, and how much it moved across runs."""

    value: float
    spread: float = 0.0
    samples: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"value": round(self.value, 6)}
        if self.samples > 1:
            out["spread"] = round(self.spread, 6)
            out["samples"] = self.samples
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> Sample:
        if isinstance(raw, int | float):
            return cls(value=float(raw))
        return cls(
            value=float(raw.get("value", 0.0)),
            spread=float(raw.get("spread", 0.0)),
            samples=int(raw.get("samples", 1)),
        )

    @classmethod
    def from_values(cls, values: list[float]) -> Sample:
        if not values:
            return cls(0.0)
        if len(values) == 1:
            return cls(values[0])
        return cls(
            value=statistics.fmean(values),
            # Population stdev: this is the whole observed set, not a sample of
            # a larger one, and stdev of n=2 is otherwise undefined.
            spread=statistics.pstdev(values),
            samples=len(values),
        )


@dataclass(frozen=True, slots=True)
class Comparison:
    case: str
    metric: str
    current: float
    baseline: float | None
    verdict: Verdict
    detail: str

    @property
    def delta(self) -> float:
        return self.current - (self.baseline or 0.0)

    @property
    def relative(self) -> float:
        if not self.baseline:
            return 0.0
        return (self.current - self.baseline) / abs(self.baseline)


@dataclass(slots=True)
class Baseline:
    """Committed metric snapshot for a suite."""

    suite: str = ""
    created_at: str = ""
    cases: dict[str, dict[str, Sample]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "created_at": self.created_at,
            "cases": {
                case: {metric: sample.to_dict() for metric, sample in metrics.items()}
                for case, metrics in sorted(self.cases.items())
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Baseline:
        return cls(
            suite=str(raw.get("suite", "")),
            created_at=str(raw.get("created_at", "")),
            cases={
                case: {metric: Sample.from_dict(value) for metric, value in metrics.items()}
                for case, metrics in (raw.get("cases") or {}).items()
            },
        )

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: Path | str) -> Baseline:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def compare(
    current: dict[str, dict[str, float]],
    baseline: Baseline,
    rules: dict[str, MetricRule],
) -> list[Comparison]:
    """Compare a run's metrics against the baseline, case by case."""
    out: list[Comparison] = []
    for case in sorted(current):
        recorded = baseline.cases.get(case, {})
        for metric in sorted(current[case]):
            rule = rules.get(metric, MetricRule.parse(metric, None))
            out.append(
                _compare_one(case, metric, current[case][metric], recorded.get(metric), rule)
            )
    return out


def _compare_one(
    case: str, metric: str, value: float, sample: Sample | None, rule: MetricRule
) -> Comparison:
    # A budget is absolute and is checked first: it must hold even when the
    # baseline is already over it, or a bad baseline becomes the new normal.
    if rule.budget is not None and _exceeds_budget(value, rule):
        return Comparison(
            case,
            metric,
            value,
            sample.value if sample else None,
            Verdict.OVER_BUDGET,
            f"{_fmt(value)} exceeds budget {_fmt(rule.budget)}",
        )

    if sample is None:
        return Comparison(case, metric, value, None, Verdict.NEW, f"{_fmt(value)} (no baseline)")

    delta = value - sample.value
    if abs(delta) <= rule.min_delta:
        return Comparison(case, metric, value, sample.value, Verdict.UNCHANGED, _fmt(value))

    worse = delta > 0 if rule.direction == "lower_is_better" else delta < 0
    if not worse:
        return Comparison(
            case,
            metric,
            value,
            sample.value,
            Verdict.IMPROVED,
            f"{_fmt(sample.value)} → {_fmt(value)}",
        )

    # Within the spread the baseline itself exhibited, this is noise, not a
    # regression. Reported so it stays visible, but it does not fail the build.
    if sample.samples > 1 and abs(delta) <= sample.spread:
        return Comparison(
            case,
            metric,
            value,
            sample.value,
            Verdict.NOISE,
            f"{_fmt(sample.value)} → {_fmt(value)} (within observed spread "
            f"±{_fmt(sample.spread)} over {sample.samples} runs)",
        )

    if abs(delta) <= abs(sample.value) * rule.tolerance:
        return Comparison(
            case,
            metric,
            value,
            sample.value,
            Verdict.UNCHANGED,
            f"{_fmt(sample.value)} → {_fmt(value)} (within {rule.tolerance:.0%} tolerance)",
        )

    return Comparison(
        case,
        metric,
        value,
        sample.value,
        Verdict.REGRESSED,
        f"{_fmt(sample.value)} → {_fmt(value)} "
        f"({_signed_pct((value - sample.value) / abs(sample.value)) if sample.value else '—'})",
    )


def _exceeds_budget(value: float, rule: MetricRule) -> bool:
    assert rule.budget is not None
    return value > rule.budget if rule.direction == "lower_is_better" else value < rule.budget


def _fmt(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    if abs(value) < 0.01:
        return f"{value:.5f}".rstrip("0").rstrip(".")
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def _signed_pct(fraction: float) -> str:
    return f"{fraction:+.0%}"
