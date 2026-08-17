"""Eval suites: YAML in, scorecard out.

A suite names the cassettes to evaluate, the assertions that gate them, and the
metrics to track. It is deliberately declarative and deliberately small — the
whole thing should fit on a screen, because a suite nobody can read is a suite
nobody maintains.

    name: refactor-agent
    cassettes: cassettes/*
    assertions:
      - tool_budget: {max: 6}
      - no_tool_errors: {}
      - contains: {text: "def add"}
    metrics:
      cost_usd:   {budget: 0.25}
      tool_calls: {direction: lower_is_better, tolerance: 0.25}

Per-case overrides let one suite cover several cassettes without duplicating the
shared checks::

    cases:
      - cassette: hard-refactor
        assertions:
          - tool_budget: {max: 12}   # replaces the suite-level budget
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from flightrec.cassette import store
from flightrec.evals.baseline import MetricRule
from flightrec.models import Cassette


@dataclass(slots=True)
class Case:
    """One cassette plus the checks that apply to it."""

    name: str
    cassette: str
    assertions: list[dict[str, Any]] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class Suite:
    name: str
    cases: list[Case] = field(default_factory=list)
    metrics: dict[str, MetricRule] = field(default_factory=dict)
    metric_names: list[str] = field(default_factory=list)
    baseline_path: Path | None = None
    source_path: Path | None = None

    @classmethod
    def load(cls, path: Path | str, *, root: Path | str | None = None) -> Suite:
        target = Path(path)
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw, source_path=target, root=root)

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        source_path: Path | None = None,
        root: Path | str | None = None,
    ) -> Suite:
        base = Path(root) if root else (source_path.parent if source_path else Path())
        shared = list(raw.get("assertions") or [])

        cases: list[Case] = []
        for entry in raw.get("cases") or []:
            name = str(entry.get("name") or entry.get("cassette"))
            cases.append(
                Case(
                    name=name,
                    cassette=str(entry["cassette"]),
                    # Per-case assertions *replace* the shared ones for the
                    # types they redefine, so a harder case can raise a budget
                    # without restating every other check.
                    assertions=_merge_assertions(shared, entry.get("assertions") or []),
                    labels={k: str(v) for k, v in (entry.get("labels") or {}).items()},
                )
            )

        if pattern := raw.get("cassettes"):
            for path in _expand(str(pattern), base):
                if any(c.cassette == path.name for c in cases):
                    continue
                cases.append(Case(name=path.name, cassette=path.name, assertions=list(shared)))

        metrics_raw = raw.get("metrics") or {}
        if isinstance(metrics_raw, list):  # bare list of names, no rules
            metrics_raw = dict.fromkeys((str(m) for m in metrics_raw), None)
        rules = {name: MetricRule.parse(name, cfg) for name, cfg in metrics_raw.items()}

        baseline = raw.get("baseline")
        return cls(
            name=str(raw.get("name") or (source_path.stem if source_path else "suite")),
            cases=sorted(cases, key=lambda c: c.name),
            metrics=rules,
            metric_names=list(rules),
            baseline_path=(base / str(baseline)) if baseline else None,
            source_path=source_path,
        )

    def resolve(self, case: Case, root: Path | str) -> Cassette:
        """Load the cassette a case names, tolerating a path or a bare name."""
        candidate = Path(case.cassette)
        target = candidate if candidate.is_absolute() else Path(root) / case.cassette
        if not (target / store.MANIFEST_NAME).exists():
            direct = Path(case.cassette)
            if (direct / store.MANIFEST_NAME).exists():
                target = direct
        return store.load(target)


def _merge_assertions(
    shared: list[dict[str, Any]], overrides: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Case assertions override shared ones of the same type; others carry over."""
    from flightrec.evals.assertions import _split

    override_types = set()
    for spec in overrides:
        try:
            override_types.add(_split(spec)[0])
        except ValueError:
            continue

    kept = []
    for spec in shared:
        try:
            name = _split(spec)[0]
        except ValueError:
            continue
        if name not in override_types:
            kept.append(spec)
    return [*kept, *overrides]


def _expand(pattern: str, base: Path) -> list[Path]:
    """Expand a cassette glob to concrete cassette directories."""
    if pattern in ("*", "cassettes/*", "./*"):
        root = base / "cassettes" if (base / "cassettes").is_dir() else base
        return store.discover(root)

    cleaned = pattern.rstrip("/*") or "."
    candidate = base / cleaned
    if (candidate / store.MANIFEST_NAME).exists():
        return [candidate]
    if candidate.is_dir():
        return store.discover(candidate)
    return sorted(p for p in base.glob(pattern) if (p / store.MANIFEST_NAME).exists())
