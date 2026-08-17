"""Running a suite and producing a scorecard.

The runner is the seam every consumer meets: the CLI renders a
:class:`Scorecard`, CI turns it into a PR comment and an exit code, and the
HTML report draws it. Keeping one result object means those three never
disagree about what happened.

Exit status has three states, not two, and the third is the interesting one:

* assertions failed          → the run is unacceptable
* metrics regressed          → the run is acceptable but got worse
* both clean                 → pass

Separating them is what lets a team adopt the gate incrementally — turn on
assertions first, watch metrics for a few weeks to learn the noise floor, then
start failing on regressions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from flightrec.cassette import store
from flightrec.evals import metrics as metrics_mod
from flightrec.evals.assertions import CheckResult, run_all
from flightrec.evals.baseline import Baseline, Comparison, Sample, Verdict, compare
from flightrec.evals.suite import Case, Suite
from flightrec.models import Cassette


@dataclass(slots=True)
class CaseResult:
    case: Case
    cassette: Cassette | None
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and not any(c.fails for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.fails]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "warn"]


@dataclass(slots=True)
class Scorecard:
    suite: str
    results: list[CaseResult] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    baseline_path: Path | None = None
    has_baseline: bool = False

    # -- assertion view ------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    @property
    def assertions_ok(self) -> bool:
        return not self.failed

    # -- regression view -----------------------------------------------------

    @property
    def regressions(self) -> list[Comparison]:
        return [c for c in self.comparisons if c.verdict.fails]

    @property
    def improvements(self) -> list[Comparison]:
        return [c for c in self.comparisons if c.verdict is Verdict.IMPROVED]

    @property
    def noise(self) -> list[Comparison]:
        return [c for c in self.comparisons if c.verdict is Verdict.NOISE]

    @property
    def metrics_ok(self) -> bool:
        return not self.regressions

    @property
    def ok(self) -> bool:
        return self.assertions_ok and self.metrics_ok

    def exit_code(self) -> int:
        """0 clean, 1 assertions failed, 2 metrics regressed."""
        if not self.assertions_ok:
            return 1
        if not self.metrics_ok:
            return 2
        return 0

    def totals(self) -> dict[str, float]:
        """Suite-wide metric totals, for a one-line summary."""
        out: dict[str, float] = {}
        for result in self.results:
            for name, value in result.metrics.items():
                out[name] = out.get(name, 0.0) + value
        return out


def run(
    suite: Suite,
    *,
    root: Path | str = store.DEFAULT_DIR,
    baseline_path: Path | str | None = None,
) -> Scorecard:
    """Evaluate every case in a suite, then compare metrics to the baseline."""
    results: list[CaseResult] = []

    for case in suite.cases:
        try:
            cassette = suite.resolve(case, root)
        except Exception as exc:
            results.append(CaseResult(case=case, cassette=None, error=str(exc)))
            continue

        results.append(
            CaseResult(
                case=case,
                cassette=cassette,
                checks=run_all(cassette, case.assertions),
                # Collect every metric for display; the suite's `metrics:`
                # block decides only which ones gate a regression. Otherwise a
                # suite that tracks two numbers reports zeros for the rest.
                metrics=metrics_mod.collect(cassette),
            )
        )

    resolved_baseline = Path(baseline_path) if baseline_path else suite.baseline_path
    card = Scorecard(suite=suite.name, results=results, baseline_path=resolved_baseline)

    if resolved_baseline and resolved_baseline.exists():
        card.has_baseline = True
        card.comparisons = compare(
            _tracked(results, suite), Baseline.load(resolved_baseline), suite.metrics
        )
    elif suite.metrics:
        # No baseline yet: still evaluate absolute budgets, which do not need
        # one. Otherwise a fresh repo silently enforces nothing.
        card.comparisons = compare(
            _tracked(results, suite), Baseline(suite=suite.name), suite.metrics
        )
    return card


def _tracked(results: list[CaseResult], suite: Suite) -> dict[str, dict[str, float]]:
    """Only the metrics the suite asked to track are compared or baselined."""
    names = set(suite.metrics)
    return {
        r.case.name: {k: v for k, v in r.metrics.items() if not names or k in names}
        for r in results
        if r.cassette
    }


def build_baseline(cards: list[Scorecard], suite_name: str) -> Baseline:
    """Fold one or more runs into a baseline.

    Passing several scorecards records the *spread* across them, which is what
    lets the gate distinguish a regression from ordinary nondeterminism. One
    run produces a baseline with no spread — usable, but it will be twitchier.
    """
    from datetime import UTC, datetime

    gathered: dict[str, dict[str, list[float]]] = {}
    for card in cards:
        for result in card.results:
            if not result.cassette:
                continue
            case = gathered.setdefault(result.case.name, {})
            for metric, value in result.metrics.items():
                case.setdefault(metric, []).append(value)

    return Baseline(
        suite=suite_name,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        cases={
            case: {metric: Sample.from_values(values) for metric, values in metrics.items()}
            for case, metrics in gathered.items()
        },
    )
