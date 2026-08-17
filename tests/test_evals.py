"""Assertions, metrics, pricing and the regression gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from flightrec import pricing
from flightrec.cassette import store
from flightrec.evals import metrics as metrics_mod
from flightrec.evals.assertions import run_all, total_cost
from flightrec.evals.baseline import Baseline, MetricRule, Sample, Verdict, compare
from flightrec.evals.runner import build_baseline, run
from flightrec.evals.suite import Suite
from flightrec.models import Cassette, Outcome, TokenUsage
from helpers import make_cassette

# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------


def test_cache_tiers_are_priced_apart() -> None:
    """A cache read is 0.1x input; a 1-hour write is 2x. 20x apart, not the same."""
    read = pricing.cost_usd(TokenUsage(cache_read=1_000_000), "claude-opus-5")
    write = pricing.cost_usd(TokenUsage(cache_write_1h=1_000_000), "claude-opus-5")
    plain = pricing.cost_usd(TokenUsage(input=1_000_000), "claude-opus-5")
    assert read == pytest.approx(plain * 0.1)
    assert write == pytest.approx(plain * 2.0)
    assert write == pytest.approx(read * 20)


def test_output_is_priced_separately_from_input() -> None:
    million = 1_000_000
    assert pricing.cost_usd(TokenUsage(input=million), "claude-opus-5") == pytest.approx(5.0)
    assert pricing.cost_usd(TokenUsage(output=million), "claude-opus-5") == pytest.approx(25.0)


def test_dated_snapshots_resolve_to_their_family() -> None:
    resolved = pricing.resolve("claude-opus-4-5-20251101")
    assert resolved is not None and resolved[0] == "claude-opus-4-5"


def test_provider_prefixes_resolve() -> None:
    resolved = pricing.resolve("anthropic.claude-opus-5")
    assert resolved is not None and resolved[0] == "claude-opus-5"


def test_introductory_rates_expire() -> None:
    """Re-costing an old cassette must not silently reprice history."""
    million = TokenUsage(input=1_000_000)
    during = pricing.cost_usd(million, "claude-sonnet-5", date(2026, 8, 1))
    after = pricing.cost_usd(million, "claude-sonnet-5", date(2026, 9, 1))
    assert during == pytest.approx(2.0)
    assert after == pytest.approx(3.0)


def test_unknown_models_cost_zero_and_are_reported() -> None:
    """An invented rate is worse than an absent one — but say so."""
    assert pricing.cost_usd(TokenUsage(input=1000), "some-local-llama") == 0.0
    assert pricing.unknown_models(["claude-opus-5", "some-local-llama"]) == ["some-local-llama"]


def test_small_costs_are_not_rounded_to_zero() -> None:
    assert pricing.format_usd(0.00004) != "$0.00"
    assert pricing.format_usd(0) == "$0"


# ---------------------------------------------------------------------------
# assertions
# ---------------------------------------------------------------------------


def check(cassette: Cassette, spec: dict) -> tuple[bool, str]:
    result = run_all(cassette, [spec])[0]
    return result.passed, result.detail


def test_tool_budget_bounds_the_loop() -> None:
    cassette = make_cassette(tools=["a", "b", "c"])
    assert check(cassette, {"tool_budget": {"max": 3}})[0]
    assert not check(cassette, {"tool_budget": {"max": 2}})[0]


def test_tool_sequence_allows_extra_steps_between() -> None:
    """A subsequence, not an exact match: an added lookup shouldn't fail."""
    cassette = make_cassette(tools=["search", "unrelated", "write"])
    assert check(cassette, {"tool_sequence": {"contains": ["search", "write"]}})[0]
    assert not check(cassette, {"tool_sequence": {"contains": ["write", "search"]}})[0]


def test_tool_sequence_says_where_it_stopped() -> None:
    cassette = make_cassette(tools=["search"])
    ok, detail = check(cassette, {"tool_sequence": {"contains": ["search", "deploy"]}})
    assert not ok
    assert "'deploy'" in detail


def test_content_assertions_target_the_final_answer_by_default() -> None:
    cassette = make_cassette(turns=2)  # answers: "answer 0", "answer 1"
    assert check(cassette, {"contains": {"text": "answer 1"}})[0]
    assert not check(cassette, {"contains": {"text": "answer 0"}})[0]
    assert check(cassette, {"contains": {"text": "answer 0", "scope": "all"}})[0]


def test_no_errors_names_the_failing_span() -> None:
    cassette = make_cassette()
    cassette.spans[0].outcome = Outcome.ERROR
    cassette.spans[0].error = "HTTP 500"
    ok, detail = check(cassette, {"no_errors": {}})
    assert not ok
    assert "HTTP 500" in detail


def test_truncation_is_caught() -> None:
    cassette = make_cassette()
    cassette.spans[0].outcome = Outcome.TRUNCATED
    assert not check(cassette, {"not_truncated": {}})[0]


def test_refusal_is_caught() -> None:
    cassette = make_cassette()
    cassette.spans[0].outcome = Outcome.REFUSAL
    assert not check(cassette, {"no_refusal": {}})[0]


def test_cost_budget_flags_unpriced_models() -> None:
    """A $0 line for an unpriced model would otherwise look like a pass."""
    cassette = make_cassette()
    for span in cassette.spans:
        span.model = "mystery-model"
    ok, detail = check(cassette, {"cost_budget": {"max_usd": 0.01}})
    assert ok  # costs 0, so within budget
    assert "lower bound" in detail


def test_json_output_checks_required_keys() -> None:
    cassette = make_cassette(turns=1)
    cassette.spans[0].response = {"content": [{"type": "text", "text": '```json\n{"a":1}\n```'}]}
    assert check(cassette, {"json_output": {}})[0]
    assert not check(cassette, {"json_output": {"required_keys": ["a", "b"]}})[0]


def test_warn_only_does_not_fail_the_suite() -> None:
    cassette = make_cassette(tools=["a", "b"])
    result = run_all(cassette, [{"tool_budget": {"max": 0, "warn_only": True}}])[0]
    assert not result.passed
    assert not result.fails  # reported, but not a build failure


def test_unknown_assertion_is_reported_not_ignored() -> None:
    ok, detail = check(make_cassette(), {"does_not_exist": {}})
    assert not ok
    assert "unknown assertion" in detail


def test_model_is_pins_the_model() -> None:
    """Catches an accidental downgrade in a config change."""
    cassette = make_cassette()
    assert check(cassette, {"model_is": {"name": "claude-opus-5"}})[0]
    assert not check(cassette, {"model_is": {"name": "claude-haiku-4-5"}})[0]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_metrics_are_all_floats() -> None:
    collected = metrics_mod.collect(make_cassette(tools=["a"]))
    assert set(collected) == set(metrics_mod.METRICS)
    assert all(isinstance(v, float) for v in collected.values())


def test_total_cost_uses_the_recording_date() -> None:
    cassette = make_cassette()
    cassette.meta.recorded_at = "2026-08-17T00:00:00Z"
    assert total_cost(cassette) > 0


# ---------------------------------------------------------------------------
# regression gate
# ---------------------------------------------------------------------------


def gate(current: float, baseline: Sample, **rule: object) -> Verdict:
    rules = {"m": MetricRule.parse("m", rule or None)}
    result = compare({"case": {"m": current}}, Baseline(cases={"case": {"m": baseline}}), rules)
    return result[0].verdict


def test_a_large_increase_regresses() -> None:
    assert gate(10.0, Sample(4.0)) is Verdict.REGRESSED


def test_a_small_increase_is_within_tolerance() -> None:
    assert gate(4.4, Sample(4.0), tolerance=0.25) is Verdict.UNCHANGED


def test_a_decrease_is_an_improvement() -> None:
    assert gate(2.0, Sample(4.0)) is Verdict.IMPROVED


def test_direction_can_be_inverted() -> None:
    """Quality scores go the other way."""
    assert gate(0.6, Sample(0.9), direction="higher_is_better") is Verdict.REGRESSED
    assert gate(0.95, Sample(0.9), direction="higher_is_better") is Verdict.IMPROVED


def test_change_within_observed_spread_is_noise_not_regression() -> None:
    """The rule that keeps the gate from crying wolf on a nondeterministic agent."""
    noisy = Sample(value=4.0, spread=3.0, samples=5)
    assert gate(6.5, noisy) is Verdict.NOISE


def test_change_beyond_observed_spread_still_regresses() -> None:
    noisy = Sample(value=4.0, spread=1.0, samples=5)
    assert gate(9.0, noisy) is Verdict.REGRESSED


def test_budget_fails_even_when_the_baseline_agrees() -> None:
    """Otherwise a bad baseline silently becomes the new normal."""
    assert gate(9.0, Sample(9.0), budget=5.0) is Verdict.OVER_BUDGET


def test_a_new_metric_is_not_a_failure() -> None:
    result = compare({"case": {"m": 1.0}}, Baseline(), {"m": MetricRule.parse("m", None)})
    assert result[0].verdict is Verdict.NEW
    assert not result[0].verdict.fails


def test_sample_records_spread_across_runs() -> None:
    sample = Sample.from_values([4.0, 6.0, 5.0])
    assert sample.value == pytest.approx(5.0)
    assert sample.spread > 0
    assert sample.samples == 3


def test_baseline_survives_a_round_trip(tmp_path: Path) -> None:
    original = Baseline(suite="s", cases={"c": {"m": Sample.from_values([1.0, 3.0])}})
    restored = Baseline.load(original.save(tmp_path / "b.json"))
    assert restored.cases["c"]["m"].samples == 2
    assert restored.cases["c"]["m"].value == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# suite + runner
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "cassettes"
    store.save(make_cassette("good", tools=["read_file"]), root)
    store.save(make_cassette("chatty", tools=["a", "b", "c", "d", "e"]), root)
    return tmp_path


def write_suite(base: Path, body: dict) -> Path:
    path = base / "suite.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def test_suite_expands_a_cassette_glob(workspace: Path) -> None:
    suite = Suite.load(write_suite(workspace, {"name": "s", "cassettes": "cassettes/*"}))
    assert [c.name for c in suite.cases] == ["chatty", "good"]


def test_per_case_assertions_override_shared_ones(workspace: Path) -> None:
    path = write_suite(
        workspace,
        {
            "name": "s",
            "assertions": [{"tool_budget": {"max": 2}}, {"no_errors": {}}],
            "cases": [{"cassette": "chatty", "assertions": [{"tool_budget": {"max": 9}}]}],
        },
    )
    card = run(Suite.load(path), root=workspace / "cassettes")
    assert card.assertions_ok  # the relaxed per-case budget won
    # ...and the shared assertion the case didn't override still applied.
    assert any(c.name == "no_errors" for c in card.results[0].checks)


def test_runner_reports_assertion_failures(workspace: Path) -> None:
    path = write_suite(
        workspace,
        {"name": "s", "cassettes": "cassettes/*", "assertions": [{"tool_budget": {"max": 2}}]},
    )
    card = run(Suite.load(path), root=workspace / "cassettes")
    assert not card.assertions_ok
    assert card.exit_code() == 1
    assert [r.case.name for r in card.failed] == ["chatty"]


def test_exit_code_distinguishes_failure_from_regression(workspace: Path) -> None:
    """Adoption depends on this: fail on assertions first, on metrics later."""
    path = write_suite(
        workspace,
        {"name": "s", "cassettes": "cassettes/*", "metrics": {"tool_calls": {"tolerance": 0.1}}},
    )
    suite = Suite.load(path)
    baseline_path = workspace / "baseline.json"
    build_baseline([run(suite, root=workspace / "cassettes")], "s").save(baseline_path)

    # Clean re-run.
    card = run(suite, root=workspace / "cassettes", baseline_path=baseline_path)
    assert card.exit_code() == 0

    # Now the agent gets chattier: assertions still pass, metrics regress.
    store.save(make_cassette("good", tools=["a", "b", "c", "d"]), workspace / "cassettes")
    regressed = run(suite, root=workspace / "cassettes", baseline_path=baseline_path)
    assert regressed.assertions_ok
    assert not regressed.metrics_ok
    assert regressed.exit_code() == 2


def test_budgets_are_enforced_without_a_baseline(workspace: Path) -> None:
    """A fresh repo must not silently enforce nothing."""
    path = write_suite(
        workspace,
        {"name": "s", "cassettes": "cassettes/*", "metrics": {"tool_calls": {"budget": 2}}},
    )
    card = run(Suite.load(path), root=workspace / "cassettes")
    assert not card.has_baseline
    assert card.exit_code() == 2


def test_all_metrics_are_collected_even_when_few_are_tracked(workspace: Path) -> None:
    """Reports show every metric; only tracked ones gate a regression."""
    path = write_suite(
        workspace,
        {"name": "s", "cassettes": "cassettes/*", "metrics": {"cost_usd": None}},
    )
    card = run(Suite.load(path), root=workspace / "cassettes")
    assert "total_tokens" in card.results[0].metrics
    assert {c.metric for c in card.comparisons} == {"cost_usd"}


def test_missing_cassette_becomes_a_failed_case(workspace: Path) -> None:
    path = write_suite(workspace, {"name": "s", "cases": [{"cassette": "nope"}]})
    card = run(Suite.load(path), root=workspace / "cassettes")
    assert not card.assertions_ok
    assert card.results[0].error is not None


def test_markdown_report_leads_with_the_verdict(workspace: Path) -> None:
    from flightrec.report import markdown

    path = write_suite(
        workspace,
        {"name": "s", "cassettes": "cassettes/*", "assertions": [{"tool_budget": {"max": 2}}]},
    )
    rendered = markdown.scorecard(run(Suite.load(path), root=workspace / "cassettes"))
    assert rendered.splitlines()[2].startswith("❌ **FAIL**")
    assert "tool_budget" in rendered
