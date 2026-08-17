"""CLI smoke tests, with a focus on the exit-code contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from flightrec.cassette import store
from flightrec.cli import app
from helpers import make_cassette

runner = CliRunner()
FIXTURE = Path(__file__).parent / "fixtures" / "claude_code_session.jsonl"


def flat(output: str) -> str:
    """Collapse whitespace so assertions survive any line wrapping."""
    return " ".join(output.split())


@pytest.fixture
def root(tmp_path: Path) -> Path:
    base = tmp_path / "cassettes"
    store.save(make_cassette("good", tools=["read_file"]), base)
    store.save(make_cassette("chatty", tools=["a", "b", "c", "d", "e"]), base)
    return base


def suite_file(base: Path, body: dict) -> Path:
    path = base / "suite.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def test_version_reports_interceptable_libraries() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "httpx" in flat(result.output)


def test_ls_lists_cassettes(root: Path) -> None:
    result = runner.invoke(app, ["ls", "--root", str(root)])
    assert result.exit_code == 0
    # Assert that both cassettes are listed, not how rich lays them out: cells
    # are legitimately truncated in a narrow terminal, and that is not this
    # test's subject.
    rows = [line for line in result.output.splitlines() if line.strip()]
    assert len(rows) == 3  # header + two cassettes
    assert "good" in flat(result.output)


def test_ls_on_empty_directory_exits_nonzero(tmp_path: Path) -> None:
    assert runner.invoke(app, ["ls", "--root", str(tmp_path)]).exit_code == 1


def test_show_reports_replayability(root: Path) -> None:
    result = runner.invoke(app, ["show", "good", "--root", str(root)])
    assert result.exit_code == 0
    assert "replayable" in flat(result.output)


def test_ingest_writes_an_observed_cassette(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["ingest", str(FIXTURE), "--name", "cc", "--root", str(tmp_path / "c")]
    )
    assert result.exit_code == 0
    assert store.load(tmp_path / "c" / "cc").meta.kind == "observed"


def test_ingest_rejects_a_non_stream_file(tmp_path: Path) -> None:
    junk = tmp_path / "junk.jsonl"
    junk.write_text("nothing here\n")
    result = runner.invoke(app, ["ingest", str(junk), "--root", str(tmp_path / "c")])
    assert result.exit_code == 2
    assert "no events parsed" in flat(result.output)


def test_verify_passes_on_clean_cassettes(root: Path) -> None:
    assert runner.invoke(app, ["verify", "all", "--root", str(root)]).exit_code == 0


def test_verify_fails_on_a_tampered_cassette(root: Path) -> None:
    spans = root / "good" / store.SPANS_NAME
    spans.write_text(spans.read_text().replace("answer 0", "tampered"))
    result = runner.invoke(app, ["verify", "all", "--root", str(root)])
    assert result.exit_code == 1


def test_verify_fails_on_an_unredacted_secret(root: Path) -> None:
    """The pre-commit safety net: a key in a cassette is a permanent leak."""
    cassette = store.load(root / "good")
    cassette.spans[0].request = {"messages": [{"content": "key ghp_" + "A" * 24}]}
    store.save(cassette, root)
    result = runner.invoke(app, ["verify", "good", "--root", str(root)])
    assert result.exit_code == 1
    assert "secret" in flat(result.output).lower()


def test_cost_reports_a_total(root: Path) -> None:
    result = runner.invoke(app, ["cost", "all", "--root", str(root)])
    assert result.exit_code == 0
    assert "total" in flat(result.output)


def test_eval_exit_codes(root: Path, tmp_path: Path) -> None:
    """0 clean, 1 assertions failed, 2 metrics regressed — the CI contract."""
    strict = suite_file(
        tmp_path, {"name": "s", "cassettes": str(root), "assertions": [{"tool_budget": {"max": 2}}]}
    )
    assert runner.invoke(app, ["eval", str(strict), "--root", str(root)]).exit_code == 1

    lenient = suite_file(
        tmp_path,
        {"name": "s", "cassettes": str(root), "assertions": [{"tool_budget": {"max": 9}}]},
    )
    assert runner.invoke(app, ["eval", str(lenient), "--root", str(root)]).exit_code == 0

    budgeted = suite_file(
        tmp_path,
        {"name": "s", "cassettes": str(root), "metrics": {"tool_calls": {"budget": 2}}},
    )
    assert runner.invoke(app, ["eval", str(budgeted), "--root", str(root)]).exit_code == 2


def test_warn_only_downgrades_a_regression(root: Path, tmp_path: Path) -> None:
    path = suite_file(
        tmp_path, {"name": "s", "cassettes": str(root), "metrics": {"tool_calls": {"budget": 2}}}
    )
    result = runner.invoke(app, ["eval", str(path), "--root", str(root), "--warn-only"])
    assert result.exit_code == 0
    assert "not failing" in flat(result.output)


def test_eval_writes_a_markdown_report(root: Path, tmp_path: Path) -> None:
    path = suite_file(tmp_path, {"name": "s", "cassettes": str(root)})
    report = tmp_path / "out" / "report.md"
    runner.invoke(app, ["eval", str(path), "--root", str(root), "--md", str(report)])
    assert report.exists()
    assert report.read_text().startswith("## Agent evals")


def test_baseline_then_eval_is_clean(root: Path, tmp_path: Path) -> None:
    path = suite_file(
        tmp_path,
        {
            "name": "s",
            "cassettes": str(root),
            "metrics": {"tool_calls": None},
            "baseline": "baseline.json",
        },
    )
    assert runner.invoke(app, ["baseline", str(path), "--root", str(root)]).exit_code == 0
    assert (tmp_path / "baseline.json").exists()
    assert runner.invoke(app, ["eval", str(path), "--root", str(root)]).exit_code == 0


def test_eval_on_a_missing_suite_is_a_clear_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["eval", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 2
    assert "not found" in flat(result.output)


def test_record_requires_a_command() -> None:
    result = runner.invoke(app, ["record", "--name", "x"])
    assert result.exit_code == 2
    assert "nothing to run" in flat(result.output)
