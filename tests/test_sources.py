"""Claude Code trace ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

from flightrec.models import Outcome
from flightrec.replay import ReplayNotSupportedError, replay
from flightrec.sources import claude_code

FIXTURE = Path(__file__).parent / "fixtures" / "claude_code_session.jsonl"


@pytest.fixture
def session():
    return claude_code.load_file(FIXTURE, name="session")


def test_turns_and_tools_are_extracted(session) -> None:
    assert len(session.llm_calls) == 4
    assert session.tool_names == ["Read", "Bash"]


def test_metadata_comes_from_the_init_event(session) -> None:
    assert session.meta.model == "claude-opus-5"
    assert session.meta.agent == "claude-code"
    assert session.meta.labels["claude_code_version"] == "2.1.233"
    assert session.meta.wall_duration_ms == 4310


def test_cache_tiers_are_split_from_the_trace(session) -> None:
    """The 1-hour tier is 2x input; folding it into reads would misprice by 20x."""
    usage = session.usage
    assert usage.cache_write_1h == 5975
    assert usage.cache_write_5m == 0
    assert usage.cache_read == 8113 + 8113 + 14088 + 14200


def test_tool_results_are_attached_to_their_call(session) -> None:
    read, bash = session.tool_calls
    assert "def add(a,b)" in str(read.tool.result)
    assert bash.tool.is_error
    assert bash.outcome is Outcome.ERROR


def test_reported_cost_is_kept_separate_from_computed_cost(session) -> None:
    """Claude Code is subscription-billed; mixing it with API rates would mislead."""
    from flightrec.evals.assertions import total_cost

    assert session.meta.labels["reported_cost_usd"] == "0.076936"
    assert total_cost(session) != float(session.meta.labels["reported_cost_usd"])


def test_a_trace_is_observed_not_replayable(session) -> None:
    assert session.meta.kind == "observed"
    assert not session.replayable
    with pytest.raises(ReplayNotSupportedError, match="cannot drive a live agent"), replay(session):
        pass


def test_traces_can_still_be_asserted_on(session) -> None:
    """Not replayable does not mean not testable — that's the point of the split."""
    from flightrec.evals.assertions import run_all

    results = run_all(session, [{"tool_used": {"name": "Read"}}, {"contains": {"text": "add"}}])
    assert all(r.passed for r in results)


def test_final_answer_is_the_last_assistant_text(session) -> None:
    assert session.final_text.startswith("`calc.py` defines")


def test_secrets_in_tool_arguments_are_redacted() -> None:
    stream = [
        '{"type":"assistant","message":{"model":"claude-opus-5","content":['
        '{"type":"tool_use","id":"t1","name":"Bash",'
        '"input":{"command":"curl -H \'x: sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA\'"}}]}}'
    ]
    cassette = claude_code.parse_stream(stream, name="leaky")
    assert "sk-ant-api03" not in str(cassette.tool_calls[0].tool.arguments)
    assert cassette.meta.redactions > 0


def test_huge_tool_results_are_truncated() -> None:
    """Cassettes are committed; a whole file dump does not belong in git."""
    import json

    stream = [
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "model": "claude-opus-5",
                    "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "x" * 20_000}
                    ]
                },
            }
        ),
    ]
    cassette = claude_code.parse_stream(stream, name="big")
    result = str(cassette.tool_calls[0].tool.result)
    assert "truncated" in result
    assert len(result) < 20_000


def test_malformed_lines_are_skipped_not_fatal() -> None:
    cassette = claude_code.parse_stream(
        ["not json", "", '{"type":"system","subtype":"init","model":"claude-opus-5"}'],
        name="messy",
    )
    assert cassette.meta.model == "claude-opus-5"
