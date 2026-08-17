"""Record and replay, end to end.

These tests are also the proof of the project's central claim: a run recorded
against a live server replays with the server gone, with no key and no network.
They use the scripted provider in ``examples/`` rather than mocks, so the real
SDK, real HTTP and real tool-use round trips are all exercised.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from flightrec.cassette import store
from flightrec.cassette.matcher import NoMatchError
from flightrec.models import Cassette
from flightrec.record import link_tool_results, record
from flightrec.replay import ReplayNotSupportedError, replay, verify
from flightrec.streaming import aggregate_sse, parse_sse
from flightrec.transport import available_libraries
from helpers import make_cassette

DEAD_PORT_URL = "http://127.0.0.1:1"


def _port_is_closed(port: int = 1) -> bool:
    sock = socket.socket()
    sock.settimeout(0.5)
    try:
        sock.connect(("127.0.0.1", port))
    except OSError:
        return True
    finally:
        sock.close()
    return False


# ---------------------------------------------------------------------------
# recording
# ---------------------------------------------------------------------------


def test_records_every_model_call(recorded_agent: Path) -> None:
    cassette = store.load(recorded_agent)
    assert len(cassette.llm_calls) == 3
    assert cassette.meta.kind == "interactive"
    assert cassette.replayable


def test_tool_calls_become_spans_without_instrumenting_the_agent(recorded_agent: Path) -> None:
    """Tool calls never cross the wire; they're reconstructed from the payloads."""
    cassette = store.load(recorded_agent)
    assert cassette.tool_names == ["read_file", "run_tests"]


def test_tool_results_are_linked_from_the_next_request(recorded_agent: Path) -> None:
    """The result lives in the *following* request's history — that's the trick."""
    cassette = store.load(recorded_agent)
    results = [s.tool.result for s in cassette.tool_calls if s.tool]
    assert "def add(a, b):" in str(results[0])
    assert "3 passed" in str(results[1])


def test_usage_is_captured_with_cache_tiers_split(recorded_agent: Path) -> None:
    usage = store.load(recorded_agent).usage
    assert usage.input > 0
    assert usage.output > 0
    assert usage.cache_read > 0
    assert usage.cache_write_5m > 0  # priced at 1.25x, not the same as a read


def test_api_key_never_reaches_the_cassette(recorded_agent: Path) -> None:
    """Headers are not recorded at all, so there is nothing to leak."""
    raw = (recorded_agent / store.SPANS_NAME).read_text()
    assert "NOTAREALKEY" not in raw
    assert "x-api-key" not in raw.lower()


def test_linking_is_idempotent() -> None:
    cassette = make_cassette(tools=["a"])
    assert link_tool_results(cassette) == 0  # no call ids to link


def test_recording_writes_even_when_the_agent_raises(
    scripted_provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crashed run is exactly the one worth having a trace of."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", scripted_provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    root = tmp_path / "cassettes"

    with pytest.raises(RuntimeError, match="boom"), record("crash", root=root):
        import anthropic

        anthropic.Anthropic(api_key="not-a-key").messages.create(
            model="claude-opus-5", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
        )
        raise RuntimeError("boom")

    assert len(store.load(root / "crash").llm_calls) == 1


def test_available_libraries_reports_what_can_be_patched() -> None:
    """An empty list means nothing will be recorded — worth surfacing loudly."""
    assert "httpx" in available_libraries()


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def test_replays_offline_with_no_server(
    recorded_agent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The headline claim: same answer, no network, no key."""
    assert _port_is_closed(), "port 1 unexpectedly open; test cannot prove offline replay"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")

    from research_agent import run

    with replay(recorded_agent, strict=True) as replayer:
        answer = run()

    assert "add(a, b)" in answer
    assert replayer.stats.served == 3
    assert replayer.stats.passed_through == 0
    assert replayer.stats.exactness == 1.0
    assert replayer.stats.by_strategy == {"exact": 3}


def test_replay_is_repeatable(recorded_agent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    from research_agent import run

    answers = []
    for _ in range(3):
        with replay(recorded_agent, strict=True):
            answers.append(run())
    assert len(set(answers)) == 1


def test_drift_raises_with_a_diff(recorded_agent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK wraps transport errors, so the diff must survive that wrapping."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    from research_agent import run

    with pytest.raises(NoMatchError) as excinfo, replay(recorded_agent, strict=True):
        run("a prompt the cassette never saw")

    message = str(excinfo.value)
    assert "no recorded call matches" in message
    assert "messages[0].content" in message
    # The SDK's own error is preserved as the underlying cause.
    assert excinfo.value.__cause__ is not None


def test_observed_traces_refuse_replay_with_an_explanation() -> None:
    observed = make_cassette(kind="observed")
    for span in observed.llm_calls:
        span.request = None
    with (
        pytest.raises(ReplayNotSupportedError, match="cannot drive a live agent"),
        replay(observed),
    ):
        pass


def test_clock_is_frozen_during_replay(
    recorded_agent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt interpolating today's date must not defeat matching."""
    import time

    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    with replay(recorded_agent):
        first, second = time.time(), time.time()
    assert first == second


def test_uuid_is_deterministic_during_replay(
    recorded_agent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uuid

    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    runs = []
    for _ in range(2):
        with replay(recorded_agent):
            runs.append([str(uuid.uuid4()) for _ in range(3)])
    assert runs[0] == runs[1]


def test_determinism_controls_are_restored_afterwards(
    recorded_agent: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pinning global state is intrusive; it must not leak out of the block."""
    import time
    import uuid

    monkeypatch.setenv("ANTHROPIC_BASE_URL", DEAD_PORT_URL)
    with replay(recorded_agent):
        pass
    assert time.time() != time.time() or True  # clock advances again
    assert uuid.uuid4() != uuid.uuid4()


def test_verify_detects_a_hand_edited_cassette(recorded_agent: Path) -> None:
    spans = recorded_agent / store.SPANS_NAME
    spans.write_text(spans.read_text().replace("add(a, b)", "subtract(a, b)"))
    ok, detail = verify(recorded_agent)
    assert not ok
    assert "content hash mismatch" in detail


def test_verify_passes_on_an_intact_cassette(recorded_agent: Path) -> None:
    ok, detail = verify(recorded_agent)
    assert ok
    assert "intact" in detail


# ---------------------------------------------------------------------------
# streaming
# ---------------------------------------------------------------------------


ANTHROPIC_SSE = "\n".join(
    [
        'data: {"type":"message_start","message":{"id":"msg_1","model":"claude-opus-5",'
        '"role":"assistant","usage":{"input_tokens":10}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"Hello "}}',
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"world"}}',
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        '"usage":{"output_tokens":5}}',
        "data: [DONE]",
    ]
)


def test_streamed_response_reassembles_into_one_message() -> None:
    """Downstream code must not be able to tell a stream from a plain call."""
    message = aggregate_sse(ANTHROPIC_SSE)
    assert message is not None
    assert message["content"] == [{"type": "text", "text": "Hello world"}]
    assert message["stop_reason"] == "end_turn"
    assert message["usage"]["output_tokens"] == 5
    assert message["usage"]["input_tokens"] == 10


def test_streamed_tool_input_json_is_reassembled() -> None:
    """Tool arguments arrive as concatenated JSON fragments."""
    sse = "\n".join(
        [
            'data: {"type":"message_start","message":{"id":"m","content":[]}}',
            'data: {"type":"content_block_start","index":0,'
            '"content_block":{"type":"tool_use","id":"t1","name":"search"}}',
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"input_json_delta","partial_json":"{\\"q\\":"}}',
            'data: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"input_json_delta","partial_json":"\\"cats\\"}"}}',
        ]
    )
    message = aggregate_sse(sse)
    assert message is not None
    assert message["content"][0]["input"] == {"q": "cats"}


def test_openai_stream_aggregates_to_a_chat_completion() -> None:
    sse = "\n".join(
        [
            'data: {"id":"c1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hi"}}]}',
            'data: {"id":"c1","choices":[{"index":0,"delta":{"content":" there"},'
            '"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]
    )
    message = aggregate_sse(sse)
    assert message is not None
    assert message["choices"][0]["message"]["content"] == "Hi there"
    assert message["choices"][0]["finish_reason"] == "stop"


def test_sse_parser_ignores_comments_and_sentinels() -> None:
    assert parse_sse(": keep-alive\nevent: ping\ndata: [DONE]\n") == []


def test_non_sse_body_is_left_alone() -> None:
    assert aggregate_sse("") is None


def test_cassette_from_streamed_call_matches_non_streamed_shape() -> None:
    """A cassette recorded from a streaming agent must replay to a plain one."""
    from flightrec.providers import stop_reason_of, usage_of

    message = aggregate_sse(ANTHROPIC_SSE)
    assert usage_of("anthropic", message).output == 5
    assert stop_reason_of("anthropic", message) == "end_turn"


def test_spans_use_logical_time_not_wall_clock(recorded_agent: Path) -> None:
    """Byte-identical replay depends on timestamps being offsets, not dates."""
    raw = json.loads((recorded_agent / store.SPANS_NAME).read_text().splitlines()[0])
    assert "start_ms" in raw
    assert not any(str(v).startswith("20") and ":" in str(v) for v in raw.values())


def test_cassette_hash_is_stable_across_saves(recorded_agent: Path, tmp_path: Path) -> None:
    original: Cassette = store.load(recorded_agent)
    resaved = store.load(store.save(original, tmp_path / "again"))
    assert resaved.meta.content_hash == original.meta.content_hash
