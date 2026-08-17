"""Cassette format, integrity, redaction and matching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flightrec.cassette import store
from flightrec.cassette.matcher import Matcher, NoMatchError, diff_payloads, fingerprint, normalize
from flightrec.cassette.redact import PLACEHOLDER, Redactor, scan
from flightrec.models import Cassette, Span, TokenUsage
from helpers import make_cassette, make_span

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_token_usage_adds_componentwise() -> None:
    a = TokenUsage(input=10, output=2, cache_read=5)
    b = TokenUsage(input=1, output=3, cache_write_1h=7)
    total = a + b
    assert (total.input, total.output, total.cache_read, total.cache_write_1h) == (11, 5, 5, 7)


def test_billable_input_counts_every_input_side_tier(usage: TokenUsage) -> None:
    """Output is priced separately, so it must not leak into the input total."""
    assert usage.billable_input == 1000 + 5000 + 400 + 100
    assert usage.total == usage.billable_input + usage.output


def test_span_survives_a_round_trip() -> None:
    span = make_span(3, usage=TokenUsage(input=5, cache_write_1h=9), stop_reason="tool_use")
    restored = Span.from_dict(json.loads(json.dumps(span.to_dict())))
    assert restored == span


def test_span_dict_omits_empty_fields() -> None:
    """Cassettes are diffed in review; absent keys keep the noise down."""
    payload = make_span(1, usage=TokenUsage()).to_dict()
    assert "usage" not in payload
    assert "tool" not in payload
    assert "outcome" not in payload  # ok is the default


def test_final_text_is_the_last_assistant_answer() -> None:
    assert make_cassette(turns=3).final_text == "answer 2"


def test_content_hash_ignores_key_order() -> None:
    a = make_cassette()
    b = make_cassette()
    b.spans[0].request = dict(reversed(list(b.spans[0].request.items())))  # type: ignore[union-attr]
    assert a.compute_hash() == b.compute_hash()


def test_content_hash_changes_with_content() -> None:
    a = make_cassette()
    b = make_cassette()
    b.spans[0].response = {"content": [{"type": "text", "text": "different"}]}
    assert a.compute_hash() != b.compute_hash()


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------


def test_save_and_load_round_trip(cassette: Cassette, tmp_path: Path) -> None:
    path = store.save(cassette, tmp_path)
    loaded = store.load(path)
    assert [s.to_dict() for s in loaded.spans] == [s.to_dict() for s in cassette.spans]
    assert loaded.meta.name == cassette.meta.name


def test_saving_is_byte_stable(cassette: Cassette, tmp_path: Path) -> None:
    """Two saves of the same content produce identical files, so git diffs stay clean."""
    first = (store.save(cassette, tmp_path / "a") / store.SPANS_NAME).read_bytes()
    second = (store.save(cassette, tmp_path / "b") / store.SPANS_NAME).read_bytes()
    assert first == second


def test_spans_file_is_one_line_per_span(saved: Path) -> None:
    lines = (saved / store.SPANS_NAME).read_text().strip().splitlines()
    assert len(lines) == 4  # 2 llm + 2 tool
    assert all(json.loads(line)["id"] for line in lines)


def test_editing_a_cassette_is_detected(saved: Path) -> None:
    spans = saved / store.SPANS_NAME
    spans.write_text(spans.read_text().replace("answer 0", "tampered"))
    with pytest.raises(store.IntegrityError, match="does not match manifest hash"):
        store.load(saved)


def test_integrity_check_can_be_waived(saved: Path) -> None:
    spans = saved / store.SPANS_NAME
    spans.write_text(spans.read_text().replace("answer 0", "hand-scrubbed"))
    assert store.load(saved, verify=False).spans


def test_missing_cassette_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(store.CassetteError, match="no cassette at"):
        store.load(tmp_path / "nope")


def test_discover_finds_only_real_cassettes(cassette: Cassette, tmp_path: Path) -> None:
    store.save(cassette, tmp_path)
    (tmp_path / "not-a-cassette").mkdir()
    assert [p.name for p in store.discover(tmp_path)] == ["sample"]


# ---------------------------------------------------------------------------
# redaction
# ---------------------------------------------------------------------------


def test_auth_headers_are_redacted_by_key() -> None:
    """Key-based redaction catches secret formats we have never seen."""
    redactor = Redactor()
    out = redactor.scrub({"headers": {"x-api-key": "whatever-shape-this-is", "accept": "json"}})
    assert out["headers"]["x-api-key"] == PLACEHOLDER
    assert out["headers"]["accept"] == "json"
    assert redactor.count == 1


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA",
        "sk-proj-BBBBBBBBBBBBBBBBBBBBBBBBBB",
        "ghp_CCCCCCCCCCCCCCCCCCCCCCCC",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-1111111111-abcdefghij",
        "AIza" + "b" * 35,  # real Google keys are AIza + exactly 35 chars
    ],
)
def test_credentials_are_redacted_by_shape(secret: str) -> None:
    """Value-based redaction catches a key pasted into a prompt."""
    redactor = Redactor()
    out = redactor.scrub({"messages": [{"content": f"my key is {secret} please use it"}]})
    assert secret not in json.dumps(out)
    assert PLACEHOLDER in out["messages"][0]["content"]


def test_redaction_does_not_mutate_the_input() -> None:
    original = {"headers": {"authorization": "Bearer abcdefghijklmnopqrstuvwxyz"}}
    Redactor().scrub(original)
    assert original["headers"]["authorization"].startswith("Bearer abc")


def test_similar_key_names_are_not_scrubbed() -> None:
    """`key_metrics` is not a secret; whole-key matching keeps it."""
    out = Redactor().scrub({"key_metrics": "fine", "apikey": "sekrit"})
    assert out["key_metrics"] == "fine"
    assert out["apikey"] == PLACEHOLDER


def test_redaction_can_be_disabled() -> None:
    payload = {"x-api-key": "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA"}
    assert Redactor(enabled=False).scrub(payload) == payload


def test_scan_reports_without_modifying() -> None:
    findings = scan({"messages": [{"content": "ghp_DDDDDDDDDDDDDDDDDDDDDDDD"}]})
    assert any("github" in f for f in findings)
    assert scan({"messages": [{"content": "nothing to see"}]}) == []


def test_scan_is_clean_after_redaction() -> None:
    scrubbed = Redactor().scrub({"headers": {"authorization": "Bearer " + "z" * 40}})
    assert scan(scrubbed) == []


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------


def test_exact_match_is_preferred() -> None:
    cassette = make_cassette(turns=2)
    matcher = Matcher(cassette)
    span = matcher.match(cassette.spans[1].request or {})
    assert span.id == cassette.spans[1].id
    assert matcher.matched_by[span.id] == "exact"


def test_each_recorded_call_is_consumed_once() -> None:
    """A loop calling the model twice must get two different responses."""
    cassette = make_cassette(turns=2)
    matcher = Matcher(cassette)
    first = matcher.match(cassette.spans[0].request or {})
    second = matcher.match(cassette.spans[0].request or {})  # identical request
    assert first.id != second.id
    assert matcher.matched_by[second.id] == "sequence"


def test_volatile_fields_do_not_defeat_a_match() -> None:
    cassette = make_cassette(turns=1)
    request = dict(cassette.spans[0].request or {})
    request["metadata"] = {"user_id": "changes-every-run"}
    matcher = Matcher(cassette, allow_sequence=False)
    assert matcher.match(request).id == cassette.spans[0].id
    assert matcher.matched_by[cassette.spans[0].id] == "normalized"


def test_strict_mode_refuses_to_guess() -> None:
    matcher = Matcher(make_cassette(turns=1), allow_sequence=False)
    with pytest.raises(NoMatchError) as excinfo:
        matcher.match({"model": "claude-opus-5", "messages": [{"role": "user", "content": "new"}]})
    assert "no recorded call matches" in str(excinfo.value)


def test_failure_explains_what_changed() -> None:
    """The diff is the product here: it says *why*, not just 'no match'."""
    matcher = Matcher(make_cassette(turns=1), allow_sequence=False)
    with pytest.raises(NoMatchError) as excinfo:
        matcher.match({"model": "claude-opus-5", "messages": [{"role": "user", "content": "new"}]})
    rendered = str(excinfo.value)
    assert "messages[0].content" in rendered
    assert "turn 0" in rendered and "new" in rendered


def test_running_out_of_recorded_calls_says_so() -> None:
    cassette = make_cassette(turns=1)
    matcher = Matcher(cassette, allow_sequence=False)
    matcher.match(cassette.spans[0].request or {})
    with pytest.raises(NoMatchError, match="more model calls than the cassette recorded"):
        matcher.match(cassette.spans[0].request or {})


def test_fingerprint_ignores_key_order() -> None:
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})


def test_normalize_drops_declared_paths() -> None:
    out = normalize({"model": "m", "stream": True, "metadata": {"user_id": "u"}})
    assert out == {"model": "m"}


def test_diff_reports_paths_not_blobs() -> None:
    diff = diff_payloads({"a": {"b": 1}, "c": [1, 2]}, {"a": {"b": 2}, "c": [1, 2, 3]})
    assert any(line.startswith("a.b:") for line in diff)
    assert any("length 2 → 3" in line for line in diff)


def test_diff_flags_added_and_missing_keys() -> None:
    diff = diff_payloads({"kept": 1, "gone": 2}, {"kept": 1, "added": 3})
    assert any("gone: missing in live request" in line for line in diff)
    assert any("added: unexpected in live request" in line for line in diff)
