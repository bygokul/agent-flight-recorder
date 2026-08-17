"""Shared fixtures.

Every fixture here builds cassettes in memory or against the scripted provider
in ``examples/fake_provider.py``. Nothing in this suite touches a real network
or needs a key — which is the same guarantee the tool makes to its users, so
the test suite is also the proof of the claim.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from flightrec.models import Cassette, Outcome, TokenUsage
from helpers import make_cassette

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES))


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the render width so CLI assertions don't depend on the terminal.

    Rich wraps to the detected width, so a phrase like "not found" splits across
    a line break on a narrow CI terminal and a substring assertion fails there
    but passes locally. Pinning the width removes that whole class of flake.
    """
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("TERM", "dumb")


@pytest.fixture
def usage() -> TokenUsage:
    return TokenUsage(
        input=1000, output=200, cache_read=5000, cache_write_5m=400, cache_write_1h=100
    )


@pytest.fixture
def cassette() -> Cassette:
    return make_cassette(tools=["read_file", "run_tests"])


@pytest.fixture
def saved(cassette: Cassette, tmp_path: Path) -> Path:
    from flightrec.cassette import store

    return store.save(cassette, tmp_path / "cassettes")


@pytest.fixture
def scripted_provider() -> Iterator[str]:
    """The scripted Anthropic-shaped server; yields its base URL."""
    from fake_provider import serve

    with serve() as url:
        yield url


@pytest.fixture
def recorded_agent(scripted_provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Record the example agent against the scripted provider."""
    from flightrec.cassette import store
    from flightrec.record import record

    monkeypatch.setenv("ANTHROPIC_BASE_URL", scripted_provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-NOTAREALKEY0000000000000")

    from research_agent import run

    root = tmp_path / "cassettes"
    with record("research", root=root) as cassette:
        run()
    return store.save(cassette, root)


ERROR_OUTCOME = Outcome.ERROR
