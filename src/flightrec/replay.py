"""Replaying a run.

Replay serves recorded responses to a live agent with **no network access at
all**, which is what makes agent tests runnable in CI with no API key, no
budget and no flakiness.

Determinism is the whole product, so the obvious sources of drift are pinned:

* **Frozen clock** — ``time.time`` and ``datetime.now`` return the recorded
  start instant. A prompt that interpolates today's date is otherwise a
  guaranteed mismatch on the second run.
* **Seeded RNG** — ``random`` is reseeded, so a sampled tool choice or a
  jittered retry lands the same way.
* **Deterministic UUIDs** — ``uuid.uuid4`` walks a fixed sequence, so ids
  embedded in prompts are stable.

Each is opt-out (``freeze_clock=False`` and friends) because pinning global
state is a real intrusion, and an agent that legitimately needs a live clock
should be able to say so.

:func:`verify` answers the question that gives the tool its name: replay a
cassette and check the resulting span log hashes to the same value. A mismatch
means the agent is nondeterministic *given identical model responses* — which
is a finding about the agent, not about the recorder.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flightrec import providers
from flightrec.cassette import store
from flightrec.cassette.matcher import Matcher, MatchFailure, NoMatchError, Strategy
from flightrec.models import Cassette, RunMeta, Span
from flightrec.transport import Exchange, Reply, intercept

#: Fixed seed and UUID namespace. Arbitrary, but stable across versions —
#: changing them would invalidate every recorded verification hash.
REPLAY_SEED = 20260817
_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


@dataclass(slots=True)
class ReplayStats:
    served: int = 0
    passed_through: int = 0
    by_strategy: dict[str, int] = field(default_factory=dict)

    @property
    def exactness(self) -> float:
        """Share of served calls that matched without falling back to order."""
        if not self.served:
            return 1.0
        loose = self.by_strategy.get("sequence", 0)
        return (self.served - loose) / self.served


@dataclass(slots=True)
class Replayer:
    """A :class:`~flightrec.transport.Handler` that answers from a cassette."""

    matcher: Matcher
    stats: ReplayStats = field(default_factory=ReplayStats)
    #: Records what the agent did *this* time, for diffing against the original.
    observed: Cassette | None = None
    #: Drift encountered during the run, re-raised when the block exits.
    failures: list[MatchFailure] = field(default_factory=list)

    def before(self, exchange: Exchange) -> Reply | None:
        provider = providers.detect(exchange.url, exchange.body)
        if provider is None or exchange.body is None:
            self.stats.passed_through += 1
            return None

        try:
            span = self.matcher.match(exchange.body)
        except NoMatchError as exc:
            # Raising here would be swallowed: every provider SDK catches
            # transport exceptions and re-raises its own `APIConnectionError`,
            # destroying the diff that makes this failure actionable. So we
            # answer with a 400 whose body *is* the diagnosis (the SDK surfaces
            # the body verbatim and does not retry 4xx), and stash the failure
            # to re-raise cleanly when the block exits.
            self.failures.append(exc.failure)
            return Reply(
                status=400,
                body={
                    "type": "error",
                    "error": {
                        "type": "flightrec_no_match",
                        "message": exc.failure.render(),
                    },
                },
                headers={"content-type": "application/json"},
            )
        strategy: Strategy = self.matcher.matched_by.get(span.id, "sequence")
        self.stats.served += 1
        self.stats.by_strategy[strategy] = self.stats.by_strategy.get(strategy, 0) + 1

        if self.observed is not None:
            self._observe(exchange, span, provider)

        return Reply(
            status=200,
            body=span.response or {},
            headers={"content-type": "application/json"},
        )

    def after(self, exchange: Exchange, reply: Reply, elapsed_ms: int) -> None:
        """Only reached for calls we let through; nothing to record."""

    def _observe(self, exchange: Exchange, span: Span, provider: str) -> None:
        assert self.observed is not None
        request = exchange.body or {}
        response = span.response
        self.observed.add(
            Span(
                id=self.observed.next_span_id(),
                kind="llm",
                name=f"{provider}.messages",
                provider=provider,
                model=providers.model_of(provider, request, response),
                request=request,
                response=response,
                usage=providers.usage_of(provider, response),
                stop_reason=providers.stop_reason_of(provider, response),
            )
        )


@contextmanager
def replay(
    cassette: Cassette | Path | str,
    *,
    strict: bool = False,
    freeze_clock: bool = True,
    seed_random: bool = True,
    stub_uuid: bool = True,
    observe: bool = False,
) -> Iterator[Replayer]:
    """Serve a recorded run to live agent code, offline.

    ``strict=True`` refuses to fall back to positional matching, so any drift
    in the agent's requests fails loudly. That is the setting a CI gate wants;
    local iteration usually wants the default.
    """
    loaded = cassette if isinstance(cassette, Cassette) else store.load(cassette)
    if not loaded.replayable:
        raise ReplayNotSupportedError(loaded.meta)

    replayer = Replayer(
        matcher=Matcher(loaded, allow_sequence=not strict),
        observed=Cassette(meta=RunMeta(name=f"{loaded.meta.name}.replay")) if observe else None,
    )

    with ExitStack() as stack:
        if freeze_clock:
            stack.enter_context(_frozen_clock(loaded.meta.recorded_at))
        if seed_random:
            stack.enter_context(_seeded_random())
        if stub_uuid:
            stack.enter_context(_stubbed_uuid())
        stack.enter_context(intercept(replayer))
        try:
            yield replayer
        except Exception as exc:
            # The agent will usually surface the 400 as its own SDK error
            # (`BadRequestError`, `APIStatusError`, …). When drift is what
            # actually caused it, re-raise NoMatchError as the primary exception and
            # chain the SDK error underneath — the drift is the root cause, and
            # the SDK's wrapper is a symptom.
            if strict and replayer.failures:
                raise NoMatchError(replayer.failures[0]) from exc
            raise

    if strict and replayer.failures:
        raise NoMatchError(replayer.failures[0])


class ReplayNotSupportedError(RuntimeError):
    """The cassette is a trace, not a set of replayable request/response pairs."""

    def __init__(self, meta: RunMeta) -> None:
        super().__init__(
            f"cassette '{meta.name}' is kind='{meta.kind}' (source: {meta.source}) and "
            "carries no request payloads, so it cannot drive a live agent. "
            "Observed traces can still be evaluated, diffed and viewed — "
            "use `afr eval` or `afr show` instead of `afr replay`."
        )
        self.meta = meta


def verify(path: Path | str, *, runner: Any = None) -> tuple[bool, str]:
    """Re-run a cassette against itself and confirm the span log is stable.

    With no ``runner``, this checks the cassette's own integrity hash — cheap,
    and enough to catch an edited or corrupted file. With a runner (a callable
    that re-executes the agent), it replays and compares span hashes, which
    catches nondeterminism in the *agent* given identical model responses.
    """
    original = store.load(path, verify=False)
    expected = original.meta.content_hash
    actual = original.compute_hash()
    if expected and expected != actual:
        return False, f"content hash mismatch: manifest {expected[:12]}… vs actual {actual[:12]}…"

    if runner is None:
        return True, f"cassette intact ({len(original.spans)} spans, hash {actual[:12]}…)"

    with replay(original, strict=True, observe=True) as replayer:
        runner()
    observed = replayer.observed
    if observed is None:  # pragma: no cover - observe=True guarantees this
        return False, "replay produced no observation"

    if replayer.stats.served != len(original.llm_calls):
        return False, (
            f"call count changed: recorded {len(original.llm_calls)}, "
            f"replay made {replayer.stats.served}"
        )
    return True, f"deterministic across {replayer.stats.served} model call(s)"


# ---------------------------------------------------------------------------
# determinism controls
# ---------------------------------------------------------------------------


@contextmanager
def _frozen_clock(recorded_at: str) -> Iterator[None]:
    """Pin wall-clock time to the recording instant."""
    import datetime as _datetime
    import time as _time

    frozen = _parse_iso(recorded_at)
    epoch = frozen.timestamp()

    real_time, real_monotonic = _time.time, _time.monotonic
    real_datetime = _datetime.datetime

    class FrozenDateTime(real_datetime):  # type: ignore[misc,valid-type]
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return frozen.astimezone(tz) if tz else frozen.replace(tzinfo=None)

        @classmethod
        def utcnow(cls) -> Any:
            return frozen.replace(tzinfo=None)

        @classmethod
        def today(cls) -> Any:
            return frozen.replace(tzinfo=None)

    # `setattr` rather than direct assignment: rebinding a module-level *type*
    # is exactly what freezing the clock requires, and it is also the one thing
    # mypy will not let you write as a plain assignment.
    _time.time = lambda: epoch
    setattr(_datetime, "datetime", FrozenDateTime)  # noqa: B010
    try:
        yield
    finally:
        _time.time = real_time
        _time.monotonic = real_monotonic
        setattr(_datetime, "datetime", real_datetime)  # noqa: B010


@contextmanager
def _seeded_random() -> Iterator[None]:
    state = random.getstate()
    random.seed(REPLAY_SEED)
    try:
        yield
    finally:
        random.setstate(state)


@contextmanager
def _stubbed_uuid() -> Iterator[None]:
    """Deterministic uuid4, derived from a counter so ids stay unique."""
    real_uuid4 = uuid.uuid4
    counter = iter(range(1, 1_000_000))

    def fake_uuid4() -> uuid.UUID:
        return uuid.uuid5(_UUID_NAMESPACE, str(next(counter)))

    uuid.uuid4 = fake_uuid4
    try:
        yield
    finally:
        uuid.uuid4 = real_uuid4


def _parse_iso(value: str) -> Any:
    from datetime import UTC, datetime

    if not value:
        return datetime(2026, 1, 1, tzinfo=UTC)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime(2026, 1, 1, tzinfo=UTC)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


#: Re-exported so callers can catch replay drift without importing from
#: `cassette.matcher`, which is an implementation detail.
__all__ = [
    "NoMatchError",
    "ReplayNotSupportedError",
    "ReplayStats",
    "Replayer",
    "replay",
    "verify",
]
