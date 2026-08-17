"""Token pricing.

Cost is computed from recorded usage, so it is exact rather than estimated --
and it is free to compute, which matters because it makes cost a first-class
regression metric instead of something you discover on the invoice.

Three details that most cost calculators get wrong:

1. **Cache tiers differ by an order of magnitude.** A cache read is 0.1x the
   input rate; a 1-hour cache write is 2x it. Collapsing cached and uncached
   input into one number produces an answer that can be off by 20x on a
   cache-heavy agent -- which is exactly what a long agent loop is.
2. **Output is priced separately and much higher** (5x input on every current
   model), so a "total tokens" metric hides the thing you actually pay for.
3. **Introductory pricing has an end date.** Rates are resolved against the
   date the run was *recorded*, not today, so re-costing an old cassette does
   not silently reprice history.

Unknown models cost 0.0 and are reported by name rather than guessed at -- an
invented rate is worse than an absent one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from flightrec.models import TokenUsage

#: Cache-tier multipliers applied to a model's base *input* rate.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_5M_MULTIPLIER = 1.25
CACHE_WRITE_1H_MULTIPLIER = 2.0


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD per million tokens."""

    input: float
    output: float
    #: Promotional rates, applied when the run predates ``intro_until``.
    intro_input: float | None = None
    intro_output: float | None = None
    intro_until: date | None = None

    def rates(self, on: date | None = None) -> tuple[float, float]:
        if self.intro_until is None or self.intro_input is None:
            return self.input, self.output
        if on is not None and on > self.intro_until:
            return self.input, self.output
        return self.intro_input, self.intro_output or self.output


#: Per-million-token USD rates. Anthropic first-party API rates; Bedrock and
#: Vertex are partner-operated and priced separately, so a cassette recorded
#: against those endpoints is deliberately treated as an unknown model rather
#: than silently costed at first-party rates.
PRICES: dict[str, ModelPrice] = {
    # Anthropic
    "claude-fable-5": ModelPrice(input=10.00, output=50.00),
    "claude-mythos-5": ModelPrice(input=10.00, output=50.00),
    "claude-opus-5": ModelPrice(input=5.00, output=25.00),
    "claude-opus-4-8": ModelPrice(input=5.00, output=25.00),
    "claude-opus-4-7": ModelPrice(input=5.00, output=25.00),
    "claude-opus-4-6": ModelPrice(input=5.00, output=25.00),
    "claude-opus-4-5": ModelPrice(input=5.00, output=25.00),
    "claude-sonnet-5": ModelPrice(
        input=3.00,
        output=15.00,
        intro_input=2.00,
        intro_output=10.00,
        intro_until=date(2026, 8, 31),
    ),
    "claude-sonnet-4-6": ModelPrice(input=3.00, output=15.00),
    "claude-sonnet-4-5": ModelPrice(input=3.00, output=15.00),
    "claude-haiku-4-5": ModelPrice(input=1.00, output=5.00),
}

#: Prefix rules for dated snapshots (`claude-opus-4-5-20251101`) and provider
#: prefixes (`anthropic.claude-opus-5` on Bedrock). Longest prefix wins.
_ALIAS_PREFIXES = ("anthropic.", "us.anthropic.", "eu.anthropic.")


def resolve(model: str | None) -> tuple[str, ModelPrice] | None:
    """Map a model id to its price entry, or None if we genuinely don't know."""
    if not model:
        return None
    candidate = model.strip()
    for prefix in _ALIAS_PREFIXES:
        candidate = candidate.removeprefix(prefix)

    if candidate in PRICES:
        return candidate, PRICES[candidate]

    # Dated snapshot: `claude-opus-4-5-20251101` -> `claude-opus-4-5`.
    matches = [key for key in PRICES if candidate.startswith(key)]
    if matches:
        best = max(matches, key=len)
        return best, PRICES[best]
    return None


def cost_usd(usage: TokenUsage, model: str | None, on: date | None = None) -> float:
    """Cost of one call's usage, with each cache tier priced at its own rate."""
    entry = resolve(model)
    if entry is None:
        return 0.0
    _, price = entry
    input_rate, output_rate = price.rates(on)

    per_token_in = input_rate / 1_000_000
    per_token_out = output_rate / 1_000_000

    return (
        usage.input * per_token_in
        + usage.cache_read * per_token_in * CACHE_READ_MULTIPLIER
        + usage.cache_write_5m * per_token_in * CACHE_WRITE_5M_MULTIPLIER
        + usage.cache_write_1h * per_token_in * CACHE_WRITE_1H_MULTIPLIER
        + usage.output * per_token_out
    )


def is_known(model: str | None) -> bool:
    return resolve(model) is not None


def unknown_models(models: list[str]) -> list[str]:
    """Models we have no rate for -- surfaced so a $0 line is never mistaken for free."""
    return sorted({m for m in models if not is_known(m)})


def format_usd(amount: float) -> str:
    """Format a cost without rounding small amounts away to `$0.00`."""
    if amount == 0:
        return "$0"
    if amount < 0.01:
        return f"${amount:.5f}".rstrip("0").rstrip(".")
    if amount < 1:
        return f"${amount:.4f}".rstrip("0").rstrip(".")
    return f"${amount:,.2f}"
