"""Terminal rendering.

The scorecard has to answer two questions at a glance — *did it pass* and
*what changed* — so failures and regressions are printed with their detail
inline rather than as a summary line the reader has to go decode elsewhere.
"""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from flightrec import pricing
from flightrec.evals.baseline import Comparison, Verdict
from flightrec.evals.runner import Scorecard
from flightrec.models import Cassette

_VERDICT_STYLE = {
    Verdict.IMPROVED: ("green", "▼"),
    Verdict.REGRESSED: ("red", "▲"),
    Verdict.OVER_BUDGET: ("red", "✗"),
    Verdict.NOISE: ("yellow", "~"),
    Verdict.UNCHANGED: ("dim", "="),
    Verdict.NEW: ("cyan", "+"),
}


def scorecard(card: Scorecard, console: Console) -> None:
    """Print a full scorecard: cases, failures, then the regression table."""
    table = Table("case", "checks", "tools", "cost", "tokens", box=None, pad_edge=False)
    for result in card.results:
        if result.error:
            table.add_row(result.case.name, "[red]load failed[/red]", "—", "—", "—")
            continue
        passed = sum(1 for c in result.checks if c.passed)
        mark = "[green]✓[/green]" if result.passed else "[red]✗[/red]"
        table.add_row(
            result.case.name,
            f"{mark} {passed}/{len(result.checks)}",
            str(int(result.metrics.get("tool_calls", 0))),
            pricing.format_usd(result.metrics.get("cost_usd", 0.0)),
            f"{int(result.metrics.get('total_tokens', 0)):,}",
        )
    console.print(table)

    for result in card.failed:
        console.print(f"\n[red]✗ {result.case.name}[/red]")
        if result.error:
            console.print(f"  {result.error}")
        for check in result.failures:
            console.print(f"  [red]✗[/red] {check.name}: {check.detail}")
    for result in card.results:
        for check in result.warnings:
            console.print(f"  [yellow]![/yellow] {result.case.name} · {check.name}: {check.detail}")

    if card.comparisons:
        console.print()
        regressions(card, console)

    console.print()
    console.print(_verdict_line(card))


def regressions(card: Scorecard, console: Console) -> None:
    """The metric table, ordered so the things that fail the build come first."""
    interesting = [c for c in card.comparisons if c.verdict is not Verdict.UNCHANGED]
    if not interesting:
        console.print("[dim]metrics: no change against baseline[/dim]")
        return

    table = Table("", "case", "metric", "change", box=None, pad_edge=False)
    order = {
        Verdict.OVER_BUDGET: 0,
        Verdict.REGRESSED: 1,
        Verdict.NOISE: 2,
        Verdict.NEW: 3,
        Verdict.IMPROVED: 4,
        Verdict.UNCHANGED: 5,
    }
    for comparison in sorted(interesting, key=lambda c: (order[c.verdict], c.case, c.metric)):
        style, glyph = _VERDICT_STYLE[comparison.verdict]
        table.add_row(
            f"[{style}]{glyph}[/{style}]",
            comparison.case,
            comparison.metric,
            f"[{style}]{comparison.detail}[/{style}]",
        )
    console.print(table)

    if not card.has_baseline:
        console.print(
            "[dim]no baseline committed — only absolute budgets were enforced. "
            "Run `afr baseline` to record one.[/dim]"
        )


def _verdict_line(card: Scorecard) -> str:
    if card.ok:
        extra = f", {len(card.improvements)} improved" if card.improvements else ""
        return f"[green]PASS[/green] {card.passed}/{card.total} cases{extra}"
    parts = []
    if not card.assertions_ok:
        parts.append(f"{len(card.failed)} case(s) failed")
    if not card.metrics_ok:
        parts.append(f"{len(card.regressions)} metric regression(s)")
    return "[red]FAIL[/red] " + ", ".join(parts)


def cassette_summary(cassette: Cassette, console: Console) -> None:
    """One cassette at a glance."""
    meta = cassette.meta
    usage = cassette.usage
    cost = sum(pricing.cost_usd(s.usage, s.model) for s in cassette.spans)

    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_row("name", meta.name)
    table.add_row("kind", f"{meta.kind} (source: {meta.source})")
    table.add_row("recorded", meta.recorded_at or "—")
    table.add_row("model", meta.model or "—")
    table.add_row(
        "spans",
        f"{len(cassette.spans)} · {len(cassette.llm_calls)} model, {len(cassette.tool_calls)} tool",
    )
    if names := cassette.tool_names:
        table.add_row("tools", " → ".join(names[:8]) + (" …" if len(names) > 8 else ""))
    table.add_row(
        "tokens",
        f"in {usage.billable_input:,} · out {usage.output:,} · cached {usage.cache_read:,}",
    )
    table.add_row("cost", pricing.format_usd(cost) + _unpriced_note(cassette))
    table.add_row("replayable", "yes" if cassette.replayable else "no (observed trace)")
    if meta.redactions:
        table.add_row("redactions", str(meta.redactions))
    console.print(table)


def _unpriced_note(cassette: Cassette) -> str:
    unknown = pricing.unknown_models(cassette.models)
    return f"  [yellow](no rates for {', '.join(unknown)})[/yellow]" if unknown else ""


def comparison_glyph(comparison: Comparison) -> str:
    return _VERDICT_STYLE[comparison.verdict][1]
