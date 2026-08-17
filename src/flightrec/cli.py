"""Command line interface.

Exit codes are part of the contract, because this tool's whole purpose is
gating a build:

    0  clean
    1  assertions failed — the run is unacceptable
    2  metrics regressed — the run is acceptable but got worse

Separating 1 from 2 lets a team adopt the gate in stages: fail on assertions
today, watch metrics until the noise floor is understood, then start failing on
regressions too.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from flightrec import __version__, pricing
from flightrec.cassette import store
from flightrec.cassette.redact import scan
from flightrec.evals.runner import build_baseline, run
from flightrec.evals.suite import Suite
from flightrec.models import Cassette
from flightrec.report import console as console_report
from flightrec.report import markdown as markdown_report

app = typer.Typer(
    name="afr",
    help="Record, replay and regression-test LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)
out = Console()
# soft_wrap: error and status lines are grepped by humans and by CI, and a
# phrase split across a terminal-width line break is a phrase nobody can match.
err = Console(stderr=True, soft_wrap=True)

RootOpt = Annotated[Path, typer.Option("--root", "-r", help="Cassette directory")]
DEFAULT_ROOT = Path("cassettes")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def record(
    ctx: typer.Context,
    name: Annotated[str, typer.Option("--name", "-n", help="Cassette name")] = "",
    root: RootOpt = DEFAULT_ROOT,
    redact: Annotated[bool, typer.Option("--redact/--no-redact")] = True,
) -> None:
    """Record a command's model calls: `afr record -n smoke -- python agent.py`.

    The child process records itself via an injected `sitecustomize`, so the
    agent needs no awareness of the recorder.
    """
    from flightrec.record import subprocess_env

    command = list(ctx.args)
    if not command:
        err.print("[red]nothing to run — pass a command after `--`[/red]")
        raise typer.Exit(code=2)

    cassette_name = name or Path(command[-1]).stem or "run"
    env = subprocess_env(cassette_name, root, redact=redact)

    out.print(f"[dim]recording[/dim] {' '.join(command)} → {root}/{cassette_name}")
    result = subprocess.run(command, env=env, check=False)

    target = Path(root) / cassette_name
    if (target / store.MANIFEST_NAME).exists():
        cassette = store.load(target, verify=False)
        out.print(
            f"[green]recorded[/green] {len(cassette.llm_calls)} model call(s), "
            f"{len(cassette.tool_calls)} tool call(s) → [cyan]{target}[/cyan]"
        )
        if cassette.meta.redactions:
            out.print(f"[dim]{cassette.meta.redactions} secret(s) redacted[/dim]")
        if not cassette.llm_calls:
            err.print(
                "[yellow]no model calls captured[/yellow] — the agent may use an HTTP "
                "library we don't patch, or it never called a provider."
            )
    else:
        err.print("[yellow]no cassette written[/yellow] — did the child process import flightrec?")
    raise typer.Exit(code=result.returncode)


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="Claude Code stream-json file, or - for stdin")],
    name: Annotated[str, typer.Option("--name", "-n")] = "",
    root: RootOpt = DEFAULT_ROOT,
    redact: Annotated[bool, typer.Option("--redact/--no-redact")] = True,
) -> None:
    """Ingest a Claude Code session as an observed cassette.

    `claude -p "…" --output-format stream-json --verbose > run.jsonl`
    then `afr ingest run.jsonl`. Real agent traces at no per-token cost.
    """
    from flightrec.sources import claude_code

    if str(path) == "-":
        cassette = claude_code.parse_stream(
            sys.stdin.read().splitlines(), name=name or "stdin", redact=redact
        )
    else:
        if not path.exists():
            err.print(f"[red]{path} not found[/red]")
            raise typer.Exit(code=2)
        cassette = claude_code.load_file(path, name=name or path.stem, redact=redact)

    if not cassette.spans:
        err.print("[red]no events parsed[/red] — is this `--output-format stream-json` output?")
        raise typer.Exit(code=2)

    target = store.save(cassette, root)
    out.print(f"[green]ingested[/green] → [cyan]{target}[/cyan]")
    console_report.cassette_summary(cassette, out)


@app.command("ls")
def list_cassettes(root: RootOpt = DEFAULT_ROOT) -> None:
    """List recorded cassettes."""
    from rich.table import Table

    paths = store.discover(root)
    if not paths:
        err.print(f"[yellow]no cassettes in {root}[/yellow]")
        raise typer.Exit(code=1)

    table = Table("name", "kind", "model", "calls", "tools", "cost", box=None)
    for path in paths:
        cassette = store.load(path, verify=False)
        cost = sum(pricing.cost_usd(s.usage, s.model) for s in cassette.spans)
        table.add_row(
            cassette.meta.name,
            cassette.meta.kind,
            cassette.meta.model or "—",
            str(len(cassette.llm_calls)),
            str(len(cassette.tool_calls)),
            pricing.format_usd(cost),
        )
    out.print(table)


@app.command()
def show(
    name: Annotated[str, typer.Argument(help="Cassette name")],
    root: RootOpt = DEFAULT_ROOT,
    spans: Annotated[bool, typer.Option("--spans", help="List every span")] = False,
) -> None:
    """Show one cassette."""
    cassette = _load(name, root)
    console_report.cassette_summary(cassette, out)
    if spans:
        out.print()
        for span in cassette.spans:
            marker = "→" if span.is_llm else "  ·"
            detail = span.model if span.is_llm else (span.tool.name if span.tool else "")
            out.print(f"{marker} [{span.id}] {span.name} [dim]{detail}[/dim]")


@app.command()
def verify(
    name: Annotated[str, typer.Argument(help="Cassette name, or 'all'")] = "all",
    root: RootOpt = DEFAULT_ROOT,
) -> None:
    """Check cassette integrity and scan for unredacted secrets.

    Worth wiring into a pre-commit hook: a cassette carrying a live key is a
    credential leak with a permanent home in the repository history.
    """
    targets = store.discover(root) if name == "all" else [Path(root) / name]
    if not targets:
        err.print(f"[yellow]no cassettes in {root}[/yellow]")
        raise typer.Exit(code=1)

    problems = 0
    for path in targets:
        try:
            cassette = store.load(path)
        except store.IntegrityError as exc:
            err.print(f"[red]✗[/red] {path.name}: {exc}")
            problems += 1
            continue

        leaks = scan([s.to_dict() for s in cassette.spans])
        if leaks:
            err.print(f"[red]✗[/red] {path.name}: possible secrets — {', '.join(leaks)}")
            problems += 1
        else:
            out.print(f"[green]✓[/green] {path.name} ({len(cassette.spans)} spans, no secrets)")

    if problems:
        raise typer.Exit(code=1)


@app.command("eval")
def eval_suite(
    suite_path: Annotated[Path, typer.Argument(help="Suite YAML")],
    root: RootOpt = DEFAULT_ROOT,
    baseline: Annotated[Path | None, typer.Option("--baseline", "-b")] = None,
    md: Annotated[Path | None, typer.Option("--md", help="Write a Markdown report")] = None,
    summary: Annotated[
        bool, typer.Option("--summary", help="Append Markdown to $GITHUB_STEP_SUMMARY")
    ] = False,
    fail_on_regression: Annotated[bool, typer.Option("--fail-on-regression/--warn-only")] = True,
) -> None:
    """Run an eval suite against recorded cassettes. Exits 1 on failure, 2 on regression."""
    if not suite_path.exists():
        err.print(f"[red]{suite_path} not found[/red]")
        raise typer.Exit(code=2)

    suite = Suite.load(suite_path)
    if not suite.cases:
        err.print(f"[yellow]suite '{suite.name}' matched no cassettes[/yellow]")
        raise typer.Exit(code=2)

    card = run(suite, root=root, baseline_path=baseline)
    console_report.scorecard(card, out)

    if md or summary:
        rendered = markdown_report.scorecard(card)
        if md:
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(rendered + "\n", encoding="utf-8")
            out.print(f"[dim]markdown report → {md}[/dim]")
        if summary and (path := os.environ.get("GITHUB_STEP_SUMMARY")):
            with Path(path).open("a", encoding="utf-8") as fh:
                fh.write(rendered + "\n")

    code = card.exit_code()
    if code == 2 and not fail_on_regression:
        out.print("[yellow]regressions reported but not failing (--warn-only)[/yellow]")
        code = 0
    raise typer.Exit(code=code)


@app.command()
def baseline(
    suite_path: Annotated[Path, typer.Argument(help="Suite YAML")],
    root: RootOpt = DEFAULT_ROOT,
    output: Annotated[Path | None, typer.Option("--out", "-o")] = None,
    runs: Annotated[
        int, typer.Option("--runs", min=1, max=20, help="Fold N evaluations into the spread")
    ] = 1,
) -> None:
    """Record the current metrics as the baseline.

    `--runs > 1` records the observed spread, which is what lets the gate tell
    a real regression from ordinary nondeterminism. With one run the baseline
    has no spread and the gate will be twitchier.
    """
    suite = Suite.load(suite_path)
    cards = [run(suite, root=root) for _ in range(runs)]
    snapshot = build_baseline(cards, suite.name)

    target = output or suite.baseline_path or suite_path.with_suffix(".baseline.json")
    snapshot.save(target)
    metric_count = sum(len(m) for m in snapshot.cases.values())
    out.print(
        f"[green]baseline written[/green] → [cyan]{target}[/cyan] "
        f"({len(snapshot.cases)} case(s), {metric_count} metric(s), {runs} run(s))"
    )
    if runs == 1:
        out.print("[dim]tip: `--runs 3` records run-to-run spread so the gate ignores noise[/dim]")


@app.command()
def cost(
    name: Annotated[str, typer.Argument(help="Cassette name, or 'all'")] = "all",
    root: RootOpt = DEFAULT_ROOT,
) -> None:
    """Cost breakdown at public list rates, priced by cache tier."""
    from rich.table import Table

    targets = store.discover(root) if name == "all" else [Path(root) / name]
    table = Table("cassette", "model", "in", "cached", "out", "cost", box=None)
    total = 0.0
    unpriced: set[str] = set()

    for path in targets:
        cassette = store.load(path, verify=False)
        usage = cassette.usage
        amount = sum(pricing.cost_usd(s.usage, s.model) for s in cassette.spans)
        total += amount
        unpriced.update(pricing.unknown_models(cassette.models))
        table.add_row(
            cassette.meta.name,
            cassette.meta.model or "—",
            f"{usage.input:,}",
            f"{usage.cache_read:,}",
            f"{usage.output:,}",
            pricing.format_usd(amount),
        )
    out.print(table)
    out.print(f"\n[bold]total[/bold] {pricing.format_usd(total)}")
    if unpriced:
        out.print(
            f"[yellow]no rates for {', '.join(sorted(unpriced))} — total is a lower bound[/yellow]"
        )


@app.command()
def version() -> None:
    """Print the version and which HTTP libraries can be intercepted."""
    from flightrec.transport import available_libraries

    libs = available_libraries()
    out.print(f"agent-flight-recorder {__version__}")
    out.print(f"interceptable HTTP libraries: {', '.join(libs) if libs else 'none installed'}")


def _load(name: str, root: Path) -> Cassette:
    try:
        return store.load(Path(root) / name)
    except store.CassetteError as exc:
        err.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc


if __name__ == "__main__":
    app()
