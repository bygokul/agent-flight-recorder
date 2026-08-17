"""Cassette persistence.

On-disk layout, one directory per run::

    cassettes/<name>/
        manifest.json   # metadata, stats, integrity hash
        spans.jsonl     # one span per line, in order

JSONL rather than one big JSON document for a reason that matters in practice:
cassettes are committed, so they get code-reviewed and diffed. A line-oriented
format produces a git diff that shows *which call changed*, instead of one
giant reformatted blob. Keys are sorted and separators are tight so the bytes
are a function of the content alone — two recordings of the same run produce
identical files.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from flightrec.models import Cassette, RunMeta, Span

MANIFEST_NAME = "manifest.json"
SPANS_NAME = "spans.jsonl"

DEFAULT_DIR = Path("cassettes")


class CassetteError(RuntimeError):
    pass


class IntegrityError(CassetteError):
    """The span log does not match the hash recorded in the manifest."""


def save(cassette: Cassette, root: Path | str = DEFAULT_DIR) -> Path:
    """Write a cassette, stamping a fresh content hash."""
    cassette.finalize()
    target = Path(root) / cassette.meta.name
    target.mkdir(parents=True, exist_ok=True)

    with (target / SPANS_NAME).open("w", encoding="utf-8") as fh:
        for span in cassette.spans:
            fh.write(_dumps(span.to_dict()))
            fh.write("\n")

    (target / MANIFEST_NAME).write_text(
        json.dumps(cassette.meta.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def load(path: Path | str, *, verify: bool = True) -> Cassette:
    """Read a cassette. ``verify`` checks the content hash.

    A hash mismatch means the span log was edited after recording. That is
    occasionally legitimate (hand-scrubbing a payload) and always worth
    knowing, so it raises rather than warns — pass ``verify=False`` to accept.
    """
    target = Path(path)
    manifest_path = target / MANIFEST_NAME
    spans_path = target / SPANS_NAME
    if not manifest_path.exists():
        raise CassetteError(f"no cassette at {target} (missing {MANIFEST_NAME})")

    meta = RunMeta.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
    spans = [
        Span.from_dict(json.loads(line))
        for line in spans_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cassette = Cassette(meta=meta, spans=spans)

    if verify and meta.content_hash:
        actual = cassette.compute_hash()
        if actual != meta.content_hash:
            raise IntegrityError(
                f"{target.name}: span log does not match manifest hash "
                f"(expected {meta.content_hash[:12]}…, got {actual[:12]}…). "
                "The cassette was edited after recording; re-record it, or pass "
                "--no-verify if the edit was intentional."
            )
    return cassette


def discover(root: Path | str = DEFAULT_DIR) -> list[Path]:
    """Every cassette directory under ``root``, sorted by name."""
    base = Path(root)
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if (p / MANIFEST_NAME).exists())


def load_all(root: Path | str = DEFAULT_DIR, *, verify: bool = True) -> Iterator[Cassette]:
    for path in discover(root):
        yield load(path, verify=verify)


def _dumps(payload: dict[str, object]) -> str:
    """Deterministic JSON: sorted keys, no incidental whitespace."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
