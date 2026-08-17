"""Secret redaction.

Cassettes are meant to be committed to git — that is what makes CI runs free
and reproducible. It also means a cassette containing a live API key is a
credential leak with a permanent home in the repository history.

So redaction is **on by default and applied at record time**, before anything
touches disk. Redacting on read would be theatre: the secret would already be
in the file. Turning it off is possible but requires an explicit flag, and the
manifest records how many values were scrubbed so a suspiciously-zero count is
visible rather than silent.

Two complementary strategies, because either alone leaks:

* **By key** — anything under an auth-shaped key (``authorization``,
  ``x-api-key``, ``api_key``) is scrubbed regardless of what it looks like.
  Catches secrets whose format we have never seen.
* **By value** — strings matching a known credential shape are scrubbed
  wherever they appear, including inside prose. Catches a key pasted into a
  prompt, which is exactly where key-based redaction would miss it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

PLACEHOLDER = "«redacted»"

#: Keys whose value is always a secret, matched case-insensitively on the whole
#: key. Substring matching would scrub `key_metrics`; this doesn't.
SECRET_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "api_key",
        "apikey",
        "anthropic-api-key",
        "openai-api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
        "password",
        "secret",
        "client_secret",
        "access_token",
        "refresh_token",
        "id_token",
        "session_token",
        "private_key",
        "aws_secret_access_key",
    }
)

#: Credential shapes, matched anywhere in a string value. Each pattern is
#: anchored on a vendor prefix so it cannot fire on ordinary prose.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic", re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}")),
    ("anthropic-oauth", re.compile(r"sk-ant-oat\d{2}-[A-Za-z0-9_\-]{16,}")),
    ("openai", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    ("google", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("github", re.compile(r"gh[pousr]_[A-Za-z0-9]{16,}")),
    ("slack", re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("bearer", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)


@dataclass(slots=True)
class Redactor:
    """Applies redaction to arbitrary JSON structures, counting what it scrubs."""

    enabled: bool = True
    extra_keys: frozenset[str] = frozenset()
    extra_patterns: tuple[re.Pattern[str], ...] = ()
    count: int = 0
    hits: dict[str, int] = field(default_factory=dict)

    def scrub(self, value: Any) -> Any:
        """Return ``value`` with secrets replaced. Never mutates the input."""
        if not self.enabled:
            return value
        return self._walk(value, parent_key=None)

    # -- internals -----------------------------------------------------------

    def _walk(self, value: Any, parent_key: str | None) -> Any:
        if isinstance(value, dict):
            return {k: self._walk(v, parent_key=k) for k, v in value.items()}
        if isinstance(value, list):
            return [self._walk(v, parent_key=parent_key) for v in value]
        if isinstance(value, str):
            return self._scrub_string(value, parent_key)
        return value

    def _scrub_string(self, value: str, parent_key: str | None) -> str:
        if parent_key and self._is_secret_key(parent_key):
            if value:
                self._record("key:" + parent_key.lower())
                return PLACEHOLDER
            return value

        scrubbed = value
        for label, pattern in SECRET_PATTERNS:
            scrubbed, n = pattern.subn(PLACEHOLDER, scrubbed)
            if n:
                self._record(label, n)
        for pattern in self.extra_patterns:
            scrubbed, n = pattern.subn(PLACEHOLDER, scrubbed)
            if n:
                self._record("custom", n)
        return scrubbed

    def _is_secret_key(self, key: str) -> bool:
        lowered = key.lower()
        return lowered in SECRET_KEYS or lowered in self.extra_keys

    def _record(self, label: str, n: int = 1) -> None:
        self.count += n
        self.hits[label] = self.hits.get(label, 0) + n


def scan(value: Any) -> list[str]:
    """Report secret shapes present in ``value`` without modifying it.

    Used by ``afr verify`` as a pre-commit safety net: it answers "is there a
    live credential in this cassette?" for a cassette that may have been
    recorded elsewhere, edited by hand, or produced by an older version.
    """
    found: list[str] = []
    _scan_into(value, None, found)
    return sorted(set(found))


def _scan_into(value: Any, parent_key: str | None, found: list[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _scan_into(v, k, found)
    elif isinstance(value, list):
        for v in value:
            _scan_into(v, parent_key, found)
    elif isinstance(value, str):
        if parent_key and parent_key.lower() in SECRET_KEYS and value and value != PLACEHOLDER:
            found.append(f"{parent_key.lower()} header/field is not redacted")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(value):
                found.append(f"{label} credential pattern")
