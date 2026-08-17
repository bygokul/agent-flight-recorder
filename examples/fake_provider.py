"""A scripted, Anthropic-shaped model server.

Exists so the record → replay demo (and the test suite, and CI) can run with no
API key and no spend, while still exercising the *real* path: a real SDK, real
HTTP, real tool-use round trips. Recording against a mock and replaying against
nothing proves the machinery end to end.

It is deliberately dumb — it replies from a fixed script rather than reasoning —
because the thing under test is the recorder, not the model.

    python examples/fake_provider.py 8099
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

#: One entry per model call the demo agent makes, in order.
SCRIPT: list[dict[str, Any]] = [
    {
        "content": [
            {"type": "text", "text": "I'll look up the file first."},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "read_file",
                "input": {"path": "calc.py"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 412, "output_tokens": 38},
    },
    {
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_02",
                "name": "run_tests",
                "input": {"path": "tests/"},
            }
        ],
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": 96,
            "output_tokens": 24,
            "cache_read_input_tokens": 380,
            "cache_creation": {"ephemeral_5m_input_tokens": 412},
        },
    },
    {
        "content": [
            {
                "type": "text",
                "text": (
                    "`calc.py` defines `add(a, b)`, which returns the sum of its two "
                    "arguments. All 3 tests pass."
                ),
            }
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 74,
            "output_tokens": 41,
            "cache_read_input_tokens": 792,
        },
    },
]

MODEL = "claude-opus-5"


class _Handler(BaseHTTPRequestHandler):
    turn = 0

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", 0))
        self.rfile.read(length)

        index = min(_Handler.turn, len(SCRIPT) - 1)
        _Handler.turn += 1
        scripted = SCRIPT[index]

        payload = {
            "id": f"msg_{index:02d}",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            **scripted,
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: Any) -> None:
        """Silence the default stderr access log."""


@contextmanager
def serve(port: int = 0) -> Iterator[str]:
    """Run the scripted server on a background thread; yields its base URL."""
    _Handler.turn = 0
    server = HTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    requested = int(sys.argv[1]) if len(sys.argv) > 1 else 8099
    with serve(requested) as url:
        print(f"scripted provider on {url} — {len(SCRIPT)} turns, ^C to stop")
        with contextlib.suppress(KeyboardInterrupt):
            threading.Event().wait()
