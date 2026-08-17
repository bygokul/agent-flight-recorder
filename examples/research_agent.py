"""A small tool-using agent — the thing being recorded.

Deliberately ordinary: a plain `while stop_reason == "tool_use"` loop over the
Anthropic SDK, with no awareness of the recorder whatsoever. That is the point.
If recording required the agent to cooperate, it would not work on the agent you
already have.

    # record it against the scripted provider (no API key, no spend)
    ANTHROPIC_BASE_URL=http://127.0.0.1:8099 ANTHROPIC_API_KEY=not-a-real-key \\
      afr record -n research -- python examples/research_agent.py

    # replay it with the provider stopped — served entirely from the cassette
    python examples/research_agent.py --replay cassettes/research
"""

from __future__ import annotations

import os
import sys
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a file from the working directory.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run the test suite at a path and return the summary.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]

#: Stand-ins for real tools, so the example needs no filesystem fixtures.
TOOL_RESULTS: dict[str, str] = {
    "read_file": "def add(a, b):\n    return a + b\n",
    "run_tests": "3 passed in 0.04s",
}

MAX_TURNS = 8


def run(prompt: str = "What does calc.py do, and do its tests pass?") -> str:
    """Drive the agent loop until the model stops asking for tools."""
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "not-a-real-key"))
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

    for _ in range(MAX_TURNS):
        response = client.messages.create(
            model="claude-opus-5",
            max_tokens=1024,
            system="You are a concise code-reading assistant.",
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": [b.to_dict() for b in response.content]})

        if response.stop_reason != "tool_use":
            return "".join(b.text for b in response.content if b.type == "text")

        results = [
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": TOOL_RESULTS.get(block.name, "(no result)"),
            }
            for block in response.content
            if block.type == "tool_use"
        ]
        messages.append({"role": "user", "content": results})

    return "(gave up after MAX_TURNS)"


def main() -> int:
    if "--replay" in sys.argv:
        # Replay drives this same function with the network fully intercepted;
        # the agent code below is identical either way.
        from flightrec.replay import replay

        cassette = sys.argv[sys.argv.index("--replay") + 1]
        with replay(cassette, strict=True) as replayer:
            answer = run()
        print(answer)
        print(
            f"\n[replayed {replayer.stats.served} model call(s) offline, "
            f"{replayer.stats.exactness:.0%} matched exactly]",
            file=sys.stderr,
        )
        return 0

    print(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
