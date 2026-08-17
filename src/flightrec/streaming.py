"""Server-sent-event aggregation.

Agents stream. A recorder that only understands `application/json` therefore
records nothing useful from the runs people actually have, so streamed
responses are reassembled here into the same single message object a
non-streaming call would have returned.

That equivalence is the point: everything downstream — usage extraction,
assertions, cost, the viewer — sees one shape and never learns whether the call
was streamed. It also means a cassette recorded from a streaming agent can be
replayed to a non-streaming one, and vice versa.

Both wire dialects are handled: Anthropic's typed events
(`message_start` / `content_block_delta` / `message_delta`) and OpenAI's
`choices[].delta` chunks.
"""

from __future__ import annotations

import json
from typing import Any


def parse_sse(text: str) -> list[dict[str, Any]]:
    """Extract the JSON payload of each `data:` line, in order.

    Tolerates comment lines, `event:` lines and the `[DONE]` sentinel, none of
    which carry content.
    """
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload = stripped[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def aggregate_sse(text: str) -> dict[str, Any] | None:
    """Reassemble an SSE stream into one response object."""
    events = parse_sse(text)
    if not events:
        return None
    if any("type" in event for event in events):
        return _aggregate_anthropic(events)
    return _aggregate_openai(events)


def _aggregate_anthropic(events: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {}
    blocks: dict[int, dict[str, Any]] = {}

    for event in events:
        match event.get("type"):
            case "message_start":
                message = dict(event.get("message") or {})
                message.setdefault("content", [])

            case "content_block_start":
                index = int(event.get("index", 0))
                blocks[index] = dict(event.get("content_block") or {})
                # tool_use inputs arrive as concatenated JSON fragments.
                if blocks[index].get("type") == "tool_use":
                    blocks[index]["_partial_json"] = ""

            case "content_block_delta":
                index = int(event.get("index", 0))
                block = blocks.setdefault(index, {"type": "text", "text": ""})
                delta = event.get("delta") or {}
                match delta.get("type"):
                    case "text_delta":
                        block["text"] = block.get("text", "") + delta.get("text", "")
                    case "thinking_delta":
                        block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                    case "input_json_delta":
                        block["_partial_json"] = block.get("_partial_json", "") + delta.get(
                            "partial_json", ""
                        )

            case "message_delta":
                for key, value in (event.get("delta") or {}).items():
                    message[key] = value
                # The terminal usage carries the authoritative output count.
                if usage := event.get("usage"):
                    message["usage"] = {**(message.get("usage") or {}), **usage}

    for block in blocks.values():
        if (partial := block.pop("_partial_json", None)) is not None:
            block["input"] = _loads_or_empty(partial)

    message["content"] = [blocks[i] for i in sorted(blocks)]
    return message


def _aggregate_openai(events: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {}
    content = ""
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None

    for event in events:
        if not message:
            message = {k: v for k, v in event.items() if k not in ("choices", "usage")}
        if usage := event.get("usage"):
            message["usage"] = usage

        for choice in event.get("choices") or []:
            if reason := choice.get("finish_reason"):
                finish_reason = reason
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content += delta["content"]
            for call in delta.get("tool_calls") or []:
                index = int(call.get("index", 0))
                slot = tool_calls.setdefault(
                    index, {"id": call.get("id"), "type": "function", "function": {}}
                )
                if call.get("id"):
                    slot["id"] = call["id"]
                fn = call.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] = (
                        slot["function"].get("arguments", "") + fn["arguments"]
                    )

    assistant: dict[str, Any] = {"role": "assistant", "content": content or None}
    if tool_calls:
        assistant["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]

    message["choices"] = [{"index": 0, "message": assistant, "finish_reason": finish_reason}]
    message["object"] = "chat.completion"
    return message


def _loads_or_empty(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}
