"""Provider adapters: reading model, usage and tool calls off the wire.

The recorder is provider-agnostic by construction — it intercepts HTTP, so it
never depends on an SDK's Python surface and never breaks on an SDK release.
The cost of that is this module: something has to know that Anthropic spells it
``usage.input_tokens`` and OpenAI spells it ``usage.prompt_tokens``.

Keeping that knowledge in one small, declarative place is the point. Everything
downstream — cost, assertions, reports, the trace viewer — sees the normalised
:class:`TokenUsage` and never branches on provider.

Cache tokens get particular care: they are the difference between a cost report
that is right and one that is wrong by 20x on a long agent loop, and every
provider reports them differently (or not at all).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from flightrec.models import TokenUsage, ToolCall


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    #: Host substrings that identify this provider.
    hosts: tuple[str, ...]
    #: Path fragments that identify a *generation* call, as opposed to
    #: token-counting, file upload, or model listing — which are HTTP traffic
    #: we intercept but must not record as model calls.
    paths: tuple[str, ...]


PROVIDERS: tuple[Provider, ...] = (
    Provider("anthropic", ("api.anthropic.com", "anthropic"), ("/v1/messages", "/v1/complete")),
    Provider("openai", ("api.openai.com", "openai.azure.com"), ("/chat/completions", "/responses")),
    Provider("gemini", ("generativelanguage.googleapis.com", "aiplatform"), (":generateContent",)),
    Provider("ollama", ("localhost:11434", "127.0.0.1:11434"), ("/api/chat", "/api/generate")),
)

#: Endpoints that are not generation, even on a provider host.
_NON_GENERATION = ("/count_tokens", "/models", "/files", "/batches", "/embeddings")


def detect(url: str, body: dict[str, Any] | None = None) -> str | None:
    """Provider name for a call, or None if this isn't a generation request.

    Host matching is tried first, then a shape-based fallback on the request
    body. The fallback is not a convenience: real deployments routinely put a
    gateway in front of the model (LiteLLM, an internal proxy, a self-hosted
    Bedrock shim, a local mock), and a recorder that only recognises vendor
    hostnames records nothing from any of them.
    """
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()

    if any(fragment in path for fragment in _NON_GENERATION):
        return None
    for provider in PROVIDERS:
        if any(h in host for h in provider.hosts) and any(p in path for p in provider.paths):
            return provider.name
    return _detect_by_shape(path, body)


def _detect_by_shape(path: str, body: dict[str, Any] | None) -> str | None:
    """Identify a provider from the request payload when the host is unfamiliar."""
    if not isinstance(body, dict) or "model" not in body:
        return None
    if "/v1/messages" in path or ("max_tokens" in body and "messages" in body and "system" in body):
        return "anthropic"
    if "/chat/completions" in path or "/responses" in path:
        return "openai"
    if ":generatecontent" in path or "contents" in body:
        return "gemini"
    if "/api/chat" in path or "/api/generate" in path:
        return "ollama"
    # An unfamiliar host carrying `messages` is Anthropic- or OpenAI-shaped;
    # `max_tokens` alongside them is the Anthropic tell (OpenAI uses
    # `max_completion_tokens` on current models).
    if "messages" in body:
        return "anthropic" if "max_tokens" in body else "openai"
    return None


def model_of(provider: str, request: dict[str, Any], response: dict[str, Any] | None) -> str | None:
    """The model that served the call, preferring what the response reports.

    The response is authoritative because it reflects aliases and server-side
    fallbacks — a request naming `claude-fable-5` can legitimately be answered
    by a different model, and costing it as the requested one would be wrong.
    """
    if response:
        for key in ("model", "modelVersion"):
            if isinstance(response.get(key), str):
                return str(response[key])
    if isinstance(request.get("model"), str):
        return str(request["model"])
    return None


def usage_of(provider: str, response: dict[str, Any] | None) -> TokenUsage:
    """Normalised token usage. Unknown or missing fields count as zero."""
    if not response:
        return TokenUsage()
    match provider:
        case "anthropic":
            return anthropic_usage(response.get("usage") or {})
        case "openai":
            return _openai_usage(response.get("usage") or {})
        case "gemini":
            return _gemini_usage(response.get("usageMetadata") or {})
        case "ollama":
            return TokenUsage(
                input=int(response.get("prompt_eval_count") or 0),
                output=int(response.get("eval_count") or 0),
            )
    return TokenUsage()


def anthropic_usage(usage: dict[str, Any]) -> TokenUsage:
    """Public because Claude Code traces carry the same usage shape off-wire."""
    # `cache_creation` splits writes by TTL; the flat
    # `cache_creation_input_tokens` is the same total without the split. Prefer
    # the split so 5-minute (1.25x) and 1-hour (2x) writes are priced apart,
    # and fall back to charging the flat total at the 5-minute rate.
    creation = usage.get("cache_creation") or {}
    write_5m = int(creation.get("ephemeral_5m_input_tokens") or 0)
    write_1h = int(creation.get("ephemeral_1h_input_tokens") or 0)
    if not (write_5m or write_1h):
        write_5m = int(usage.get("cache_creation_input_tokens") or 0)

    return TokenUsage(
        input=int(usage.get("input_tokens") or 0),
        output=int(usage.get("output_tokens") or 0),
        cache_read=int(usage.get("cache_read_input_tokens") or 0),
        cache_write_5m=write_5m,
        cache_write_1h=write_1h,
    )


def _openai_usage(usage: dict[str, Any]) -> TokenUsage:
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    return TokenUsage(
        # OpenAI's prompt_tokens is inclusive of cached tokens; splitting them
        # keeps `input` meaning "billed at full rate" across every provider.
        input=max(prompt - cached, 0),
        output=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        cache_read=cached,
    )


def _gemini_usage(usage: dict[str, Any]) -> TokenUsage:
    cached = int(usage.get("cachedContentTokenCount") or 0)
    prompt = int(usage.get("promptTokenCount") or 0)
    return TokenUsage(
        input=max(prompt - cached, 0),
        output=int(usage.get("candidatesTokenCount") or 0),
        cache_read=cached,
    )


def stop_reason_of(provider: str, response: dict[str, Any] | None) -> str | None:
    if not response:
        return None
    match provider:
        case "anthropic":
            reason = response.get("stop_reason")
            return str(reason) if reason else None
        case "openai":
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                reason = choices[0].get("finish_reason")
                return str(reason) if reason else None
        case "gemini":
            candidates = response.get("candidates")
            if isinstance(candidates, list) and candidates:
                reason = candidates[0].get("finishReason")
                return str(reason) if reason else None
        case "ollama":
            reason = response.get("done_reason")
            return str(reason) if reason else None
    return None


def tool_calls_of(provider: str, response: dict[str, Any] | None) -> list[ToolCall]:
    """Tool calls the model requested in this response."""
    if not response:
        return []
    match provider:
        case "anthropic":
            return [
                ToolCall(
                    name=str(block.get("name", "")),
                    arguments=block.get("input") or {},
                    call_id=block.get("id"),
                )
                for block in response.get("content") or []
                if isinstance(block, dict) and block.get("type") == "tool_use"
            ]
        case "openai":
            choices = response.get("choices") or []
            if not (isinstance(choices, list) and choices):
                return []
            message = choices[0].get("message") or {}
            out = []
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                out.append(
                    ToolCall(
                        name=str(fn.get("name", "")),
                        arguments=_maybe_json(fn.get("arguments")),
                        call_id=call.get("id"),
                    )
                )
            return out
        case "gemini":
            out = []
            for candidate in response.get("candidates") or []:
                parts = (candidate.get("content") or {}).get("parts") or []
                for part in parts:
                    if fn := part.get("functionCall"):
                        out.append(
                            ToolCall(name=str(fn.get("name", "")), arguments=fn.get("args") or {})
                        )
            return out
    return []


def _maybe_json(value: Any) -> dict[str, Any]:
    """OpenAI sends tool arguments as a JSON *string*; everyone else sends an object."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        import json

        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"_raw": value}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {}
