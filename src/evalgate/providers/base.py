"""Provider protocol: one method, so the runner does not import any SDK.

A Protocol (structural typing) means MockProvider does not need to inherit
from a base class. Tests can pass any object with a matching `generate`.
"""

from __future__ import annotations

from typing import Protocol

from evalgate.models import GenerateRequest, GenerateResult, StopReason


class Provider(Protocol):
    """A chat model. `generate` is one round trip; the agent loop calls it repeatedly."""

    name: str

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        """Return text and/or tool-call requests, plus token usage."""
        ...


class ProviderError(RuntimeError):
    """A provider call failed after retries, or the adapter is misconfigured."""


def normalize_stop_reason(raw: str | None) -> StopReason:
    """Map Anthropic / OpenAI stop strings onto the shared StopReason literal."""
    value = (raw or "stop").lower()
    mapping: dict[str, StopReason] = {
        "stop": "stop",
        "end_turn": "stop",
        "stop_sequence": "stop",
        "tool_use": "tool_use",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "length": "length",
        "max_tokens": "length",
        "error": "error",
        "content_filter": "error",
    }
    return mapping.get(value, "stop")


def build_provider(name: str) -> Provider:
    """Construct a provider by the name used in YAML (`mock`, `anthropic`, `openai`)."""
    if name == "mock":
        from evalgate.providers.mock import MockProvider

        return MockProvider()
    if name == "anthropic":
        from evalgate.providers.anthropic import AnthropicProvider

        return AnthropicProvider()
    if name == "openai":
        from evalgate.providers.openai import OpenAIProvider

        return OpenAIProvider()
    raise ProviderError(f"unknown provider {name!r}")


_RETRYABLE_NAMES = {
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
    "APIStatusError",
}
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def is_retryable(exc: BaseException) -> bool:
    """True for transient provider failures that are worth another attempt.

    We match on status code and class name so tests can raise a simple stub
    without importing either SDK's exception hierarchy.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if isinstance(status, int) and status in _RETRYABLE_STATUS:
        return True
    return type(exc).__name__ in _RETRYABLE_NAMES
