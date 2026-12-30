"""Provider protocol: one method, so the runner does not import any SDK.

A Protocol (structural typing) means MockProvider does not need to inherit
from a base class. Tests can pass any object with a matching `generate`.
"""

from __future__ import annotations

from typing import Protocol

from evalgate.models import GenerateRequest, GenerateResult


class Provider(Protocol):
    """A chat model. `generate` is one round trip; the agent loop calls it repeatedly."""

    name: str

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        """Return text and/or tool-call requests, plus token usage."""
        ...


class ProviderError(RuntimeError):
    """A provider call failed after retries, or the adapter is misconfigured."""


def build_provider(name: str) -> Provider:
    """Construct a provider by the name used in YAML (`mock`, `anthropic`, `openai`)."""
    if name == "mock":
        from evalgate.providers.mock import MockProvider

        return MockProvider()
    if name == "anthropic":
        from evalgate.providers.anthropic import AnthropicProvider

        return AnthropicProvider()
    if name == "openai":
        raise ProviderError("OpenAI provider lands in M2; use mock or anthropic")
    raise ProviderError(f"unknown provider {name!r}")
