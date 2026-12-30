"""Anthropic Messages API adapter.

We call `messages.create` ourselves instead of the SDK tool runner so the
agent loop, token accounting, and MCP tool dispatch stay visible in this
repo. Usage fields map onto GenerateResult: input, output, and cache reads.
"""

from __future__ import annotations

import os
from typing import Any

from evalgate.models import (
    ChatMessage,
    GenerateRequest,
    GenerateResult,
    ProviderName,
    StopReason,
    ToolCallRequest,
)
from evalgate.providers.base import ProviderError

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_use",
    "max_tokens": "length",
}


class AnthropicProvider:
    name: ProviderName = "anthropic"

    def __init__(self, client: Any | None = None) -> None:
        if client is not None:
            self._client = client
            return
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key)

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": _to_anthropic_messages(request.messages),
        }
        if request.system:
            kwargs["system"] = request.system
        if request.tools:
            kwargs["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in request.tools
            ]
        message = await self._client.messages.create(**kwargs)
        return _from_anthropic_message(message)


def _to_anthropic_messages(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    """Convert the neutral history into Anthropic content blocks.

    Tool results are `user` messages containing `tool_result` blocks. Anthropic
    requires the assistant `tool_use` turn to sit immediately before them.
    """
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            converted.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            for call in message.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            converted.append({"role": "assistant", "content": blocks or message.content})
        elif message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            # Consecutive tool results belong in one user message.
            if (
                converted
                and converted[-1]["role"] == "user"
                and isinstance(converted[-1]["content"], list)
            ):
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
    return converted


def _from_anthropic_message(message: Any) -> GenerateResult:
    text_parts: list[str] = []
    tool_calls: list[ToolCallRequest] = []
    for block in message.content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text_parts.append(block.text)
        elif block_type == "tool_use":
            tool_calls.append(
                ToolCallRequest(id=block.id, name=block.name, arguments=dict(block.input))
            )
    usage = message.usage
    return GenerateResult(
        text="".join(text_parts),
        tool_calls=tuple(tool_calls),
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        stop_reason=_STOP_REASONS.get(message.stop_reason, "other"),
    )
