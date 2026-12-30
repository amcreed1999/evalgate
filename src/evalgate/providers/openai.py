"""OpenAI Chat Completions adapter.

Chat Completions is used instead of the Responses API because the tool-call
shape (`tool_calls` + `role=tool` results) is the one most engineers already
know, and it maps cleanly onto the same agent loop as Anthropic.
"""

from __future__ import annotations

import json
import os
from typing import Any

from evalgate.models import (
    GenerateRequest,
    GenerateResult,
    ProviderName,
    StopReason,
    ToolCallRequest,
)
from evalgate.providers.base import ProviderError

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "stop",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "length",
}


class OpenAIProvider:
    name: ProviderName = "openai"

    def __init__(self, client: Any | None = None) -> None:
        if client is not None:
            self._client = client
            return
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is not set")
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": _to_openai_messages(request),
            "max_completion_tokens": request.max_tokens,
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]
        response = await self._client.chat.completions.create(**kwargs)
        return _from_openai_response(response)


def _to_openai_messages(request: GenerateRequest) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for message in request.messages:
        if message.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": message.content,
                }
            )
        elif message.role == "assistant" and message.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in message.tool_calls
                    ],
                }
            )
        else:
            messages.append({"role": message.role, "content": message.content})
    return messages


def _from_openai_response(response: Any) -> GenerateResult:
    choice = response.choices[0]
    message = choice.message
    tool_calls: list[ToolCallRequest] = []
    for call in message.tool_calls or []:
        raw_args = call.function.arguments or "{}"
        try:
            arguments = json.loads(raw_args)
        except json.JSONDecodeError:
            arguments = {"_raw": raw_args}
        if not isinstance(arguments, dict):
            arguments = {"_raw": arguments}
        tool_calls.append(ToolCallRequest(id=call.id, name=call.function.name, arguments=arguments))
    usage = response.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    cached = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)
    # prompt_tokens includes cached tokens; pricing bills the two buckets apart.
    uncached = max(0, prompt_tokens - cached)
    return GenerateResult(
        text=message.content or "",
        tool_calls=tuple(tool_calls),
        input_tokens=uncached,
        output_tokens=completion_tokens,
        cache_read_tokens=cached,
        stop_reason=_STOP_REASONS.get(choice.finish_reason, "other"),
    )
