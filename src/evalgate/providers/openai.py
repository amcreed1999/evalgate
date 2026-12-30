"""OpenAI Responses API adapter.

Chat Completions rejects function tools when the model defaults to a non-none
`reasoning_effort`. The Responses API is the supported path for tool calling
with reasoning models: function tools, `function_call` /
`function_call_output` items, and replayed reasoning items across turns.

Requests use `store=False` and pass prior `output` items (including encrypted
reasoning) back in `input`, so the adapter stays stateless across concurrent
cases. The agent loop stays provider-neutral by copying opaque
`provider_state` on assistant messages.
"""

from __future__ import annotations

import json
import os
from typing import Any, cast

from evalgate.models import (
    ChatMessage,
    GenerateRequest,
    GenerateResult,
    JSONObject,
    ProviderName,
    StopReason,
    ToolCallRequest,
)
from evalgate.providers.base import ProviderError

_STOP_REASONS: dict[str, StopReason] = {
    "completed": "stop",
    "incomplete": "length",
    "failed": "other",
    "cancelled": "other",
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
            "input": _to_responses_input(request.messages),
            "max_output_tokens": request.max_tokens,
            # Stateless across turns: replay output items (incl. encrypted
            # reasoning) from provider_state instead of storing responses.
            "store": False,
        }
        if request.system:
            kwargs["instructions"] = request.system
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                    # MCP schemas are often not strict-mode compatible.
                    "strict": False,
                }
                for tool in request.tools
            ]
        response = await self._client.responses.create(**kwargs)
        return _from_responses_result(response)


def _to_responses_input(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    """Build a Responses `input` list from the neutral chat history.

    Assistant turns that carry `provider_state` replay the previous response's
    output items (reasoning, function_call, messages). Tool turns become
    `function_call_output` items keyed by `call_id`.
    """
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            items.append({"role": "user", "content": message.content})
            continue
        if message.role == "assistant":
            state = message.provider_state
            if isinstance(state, list):
                items.extend(cast(list[dict[str, Any]], state))
            elif message.tool_calls:
                for call in message.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        }
                    )
            elif message.content:
                items.append({"role": "assistant", "content": message.content})
            continue
        if message.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id or "",
                    "output": message.content,
                }
            )
    return items


def _from_responses_result(response: Any) -> GenerateResult:
    text_parts: list[str] = []
    tool_calls: list[ToolCallRequest] = []
    for item in response.output or []:
        item_type = getattr(item, "type", None)
        if item_type == "message":
            for part in getattr(item, "content", []) or []:
                if getattr(part, "type", None) == "output_text":
                    text_parts.append(str(getattr(part, "text", "") or ""))
        elif item_type == "function_call":
            raw_args = getattr(item, "arguments", None) or "{}"
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError:
                parsed = {"_raw": raw_args}
            arguments: JSONObject = parsed if isinstance(parsed, dict) else {"_raw": parsed}
            tool_calls.append(
                ToolCallRequest(
                    id=str(getattr(item, "call_id", "") or getattr(item, "id", "")),
                    name=str(getattr(item, "name", "")),
                    arguments=arguments,
                )
            )

    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    cached = 0
    details = getattr(usage, "input_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)
    # input_tokens includes cached tokens; pricing bills the buckets apart.
    uncached = max(0, input_tokens - cached)

    status = str(getattr(response, "status", "") or "completed")
    stop_reason = _STOP_REASONS.get(status, "other")
    if tool_calls and stop_reason == "stop":
        stop_reason = "tool_use"

    return GenerateResult(
        text="".join(text_parts) or str(getattr(response, "output_text", "") or ""),
        tool_calls=tuple(tool_calls),
        input_tokens=uncached,
        output_tokens=output_tokens,
        cache_read_tokens=cached,
        stop_reason=stop_reason,
        provider_state=_dump_output_items(response.output or []),
    )


def _dump_output_items(output: list[Any]) -> list[dict[str, Any]]:
    """Serialize response output items so the next turn can replay them."""
    dumped: list[dict[str, Any]] = []
    for item in output:
        if hasattr(item, "model_dump"):
            dumped.append(item.model_dump(mode="json", exclude_none=True))
        elif isinstance(item, dict):
            dumped.append(item)
        else:
            dumped.append({"type": getattr(item, "type", "unknown")})
    return dumped
