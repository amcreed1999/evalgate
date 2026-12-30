"""Tool-calling loop: model proposes tools, MCP runs them, repeat.

This is the whole agent. There is no framework. Each turn:

1. Send the conversation and the MCP tool list to the provider.
2. If the model returns tool calls, execute them on the MCP session and
   append the results as `tool` messages.
3. If the model returns text and no tool calls, that text is the answer.

`max_turns` caps the loop so a confused model cannot call tools forever.
Token counts from every turn are summed; that total is what cost scoring bills.
"""

from __future__ import annotations

import json

from evalgate.models import ChatMessage, GenerateRequest, ToolCall, ToolSpec, Trace
from evalgate.providers.base import Provider
from evalgate.providers.mcp_client import McpSession
from evalgate.runner import Sleep, generate_with_retry


async def run_agent(
    *,
    provider: Provider,
    session: McpSession,
    tools: list[ToolSpec],
    model: str,
    system: str | None,
    user_input: str,
    max_turns: int,
    max_tokens: int,
    max_retries: int,
    sleep: Sleep,
) -> Trace:
    messages: list[ChatMessage] = [ChatMessage(role="user", content=user_input)]
    recorded: list[ToolCall] = []
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    final_text = ""

    for _ in range(max_turns):
        generated = await generate_with_retry(
            provider,
            GenerateRequest(
                model=model,
                system=system,
                messages=tuple(messages),
                tools=tuple(tools),
                max_tokens=max_tokens,
            ),
            max_retries=max_retries,
            sleep=sleep,
        )
        input_tokens += generated.input_tokens
        output_tokens += generated.output_tokens
        cache_read_tokens += generated.cache_read_tokens

        if not generated.tool_calls:
            final_text = generated.text
            break

        messages.append(
            ChatMessage(
                role="assistant",
                content=generated.text,
                tool_calls=generated.tool_calls,
            )
        )
        for call in generated.tool_calls:
            result = await session.call_tool(call.name, call.arguments)
            recorded.append(result)
            # Prefer structuredContent; fall back to text for the model message.
            # Prefix the tool name so the offline mock can find each result
            # without a side channel. Live models see the same text.
            body = json.dumps(result.structured) if result.structured is not None else result.output
            messages.append(
                ChatMessage(
                    role="tool",
                    content=f"{call.name}\n{body}",
                    tool_call_id=call.id,
                )
            )
    else:
        return Trace(
            output=final_text,
            tool_calls=tuple(recorded),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            error=f"agent exceeded max_turns={max_turns}",
        )

    return Trace(
        output=final_text,
        tool_calls=tuple(recorded),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
    )
