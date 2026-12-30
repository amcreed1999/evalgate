"""OpenAI Responses adapter: tool turns, final text, and usage mapping."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from evalgate.models import ChatMessage, GenerateRequest, ToolCallRequest, ToolSpec
from evalgate.providers.openai import (
    OpenAIProvider,
    _from_responses_result,
    _to_responses_input,
)


def _usage(*, input_tokens: int, output_tokens: int, cached: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=cached, cache_write_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        total_tokens=input_tokens + output_tokens,
    )


def _function_call(*, call_id: str, name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        id=f"fc_{call_id}",
        call_id=call_id,
        name=name,
        arguments=arguments,
        status="completed",
    )


def _message(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="message",
        role="assistant",
        status="completed",
        content=[SimpleNamespace(type="output_text", text=text)],
    )


def _reasoning() -> SimpleNamespace:
    return SimpleNamespace(
        type="reasoning",
        id="rs_1",
        summary=[],
        content=None,
        encrypted_content="encrypted-reasoning",
        status="completed",
        model_dump=lambda mode="json", exclude_none=True: {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "encrypted-reasoning",
            "status": "completed",
        },
    )


def test_to_responses_input_replays_provider_state_and_tool_outputs() -> None:
    prior_output = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "encrypted-reasoning",
            "status": "completed",
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup_order",
            "arguments": '{"order_id":"ORD-1"}',
        },
    ]
    messages = (
        ChatMessage(role="user", content="Look up ORD-1"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=(
                ToolCallRequest(
                    id="call_1",
                    name="lookup_order",
                    arguments={"order_id": "ORD-1"},
                ),
            ),
            provider_state=prior_output,
        ),
        ChatMessage(
            role="tool",
            content='lookup_order\n{"found": true}',
            tool_call_id="call_1",
        ),
    )
    items = _to_responses_input(messages)
    assert items[0] == {"role": "user", "content": "Look up ORD-1"}
    assert items[1]["type"] == "reasoning"
    assert items[1]["encrypted_content"] == "encrypted-reasoning"
    assert items[2]["type"] == "function_call"
    assert items[2]["call_id"] == "call_1"
    assert items[3] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": 'lookup_order\n{"found": true}',
    }


def test_from_responses_maps_tool_call_turn_and_usage() -> None:
    response = SimpleNamespace(
        status="completed",
        output_text="",
        output=[
            _reasoning(),
            _function_call(
                call_id="call_9",
                name="lookup_order",
                arguments='{"order_id":"ORD-3001"}',
            ),
        ],
        usage=_usage(input_tokens=120, output_tokens=40, cached=20),
    )
    result = _from_responses_result(response)
    assert result.stop_reason == "tool_use"
    assert result.input_tokens == 100
    assert result.output_tokens == 40
    assert result.cache_read_tokens == 20
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_9"
    assert result.tool_calls[0].arguments == {"order_id": "ORD-3001"}
    assert isinstance(result.provider_state, list)
    assert result.provider_state[0]["type"] == "reasoning"
    assert result.provider_state[0]["encrypted_content"] == "encrypted-reasoning"


def test_from_responses_maps_final_text_turn() -> None:
    response = SimpleNamespace(
        status="completed",
        output_text="Order ORD-3001 isn't eligible.",
        output=[_message("Order ORD-3001 isn't eligible.")],
        usage=_usage(input_tokens=50, output_tokens=12),
    )
    result = _from_responses_result(response)
    assert result.text == "Order ORD-3001 isn't eligible."
    assert result.tool_calls == ()
    assert result.stop_reason == "stop"
    assert result.input_tokens == 50
    assert result.output_tokens == 12


@pytest.mark.asyncio
async def test_provider_calls_responses_create_with_store_false() -> None:
    captured: dict[str, object] = {}

    class StubResponses:
        async def create(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                status="completed",
                output_text="ok",
                output=[_message("ok")],
                usage=_usage(input_tokens=10, output_tokens=2),
            )

    client = SimpleNamespace(responses=StubResponses())
    provider = OpenAIProvider(client=client)
    result = await provider.generate(
        GenerateRequest(
            model="gpt-6.2-sol",
            system="Be concise.",
            messages=(ChatMessage(role="user", content="hello"),),
            tools=(
                ToolSpec(
                    name="lookup_order",
                    description="Look up an order",
                    input_schema={"type": "object", "properties": {}},
                ),
            ),
            max_tokens=256,
        )
    )
    assert result.text == "ok"
    assert captured["model"] == "gpt-6.2-sol"
    assert captured["store"] is False
    assert captured["instructions"] == "Be concise."
    assert captured["max_output_tokens"] == 256
    assert captured["input"] == [{"role": "user", "content": "hello"}]
    tools = captured["tools"]
    assert isinstance(tools, list)
    assert tools[0]["type"] == "function"
    assert tools[0]["name"] == "lookup_order"
    assert tools[0]["strict"] is False
