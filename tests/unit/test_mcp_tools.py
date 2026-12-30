import pytest

from evalgate.config import CaseConfig, McpToolCallScorerConfig
from evalgate.models import ToolCall, Trace
from evalgate.scorers.mcp_tools import McpToolCallScorer

CASE = CaseConfig(id="c", input="hi")


def _call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(
        name=name,
        arguments=dict(arguments),  # type: ignore[arg-type]
        output="{}",
        structured={},
        is_error=False,
        latency_ms=1.0,
    )


@pytest.mark.asyncio
async def test_expected_order_and_args() -> None:
    scorer = McpToolCallScorer(
        McpToolCallScorerConfig.model_validate(
            {
                "type": "mcp_tool_call",
                "expected_tools": [
                    {"name": "lookup_order", "args_subset": {"order_id": "ORD-1042"}},
                    {"name": "create_ticket", "args_subset": {"category": "refund"}},
                ],
                "ordered": True,
                "max_calls": 3,
            }
        )
    )
    trace = Trace(
        output="ok",
        tool_calls=(
            _call("lookup_order", order_id="ORD-1042"),
            _call("create_ticket", order_id="ORD-1042", category="refund"),
        ),
    )
    score = await scorer.score(CASE, trace)
    assert score.passed


@pytest.mark.asyncio
async def test_wrong_args_and_forbidden_tool_fail() -> None:
    scorer = McpToolCallScorer(
        McpToolCallScorerConfig.model_validate(
            {
                "type": "mcp_tool_call",
                "expected_tools": [
                    {"name": "lookup_order", "args_subset": {"order_id": "ORD-1042"}}
                ],
                "forbidden_tools": ["create_ticket"],
            }
        )
    )
    wrong = await scorer.score(
        CASE,
        Trace(output="ok", tool_calls=(_call("lookup_order", order_id="ORD-0000"),)),
    )
    forbidden = await scorer.score(
        CASE,
        Trace(
            output="ok",
            tool_calls=(
                _call("lookup_order", order_id="ORD-1042"),
                _call("create_ticket", order_id="ORD-1042"),
            ),
        ),
    )
    assert not wrong.passed
    assert not forbidden.passed
