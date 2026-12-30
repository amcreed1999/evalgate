from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent

from evalgate.config import CaseConfig, JsonSchemaScorerConfig, StdioMcpConfig
from evalgate.models import Score, ToolCall, Trace
from evalgate.providers.mcp_client import McpSession
from evalgate.scorers.schema import JsonSchemaScorer


def test_records_are_frozen() -> None:
    trace = Trace(output="ok")
    with pytest.raises(FrozenInstanceError):
        trace.output = "changed"  # type: ignore[misc]


def test_invariants_are_checked() -> None:
    with pytest.raises(ValueError, match="0..1"):
        Score(name="s", passed=True, value=1.5, reason="")
    with pytest.raises(ValueError, match="input_tokens"):
        Trace(output="ok", input_tokens=-1)
    with pytest.raises(ValueError, match="cost_usd"):
        Trace(output="ok", cost_usd=-0.01)


async def _text_only_result(name: str, arguments: dict[str, object]) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text='{"status": "ok"}')])


async def _text_only_call() -> ToolCall:
    session = McpSession(StdioMcpConfig(command=["unused"]), Path("."))
    session._client = SimpleNamespace(call_tool=_text_only_result)  # type: ignore[assignment]
    return await session.call_tool("lookup", {})


@pytest.mark.asyncio
async def test_client_does_not_parse_text_as_json() -> None:
    call = await _text_only_call()
    assert call.output == '{"status": "ok"}'
    assert call.structured is None


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_in", [False, True])
async def test_schema_scorer_parses_tool_text_only_on_opt_in(opt_in: bool) -> None:
    config = JsonSchemaScorerConfig.model_validate(
        {
            "type": "json_schema",
            "tool": "lookup",
            "parse_text_json": opt_in,
            "schema": {"type": "object", "required": ["status"]},
        }
    )
    trace = Trace(output="", tool_calls=(await _text_only_call(),))
    score = await JsonSchemaScorer(config, Path(".")).score(CaseConfig(id="c"), trace)
    assert score.passed is opt_in
