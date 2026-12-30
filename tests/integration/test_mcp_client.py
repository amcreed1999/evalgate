from pathlib import Path

import pytest

from evalgate.config import StdioMcpConfig, load_suite
from evalgate.providers.mcp_client import McpSession
from evalgate.runner import run_suite

ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = ROOT / "examples" / "support_mcp"


@pytest.mark.asyncio
async def test_stdio_client_lists_and_calls_tools() -> None:
    config = StdioMcpConfig(transport="stdio", command=["python", "server.py"])
    async with McpSession(config, SUITE_DIR) as session:
        tools = await session.list_tools()
        names = {tool.name for tool in tools}
        assert names == {"lookup_order", "check_refund_policy", "create_ticket"}
        call = await session.call_tool("lookup_order", {"order_id": "ORD-1042"})
        assert call.is_error is False
        assert isinstance(call.structured, dict)
        assert call.structured["status"] == "delivered"


@pytest.mark.asyncio
async def test_direct_mcp_suite_passes() -> None:
    suite = load_suite(SUITE_DIR / "suite_mcp.yaml")
    result = await run_suite(suite, concurrency=2)
    failed = [case.case_id for case in result.cases if not case.passed]
    assert failed == [], failed
    assert result.pass_rate == 1.0


@pytest.mark.asyncio
async def test_mock_agent_suite_passes() -> None:
    suite = load_suite(SUITE_DIR / "suite.yaml")
    result = await run_suite(suite, concurrency=2)
    failed = [
        (case.case_id, [score.reason for score in case.scores if not score.passed])
        for case in result.cases
        if not case.passed
    ]
    assert failed == [], failed
    assert result.total_judge_cost_usd > 0
