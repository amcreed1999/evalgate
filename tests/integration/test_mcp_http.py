import asyncio
import socket
from pathlib import Path

import pytest

from evalgate.config import HttpMcpConfig
from evalgate.providers.mcp_client import McpSession

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "examples" / "support_mcp" / "server.py"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_streamable_http_client() -> None:
    port = _free_port()
    process = await asyncio.create_subprocess_exec(
        "python",
        str(SERVER),
        "--http",
        "--port",
        str(port),
        cwd=str(SERVER.parent),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        last_error: Exception | None = None
        for _ in range(50):
            if process.returncode is not None:
                stderr = b""
                if process.stderr is not None:
                    stderr = await process.stderr.read()
                raise AssertionError(f"HTTP MCP server exited: {stderr.decode()}")
            try:
                async with McpSession(
                    HttpMcpConfig(transport="streamable_http", url=url),
                    SERVER.parent,
                ) as session:
                    call = await session.call_tool("lookup_order", {"order_id": "ORD-2001"})
                    assert isinstance(call.structured, dict)
                    assert call.structured["item"] == "desk lamp"
                    return
            except Exception as exc:  # noqa: BLE001 — server may still be starting
                last_error = exc
                await asyncio.sleep(0.1)
        raise AssertionError(f"HTTP MCP server did not become ready: {last_error}")
    finally:
        process.terminate()
        await process.wait()
