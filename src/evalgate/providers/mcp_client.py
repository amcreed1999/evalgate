"""MCP client over stdio or Streamable HTTP, using the official `mcp` SDK.

stdio: the client spawns the server as a subprocess and speaks JSON-RPC on
the child's stdin/stdout. The process lives for the suite, not per case, so
startup cost is paid once. Streamable HTTP: the client POSTs JSON-RPC to a
URL such as `http://localhost:8000/mcp` and reads the response, which may be
a single JSON body or an SSE stream. Same `list_tools` / `call_tool` API
either way; only the constructor argument changes.

A stdio session is one pipe. Concurrent cases share it behind a lock so two
JSON-RPC requests cannot interleave on the same stdin.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import TracebackType

from mcp import Client, StdioServerParameters
from mcp.types import ContentBlock, TextContent

from evalgate.config import HttpMcpConfig, McpConfig, StdioMcpConfig
from evalgate.models import JSONObject, ToolCall, ToolSpec


class McpSession:
    """One connected MCP server. Use as `async with McpSession(config, suite_dir)`."""

    def __init__(self, config: McpConfig, suite_dir: Path) -> None:
        self.config = config
        self.suite_dir = suite_dir
        self._client: Client | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> McpSession:
        self._client = Client(self._server_arg())
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.__aexit__(exc_type, exc, tb)
            self._client = None

    def _server_arg(self) -> str | StdioServerParameters:
        if isinstance(self.config, HttpMcpConfig):
            return self.config.url
        assert isinstance(self.config, StdioMcpConfig)
        cwd = self.config.cwd or str(self.suite_dir)
        return StdioServerParameters(
            command=self.config.command[0],
            args=self.config.command[1:],
            env=self.config.env or None,
            cwd=cwd,
        )

    async def list_tools(self) -> list[ToolSpec]:
        """Discover tools and keep the JSON Schema the model will see."""
        client = self._require()
        async with self._lock:
            result = await client.list_tools()
        specs: list[ToolSpec] = []
        for tool in result.tools:
            specs.append(
                ToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                )
            )
        return specs

    async def call_tool(self, name: str, arguments: JSONObject) -> ToolCall:
        """Invoke one tool and record latency, text, structured JSON, and errors.

        `structured` comes only from MCP `structuredContent`. Text that looks
        like JSON stays text.

        A tool that fails comes back as `is_error=True` rather than raising.
        That is MCP's contract: the model is supposed to read the error and
        decide what to do next. The scorer decides whether an error fails the case.
        """
        client = self._require()
        started = time.perf_counter()
        async with self._lock:
            result = await client.call_tool(name, arguments)
        latency_ms = (time.perf_counter() - started) * 1000
        return ToolCall(
            name=name,
            arguments=arguments,
            output=_content_text(result.content),
            structured=result.structured_content,
            is_error=result.is_error,
            latency_ms=latency_ms,
        )

    def _require(self) -> Client:
        if self._client is None:
            raise RuntimeError("MCP session is not open")
        return self._client


def _content_text(content: list[ContentBlock]) -> str:
    return "\n".join(block.text for block in content if isinstance(block, TextContent))
