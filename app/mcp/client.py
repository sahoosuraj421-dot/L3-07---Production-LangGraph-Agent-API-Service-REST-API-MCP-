"""Async MCP client manager connecting the FastAPI/LangGraph service to MCP tool servers."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.schemas import MCPToolInfo, ToolInvocationRecord

logger = logging.getLogger(__name__)


class MCPClientError(Exception):
    """Structured error raised when MCP connection or tool invocation fails."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


class MCPClientManager:
    """Manages a persistent MCP stdio session with tool discovery and invocation."""

    def __init__(
        self,
        server_module: str | None = None,
        server_script: str | Path | None = None,
        request_timeout: float = 15.0,
    ) -> None:
        self._project_root = Path(__file__).resolve().parents[2]
        self.server_module = server_module or os.getenv("MCP_SERVER_MODULE", "app.mcp.server")
        env_script = os.getenv("MCP_SERVER_SCRIPT")
        self.server_script = str(server_script or env_script) if (server_script or env_script) else None
        self.server_name = "ProductionTools"
        self.transport = "stdio"
        self.request_timeout = request_timeout

        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._tools_cache: list[MCPToolInfo] = []
        self._connect_lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        """Return True when an initialized MCP ClientSession is active."""
        return self._session is not None

    @property
    def cached_tools(self) -> list[MCPToolInfo]:
        """Return the currently cached MCP tools list."""
        return list(self._tools_cache)

    async def connect(self) -> None:
        """Spawn the MCP server subprocess and initialize the ClientSession."""
        async with self._connect_lock:
            if self._session is not None:
                return

            if self.server_script:
                server_path = Path(self.server_script)
                if not server_path.exists():
                    raise MCPClientError(
                        code="MCP_SERVER_NOT_FOUND",
                        message=f"MCP server script not found: {self.server_script}",
                    )
                server_args = ["-u", str(server_path), "--transport", "stdio"]
                server_cwd = str(server_path.parent)
            else:
                server_args = ["-u", "-m", self.server_module, "--transport", "stdio"]
                server_cwd = str(self._project_root)

            exit_stack = AsyncExitStack()
            try:
                params = StdioServerParameters(
                    command=sys.executable,
                    args=server_args,
                    cwd=server_cwd,
                )
                read_stream, write_stream = await exit_stack.enter_async_context(stdio_client(params))
                session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
                init_result = await asyncio.wait_for(session.initialize(), timeout=self.request_timeout)
                if init_result.server_info and init_result.server_info.name:
                    self.server_name = init_result.server_info.name

                tools_result = await asyncio.wait_for(session.list_tools(), timeout=self.request_timeout)
                self._tools_cache = [
                    MCPToolInfo(
                        name=tool.name,
                        description=tool.description or "",
                        input_schema=dict(tool.input_schema or {}),
                    )
                    for tool in tools_result.tools
                ]
                self._exit_stack = exit_stack
                self._session = session
                logger.info(
                    "Connected to MCP server '%s' with %d tools: %s",
                    self.server_name,
                    len(self._tools_cache),
                    [t.name for t in self._tools_cache],
                )
            except Exception as exc:
                await exit_stack.aclose()
                self._exit_stack = None
                self._session = None
                if isinstance(exc, MCPClientError):
                    raise
                raise MCPClientError(
                    code="MCP_CONNECTION_FAILED",
                    message="Failed to initialize MCP tool server connection.",
                    details=str(exc),
                ) from exc

    async def close(self) -> None:
        """Close the active MCP ClientSession and terminate the server subprocess."""
        async with self._connect_lock:
            self._session = None
            if self._exit_stack is not None:
                try:
                    await self._exit_stack.aclose()
                except Exception as exc:
                    logger.warning("Error closing MCP exit stack: %s", exc)
                finally:
                    self._exit_stack = None

    async def list_tools(self, refresh: bool = False) -> list[MCPToolInfo]:
        """List tools exposed by the connected MCP server."""
        if self._session is None:
            await self.connect()

        if not refresh and self._tools_cache:
            return list(self._tools_cache)

        assert self._session is not None
        try:
            result = await asyncio.wait_for(self._session.list_tools(), timeout=self.request_timeout)
        except Exception as exc:
            raise MCPClientError(
                code="MCP_LIST_TOOLS_FAILED",
                message="Failed to list tools from MCP server.",
                details=str(exc),
            ) from exc

        self._tools_cache = [
            MCPToolInfo(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {}),
            )
            for tool in result.tools
        ]
        return list(self._tools_cache)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> ToolInvocationRecord:
        """Invoke a tool on the MCP server and return structured telemetry, with one auto-reconnect retry."""
        args = dict(arguments or {})
        start = time.perf_counter()

        last_exc: Exception | None = None
        for attempt in range(2):
            if self._session is None:
                await self.connect()

            assert self._session is not None
            try:
                result = await asyncio.wait_for(
                    self._session.call_tool(name, args),
                    timeout=self.request_timeout,
                )
                break
            except asyncio.TimeoutError as exc:
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                raise MCPClientError(
                    code="MCP_TOOL_TIMEOUT",
                    message=f"MCP tool '{name}' timed out after {self.request_timeout}s.",
                    details={"tool_name": name, "arguments": args, "duration_ms": duration_ms},
                ) from exc
            except Exception as exc:
                last_exc = exc
                logger.warning("MCP tool '%s' call failed on attempt %d: %s", name, attempt + 1, exc)
                await self.close()
                if attempt == 1:
                    raise MCPClientError(
                        code="MCP_TOOL_INVOCATION_FAILED",
                        message=f"MCP tool '{name}' invocation failed.",
                        details=str(last_exc),
                    ) from exc

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        text_parts: list[str] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                text_parts.append(text)
            else:
                text_parts.append(str(item))
        output = "\n".join(text_parts).strip()
        is_error = bool(getattr(result, "is_error", False))

        if is_error:
            raise MCPClientError(
                code="MCP_TOOL_ERROR",
                message=f"MCP tool '{name}' returned an error: {output}",
                details={"tool_name": name, "arguments": args, "output": output, "duration_ms": duration_ms},
            )

        return ToolInvocationRecord(
            tool_name=name,
            arguments=args,
            output=output,
            is_error=False,
            duration_ms=duration_ms,
        )
