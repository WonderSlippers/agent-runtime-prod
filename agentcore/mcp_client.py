"""MCP client bridge: tools of an MCP server (stdio, SSE or streamable HTTP) in the tool registry.

One owner task per server opens the transport, keeps the session and reconnects with backoff when
the connection dies. Calls come from any run; while the server is away they fail as transient, so
the retry policy and the circuit breaker treat a restarting server like any flaky dependency.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from .resilience import RetryPolicy, TransientError
from .tools import Tool, ToolRegistry

log = logging.getLogger("agentcore.mcp")


class MCPServer:
    def __init__(
        self,
        name: str,
        *,
        command: list[str] | None = None,
        url: str | None = None,
        env: dict | None = None,
        transport: str | None = None,
    ):
        if bool(command) == bool(url):
            raise ValueError(f"MCP server {name!r} needs either a command (stdio) or a url")
        self.name, self.command, self.url, self.env = name, command, url, env
        self.transport = transport or ("stdio" if command else "sse")
        self._session: ClientSession | None = None
        self._task: asyncio.Task | None = None
        self._first: asyncio.Future | None = None
        self._broken = asyncio.Event()

    @asynccontextmanager
    async def _streams(self):
        if self.transport == "stdio":
            params = StdioServerParameters(command=self.command[0], args=self.command[1:], env=self.env)
            async with stdio_client(params) as (read, write, *_):
                yield read, write
        elif self.transport == "sse":
            async with sse_client(self.url) as (read, write, *_):
                yield read, write
        elif self.transport == "http":
            async with streamable_http_client(self.url) as (read, write, *_):
                yield read, write
        else:
            raise ValueError(f"unknown MCP transport {self.transport!r}")

    async def start(self, registry: ToolRegistry, timeout_s: float = 30) -> list[str]:
        """Connect and register the server's tools. Raises if the first connection fails."""
        self._first = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._own(), name=f"mcp:{self.name}")
        try:
            tools = await asyncio.wait_for(asyncio.shield(self._first), timeout_s)
        except BaseException:
            await self.stop()
            raise
        for t in tools:
            schema = {k: v for k, v in t.input_schema.items() if k in ("type", "properties", "required")}
            hints = getattr(t, "annotations", None)
            safe = bool(getattr(hints, "read_only_hint", None) or getattr(hints, "idempotent_hint", None))
            registry.add(
                Tool(
                    t.name,
                    t.description or "",
                    schema,
                    self._caller(t.name),
                    source=f"mcp:{self.name}",
                    idempotent=safe,
                )
            )
        return [t.name for t in tools]

    def _caller(self, tool: str):
        async def call(**args: Any) -> str:
            return await self.call(tool, args)

        return call

    async def _own(self) -> None:
        backoff, attempt = RetryPolicy(base_delay_s=0.5, max_delay_s=15), 0
        while True:
            try:
                self._broken.clear()
                async with self._streams() as (read, write), ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    self._session, attempt = session, 0
                    if not self._first.done():
                        self._first.set_result(listed.tools)
                    await self._broken.wait()
            except Exception as e:
                if not self._first.done():
                    self._first.set_exception(e)
                    return
                log.warning("MCP server %s: %s", self.name, e)
            finally:
                self._session = None
            attempt += 1
            await asyncio.sleep(backoff.delay(attempt))

    async def call(self, tool: str, args: dict) -> str:
        session = self._session
        if session is None:
            raise TransientError(f"MCP server '{self.name}' is reconnecting")
        try:
            result = await session.call_tool(tool, args)
        except (anyio.ClosedResourceError, anyio.BrokenResourceError, OSError) as e:
            self._broken.set()
            raise TransientError(f"MCP server '{self.name}' disconnected") from e
        except Exception as e:
            if "connection closed" in str(e).lower():
                self._broken.set()
                raise TransientError(f"MCP server '{self.name}' disconnected") from e
            raise
        text = "\n".join(c.text for c in result.content if getattr(c, "text", None) is not None)
        if result.is_error:
            raise RuntimeError(text or "the MCP tool reported an error")
        return text

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
