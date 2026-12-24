"""MCP over stdio and SSE against a real server process; the HTTP model client against a fake endpoint."""

import asyncio
import json
import socket
import subprocess
import sys

import httpx
import pytest

from agentcore.llm import OpenAICompatModel
from agentcore.mcp_client import MCPServer
from agentcore.resilience import TransientError
from agentcore.runtime import RunManager
from agentcore.tools import ToolRegistry
from tests.helpers import ScriptedModel, call, pick, settings

SERVER = "mcp_servers/notes_server.py"


async def test_mcp_stdio_in_a_run(tmp_path):
    env = {"NOTES_PATH": str(tmp_path / "notes.json")}
    cfg = settings(
        tmp_path, mcp_servers={"notes": {"command": [sys.executable, SERVER], "env": env}}, step_timeout_s=20
    )
    script = {
        "t": [[call("add_note", title="wifi", text="hunter2")], [call("search_notes", query="wifi")], "ok"]
    }
    m = RunManager(cfg, model=ScriptedModel(script))
    await m.start()
    try:
        assert m.tools.get("search_notes").idempotent and not m.tools.get("add_note").idempotent
        r, _ = await m.submit("t")
        r = await asyncio.wait_for(m.wait(r["run_id"]), 30)
        ev = await m.store.get_events(r["run_id"])
        assert pick(ev, "tool_result")[-1]["output"] == "[wifi] hunter2"
        assert pick(ev, "tool_call")[0]["source"] == "mcp:notes"
    finally:
        await m.stop()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_mcp_sse_and_reconnect(tmp_path):
    port = free_port()

    def serve():
        return subprocess.Popen(
            [sys.executable, SERVER, "--sse", str(port)],
            env={**__import__("os").environ, "NOTES_PATH": str(tmp_path / "n.json")},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip

    async def listening():
        async with asyncio.timeout(30):
            while True:
                try:
                    _, w = await asyncio.open_connection("127.0.0.1", port)
                    w.close()
                    return
                except OSError:
                    await asyncio.sleep(0.1)

    proc = serve()
    server, reg = MCPServer("notes", url=f"http://127.0.0.1:{port}/sse"), ToolRegistry()
    try:
        await listening()
        assert "add_note" in await server.start(reg)
        assert "Saved" in await reg.get("add_note").fn(title="a", text="b")
        proc.kill()
        proc.wait()
        with pytest.raises((TransientError, TimeoutError)):
            await asyncio.wait_for(reg.get("list_notes").fn(), 5)
        server._broken.set()
        proc = serve()
        await listening()
        async with asyncio.timeout(20):
            while True:
                try:
                    assert "1 notes: a" in await reg.get("list_notes").fn()
                    break
                except TransientError:
                    await asyncio.sleep(0.1)
    finally:
        await server.stop()
        proc.kill()
        proc.wait()


async def test_mcp_start_failure_is_reported():
    with pytest.raises(Exception):  # noqa: B017
        await MCPServer("x", command=[sys.executable, "-c", "raise SystemExit(1)"]).start(ToolRegistry(), 20)
    with pytest.raises(ValueError):
        MCPServer("x")


def model(handler) -> OpenAICompatModel:
    return OpenAICompatModel(
        "http://m/v1/", "qwen", "secret", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def test_openai_client():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(url=str(req.url), auth=req.headers["authorization"], body=json.loads(req.content))
        fn = {"name": "f", "arguments": '{"a": 1}'}
        msg = {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": fn}]}
        return httpx.Response(
            200, json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
        )

    r = await model(handler).chat([{"role": "user", "content": "x"}], [{"type": "function"}])
    assert seen["url"] == "http://m/v1/chat/completions" and seen["auth"] == "Bearer secret"
    assert seen["body"]["temperature"] == 0 and seen["body"]["tools"]
    assert (r.tool_calls[0].name, r.tool_calls[0].arguments, r.prompt_tokens) == ("f", '{"a": 1}', 7)


async def test_openai_client_errors():
    m = model(lambda r: httpx.Response(429, headers={"retry-after": "2"}))
    with pytest.raises(TransientError) as e:
        await m.chat([], [])
    assert e.value.retry_after == 2

    def reset(_):
        raise httpx.ConnectError("refused")

    with pytest.raises(TransientError):
        await model(reset).chat([], [])
    with pytest.raises(RuntimeError, match="400"):
        await model(lambda r: httpx.Response(400, text="bad")).chat([], [])
