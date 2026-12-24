"""HTTP surface: SSE, approval, trace, metrics, authentication."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from agentcore.api import _sse, create_app
from tests.helpers import ScriptedModel, call, settings

SCRIPT = {
    "hello": ["Hi."],
    "delete it": [[call("delete_file", path="a.txt")], "Deleted."],
    "protected": [[call("write_file", path="protected/a", content="x")], "Not allowed."],
}


@asynccontextmanager
async def client(tmp_path, script=None, model=None, **cfg):
    app = create_app(settings(tmp_path, **cfg), model=model or ScriptedModel(script or SCRIPT))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as c,
    ):
        yield c


def sse(text: str) -> list[tuple[int, str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        f = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((int(f["id"]), f["event"], json.loads(f["data"])))
    return out


async def test_stream_approve_trace(tmp_path):
    async with client(tmp_path) as c:
        (tmp_path / "ws" / "a.txt").write_text("x")
        r = await c.post("/v1/runs", json={"input": "delete it"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = sse(r.text)
        assert [e[1] for e in events] == [
            "status",
            "status",
            "reasoning",
            "policy_decision",
            "interrupt",
            "status",
        ]
        assert events[-1][2]["status"] == "awaiting_approval"
        rid = r.headers["x-run-id"]

        r = await c.post(f"/v1/runs/{rid}/approve", json={"approved": True, "stream": True})
        assert [e[1] for e in sse(r.text)] == [
            "approval",
            "status",
            "tool_call",
            "tool_result",
            "reasoning",
            "status",
        ]
        assert not (tmp_path / "ws" / "a.txt").exists()
        assert (await c.post(f"/v1/runs/{rid}/approve", json={"approved": True})).status_code == 409

        r = await c.get(f"/v1/runs/{rid}/trace")
        lines = [json.loads(line) for line in r.text.splitlines()]
        assert lines[0]["type"] == "run" and lines[0]["status"] == "succeeded"
        assert [s["status"] for s in lines[-1]["states"]] == [
            "queued",
            "running",
            "awaiting_approval",
            "running",
            "succeeded",
        ]
        assert all(s["duration_ms"] >= 0 for s in lines[-1]["states"][:-1])
        body = (await c.get(f"/v1/runs/{rid}/trace?format=json")).json()
        assert body["events"] == lines[1:-1]


async def test_events_replay_from_last_event_id(tmp_path):
    async with client(tmp_path) as c:
        rid = (await c.post("/v1/runs", json={"input": "hello", "stream": False})).json()["run_id"]
        full = sse((await c.get(f"/v1/runs/{rid}/events")).text)
        tail = sse((await c.get(f"/v1/runs/{rid}/events", headers={"Last-Event-ID": "2"})).text)
        assert tail == full[2:]


async def test_idempotency_header(tmp_path):
    async with client(tmp_path) as c:
        h = {"Idempotency-Key": "abc"}
        body = {"input": "hello", "stream": False}
        answers = await asyncio.gather(*(c.post("/v1/runs", json=body, headers=h) for _ in range(8)))
        assert len({a.json()["run_id"] for a in answers}) == 1
        assert sum(a.json()["created"] for a in answers) == 1
        assert (await c.post("/v1/runs", json={"input": "delete it"}, headers=h)).status_code == 409


async def test_metrics(tmp_path):
    async with client(tmp_path) as c:
        await c.post("/v1/runs", json={"input": "hello"})
        await c.post("/v1/runs", json={"input": "protected"})
        r = await c.get("/metrics")
        assert r.status_code == 200
        for line in (
            'run_total{status="succeeded"} 2.0',
            "run_success_rate 1.0",
            'step_latency_seconds_count{kind="model"} 3.0',
            'step_latency_quantile_seconds{kind="model",quantile="0.95"}',
            'token_usage_total{type="prompt"} 30.0',
            'policy_blocked_total{reason="policy",tool="write_file"} 1.0',
            "# TYPE schema_repair_total counter",
        ):
            assert line in r.text, line


async def test_dry_run_tools_are_acknowledged_not_executed(tmp_path):
    spec = {"type": "function", "function": {"name": "delete_file", "description": "", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}  # fmt: skip
    async with client(tmp_path) as c:
        (tmp_path / "ws" / "a.txt").write_text("x")
        r = (await c.post("/v1/runs", json={"input": "delete it", "tools": [spec], "stream": False})).json()
        assert r["status"] == "awaiting_approval" and r["dry_run"]
        r = (await c.post(f"/v1/runs/{r['run_id']}/approve", json={"approved": True})).json()
        assert r["status"] == "succeeded" and (tmp_path / "ws" / "a.txt").exists()
        bad = await c.post("/v1/runs", json={"input": "x", "tools": [{"nope": 1}]})
        assert bad.status_code == 422


async def test_api_keys_decide_the_role(tmp_path):
    keys = {"v-key": "viewer", "o-key": "operator"}
    async with client(tmp_path, api_keys=keys) as c:
        assert (await c.get("/v1/runs")).status_code == 401
        assert (await c.get("/v1/runs", headers={"X-API-Key": "wrong"})).status_code == 401
        viewer, operator = {"X-API-Key": "v-key"}, {"X-API-Key": "o-key"}
        r = await c.post("/v1/runs", json={"input": "delete it", "stream": False}, headers=viewer)
        assert r.json()["status"] == "succeeded" and r.json()["role"] == "viewer"  # denied, not asked
        r = await c.post("/v1/runs", json={"input": "delete it", "role": "operator"}, headers=viewer)
        assert r.status_code == 403
        r = (await c.post("/v1/runs", json={"input": "delete it", "stream": False}, headers=operator)).json()
        url = f"/v1/runs/{r['run_id']}/approve"
        assert (await c.post(url, json={"approved": True}, headers=viewer)).status_code == 403
        assert (await c.post(url, json={"approved": False}, headers=operator)).status_code == 200
        assert (await c.get("/metrics")).status_code == 200


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("GET", "/v1/runs/nope", None, 404),
        ("GET", "/v1/runs/nope/trace", None, 404),
        ("GET", "/v1/runs/nope/events", None, 404),
        ("POST", "/v1/runs/nope/approve", {"approved": True}, 404),
        ("POST", "/v1/runs", {"input": ""}, 422),
        ("POST", "/v1/runs", {"input": "x", "role": "root"}, 422),
        ("GET", "/healthz", None, 200),
        ("GET", "/readyz", None, 200),
        ("GET", "/", None, 200),
    ],
)
async def test_status_codes(tmp_path, method, path, body, status):
    async with client(tmp_path) as c:
        assert (await c.request(method, path, json=body)).status_code == status


async def test_overload_is_429(tmp_path):
    model = ScriptedModel({"hello": ["Hi."]}, delay_s=0.2)
    async with client(tmp_path, model=model, max_concurrent_runs=1, max_queued_runs=2) as c:
        body = {"input": "hello", "stream": False}
        codes = [
            r.status_code for r in await asyncio.gather(*(c.post("/v1/runs", json=body) for _ in range(12)))
        ]
        assert set(codes) == {200, 429} and codes.count(200) >= 2


async def test_sse_keep_alive_does_not_lose_events():
    async def slow():
        yield {"seq": 1, "type": "a"}
        await asyncio.sleep(0.08)
        yield {"seq": 2, "type": "b"}

    chunks = [c async for c in _sse(slow(), heartbeat_s=0.02)]
    assert chunks.count(": keep-alive\n\n") >= 2
    assert [c.split("\n")[0] for c in chunks if c.startswith("id")] == ["id: 1", "id: 2"]
