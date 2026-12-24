"""HTTP / SSE API."""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .policy import Role
from .runtime import Conflict, Overloaded, RunManager

STATIC = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    input: str = Field(min_length=1, max_length=200_000)
    stream: bool = Field(True, description="SSE stream of events; false waits for the end or a pause")
    role: str | None = Field(None, description="Only without API keys; otherwise the key decides")
    tools: list[dict] | None = Field(
        None,
        max_length=128,
        description="OpenAI-format tool definitions, checked and traced but only "
        "acknowledged, never executed (dry run). Replaces the server's tools for this run.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequest(BaseModel):
    approved: bool | None = Field(None, description="One answer for all pending calls")
    decisions: dict[str, bool] | None = Field(None, description="call_id -> answer")
    interrupt_id: str | None = None
    approver: str = "anonymous"
    reason: str = ""
    stream: bool = False


def caller(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> Role | None:
    """The role of the API key, or None when the deployment has no keys configured."""
    manager: RunManager = request.app.state.manager
    if not manager.cfg.api_keys:
        return None
    for key, role in manager.cfg.api_keys.items():
        if x_api_key and hmac.compare_digest(key.encode(), x_api_key.encode()):
            return manager.roles[role]
    raise HTTPException(401, "missing or unknown X-API-Key")


Caller = Annotated[Role | None, Depends(caller)]


def create_app(settings: Settings | None = None, **manager_args: Any) -> FastAPI:
    settings = settings or Settings.from_env()
    manager = RunManager(settings, **manager_args)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            await manager.start()
            yield
        finally:
            await manager.stop()

    app = FastAPI(title="AgentCore Runtime", version=__version__, lifespan=lifespan)
    app.state.manager = manager

    async def get_run(run_id: str) -> dict:
        run = await manager.store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "unknown run")
        return run

    def stream(run_id: str, after: int = 0, until_pause: bool = True) -> StreamingResponse:
        # The run is driven by its own task: a client that disconnects does not stop it and can
        # reconnect with Last-Event-ID.
        return StreamingResponse(
            _sse(manager.events(run_id, after, until_pause)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Run-Id": run_id},
        )

    @app.post("/v1/runs")
    async def create(
        body: RunRequest, who: Caller, idempotency_key: Annotated[str | None, Header(max_length=200)] = None
    ) -> Response:
        if who and body.role and body.role != who.name:
            raise HTTPException(403, "the role is determined by the API key")
        try:
            run, created = await manager.submit(
                body.input,
                role=who.name if who else body.role,
                tools=body.tools,
                idempotency_key=idempotency_key,
                metadata=body.metadata,
            )
        except Overloaded as e:
            raise HTTPException(429, str(e), headers={"Retry-After": "5"}) from e
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        except (ValueError, KeyError, AttributeError, TypeError) as e:
            raise HTTPException(422, f"invalid request: {e}") from e
        if body.stream:
            return stream(run["run_id"])
        run = await manager.wait(run["run_id"])
        return JSONResponse(_public(run) | {"created": created}, headers={"X-Run-Id": run["run_id"]})

    @app.get("/v1/runs")
    async def list_runs(_: Caller, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
        return [_public(r) for r in await manager.store.list_runs(limit)]

    @app.get("/v1/runs/{run_id}")
    async def read(run_id: str, _: Caller) -> dict:
        return _public(await get_run(run_id))

    @app.get("/v1/runs/{run_id}/events")
    async def follow(
        run_id: str, _: Caller, last_event_id: Annotated[int, Header(ge=0)] = 0
    ) -> StreamingResponse:
        await get_run(run_id)
        return stream(run_id, last_event_id, until_pause=False)

    @app.post("/v1/runs/{run_id}/approve")
    async def approve(run_id: str, body: ApprovalRequest, who: Caller) -> Response:
        if who and not who.can_approve:
            raise HTTPException(403, f"role {who.name!r} may not approve")
        if (body.approved is None) == (body.decisions is None):
            raise HTTPException(422, "send either 'approved' or 'decisions'")
        before = await get_run(run_id)
        seen = len(await manager.store.get_events(run_id))
        try:
            await manager.approve(
                run_id,
                body.decisions if body.approved is None else body.approved,
                approver=who.name if who else body.approver,
                interrupt_id=body.interrupt_id,
                reason=body.reason,
            )
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if body.stream:
            return stream(before["run_id"], seen)
        return JSONResponse(_public(await manager.wait(run_id)))

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel(run_id: str, _: Caller) -> dict:
        await get_run(run_id)
        if not await manager.cancel(run_id):
            raise HTTPException(409, "the run has already ended")
        return _public(await get_run(run_id))

    @app.post("/v1/runs/{run_id}/retry", status_code=202)
    async def retry(run_id: str, _: Caller) -> dict:
        await get_run(run_id)
        try:
            await manager.retry(run_id)
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        return _public(await get_run(run_id))

    @app.get("/v1/runs/{run_id}/trace")
    async def trace(run_id: str, _: Caller, format: str = "jsonl") -> Response:
        run = await get_run(run_id)
        events = await manager.store.get_events(run_id)
        timeline = _timeline(events)
        if format == "json":
            return JSONResponse({"run": _public(run), "timeline": timeline, "events": events})
        lines = [{"type": "run", **_public(run)}, *events, {"type": "timeline", "states": timeline}]
        return PlainTextResponse(
            "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
            media_type="application/x-ndjson",
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(manager.metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz() -> dict:
        try:
            await asyncio.wait_for(manager.store.ping(), 2)
        except Exception as e:
            raise HTTPException(503, f"store unavailable: {type(e).__name__}") from e
        return {"status": "ready", "model_circuit": manager.deps.breaker("model").state}

    @app.get("/", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(
            STATIC / "trace.html", media_type="text/html", headers={"Cache-Control": "no-cache"}
        )

    return app


def _public(run: dict) -> dict:
    out = {k: v for k, v in run.items() if k not in ("fingerprint", "resume", "tools")}
    out["dry_run"] = bool(run["tools"])
    return out


def _timeline(events: list[dict]) -> list[dict]:
    """How long the run was in each state."""
    changes = [e for e in events if e["type"] == "status"]
    out = []
    for i, e in enumerate(changes):
        end = changes[i + 1]["ts"] if i + 1 < len(changes) else None
        out.append(
            {
                "status": e["status"],
                "from": e["ts"],
                "to": end,
                "duration_ms": round((end - e["ts"]) * 1000, 1) if end else None,
            }
        )
    return out


async def _sse(events: AsyncIterator[dict], heartbeat_s: float = 15) -> AsyncIterator[str]:
    """Server-sent events, with a comment line now and then so proxies keep the connection open."""
    source = events.__aiter__()
    pending: asyncio.Future | None = None
    try:
        while True:
            pending = pending or asyncio.ensure_future(source.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=heartbeat_s)
            if not done:
                yield ": keep-alive\n\n"
                continue
            try:
                e = pending.result()
            except StopAsyncIteration:
                return
            finally:
                pending = None
            yield f"id: {e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
    finally:
        if pending:
            pending.cancel()
