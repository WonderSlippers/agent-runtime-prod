"""RunManager: starts, drives, pauses, resumes and recovers runs.

State lives in the store and the checkpointer, never only in this object. Any replica can answer an
approval, and a run whose worker died is picked up by recover() from its last checkpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langgraph.types import Command

from .builtin_tools import register_builtin_tools
from .config import Settings
from .context import ContextManager
from .graph import GraphDeps, build_graph, initial_state
from .llm import ChatModel, OpenAICompatModel
from .mcp_client import MCPServer
from .metrics import Metrics
from .policy import Role, load_roles
from .resilience import RetryPolicy
from .store import TERMINAL, RedisStore, RunStore, SQLiteStore
from .tools import ToolRegistry, dry_run_registry

log = logging.getLogger("agentcore")


class Overloaded(Exception):
    """The queue is full; the caller should back off (HTTP 429)."""


class Conflict(Exception):
    """The run is not in a state that allows this (HTTP 409)."""


class LeaseLost(Exception):
    pass


class RunManager:
    def __init__(
        self,
        settings: Settings,
        *,
        model: ChatModel | None = None,
        tools: ToolRegistry | None = None,
        roles: dict[str, Role] | None = None,
        redis: Any = None,
    ):
        self.cfg = settings
        self.model = model
        self.tools = tools
        self.roles = roles or load_roles(settings.roles_file or None)
        self.metrics = Metrics()
        self.worker = uuid.uuid4().hex[:12]
        self.store: RunStore
        self._redis = redis
        self._slots = asyncio.Semaphore(settings.max_concurrent_runs)
        self._admitting = 0  # accepted by submit(), not yet spawned
        self._waiting: set[asyncio.Task] = set()  # spawned, no worker slot yet
        self._running = 0
        self._tasks: dict[str, asyncio.Task] = {}
        self._signals: dict[str, asyncio.Event] = {}
        self._resolved: dict[str, tuple[ToolRegistry, Role]] = {}
        self._mcp: list[MCPServer] = []
        self._stack = AsyncExitStack()
        self._recovery: asyncio.Task | None = None

    # ---- lifecycle -----------------------------------------------------------------------------

    async def start(self) -> None:
        cfg = self.cfg
        if cfg.default_role not in self.roles:
            raise ValueError(f"default role {cfg.default_role!r} is not defined")
        if unknown := set(cfg.api_keys.values()) - set(self.roles):
            raise ValueError(f"API keys refer to undefined roles: {sorted(unknown)}")
        if self.model is None:
            self.model = OpenAICompatModel(
                cfg.llm_base_url,
                cfg.llm_model,
                cfg.llm_api_key,
                timeout_s=cfg.step_timeout_s,
                max_tokens=cfg.llm_max_tokens,
            )
        if cfg.redis_url or self._redis is not None:
            from redis.asyncio import Redis

            from .redis_checkpoint import AsyncRedisCheckpointer

            client = self._redis if self._redis is not None else Redis.from_url(cfg.redis_url)
            self.store, checkpointer = RedisStore(client), AsyncRedisCheckpointer(client)
        else:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
            self.store = SQLiteStore(Path(cfg.data_dir) / "runs.db")
            checkpointer = await self._stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(Path(cfg.data_dir) / "checkpoints.db"))
            )
            await checkpointer.setup()
            # WAL with NORMAL survives a process crash; only a power cut can lose the last commits
            await checkpointer.conn.execute("PRAGMA synchronous=NORMAL")
        await self.store.setup()
        if self.tools is None:
            self.tools = ToolRegistry()
            register_builtin_tools(self.tools, cfg.workspace)
        for name, spec in cfg.mcp_servers.items():
            server = MCPServer(name, **spec)
            await server.start(self.tools)
            self._mcp.append(server)
        self.deps = GraphDeps(
            model=self.model,
            store=self.store,
            metrics=self.metrics,
            context=ContextManager(cfg.context_window_tokens),
            emit=self.emit,
            resolve=self._resolve,
            retry=RetryPolicy(cfg.retry_attempts, cfg.retry_base_delay_s),
            step_timeout_s=cfg.step_timeout_s,
            max_steps=cfg.max_steps,
            review_arguments=cfg.review_arguments,
            breaker_threshold=cfg.breaker_threshold,
            breaker_cooldown_s=cfg.breaker_cooldown_s,
        )
        self.graph = build_graph(self.deps, checkpointer)
        await self.recover()
        self._recovery = asyncio.create_task(self._recover_forever())

    async def stop(self) -> None:
        """Runs in flight are left in status "running"; the next start or another replica resumes them."""
        tasks = [t for t in (self._recovery, *self._tasks.values()) if t]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for server in self._mcp:
            await server.stop()
        if hasattr(self.model, "aclose"):
            await self.model.aclose()
        await self.store.close()
        await self._stack.aclose()

    # ---- public operations ---------------------------------------------------------------------

    async def submit(
        self,
        task: str,
        *,
        role: str | None = None,
        tools: list[dict] | None = None,
        idempotency_key: str | None = None,
        metadata: dict | None = None,
    ) -> tuple[dict, bool]:
        """Create a run and start it. Returns (run, created); created is False for a repeated key."""
        role = role or self.cfg.default_role
        if role not in self.roles:
            raise ValueError(f"unknown role {role!r}")
        if tools:
            dry_run_registry(tools)  # reject malformed or duplicate definitions before storing them
        body = json.dumps([task, role, tools], sort_keys=True, ensure_ascii=False)
        print_ = hashlib.sha256(body.encode()).hexdigest()
        now = time.time()
        run = {
            "run_id": f"run_{uuid.uuid4().hex[:20]}",
            "status": "queued",
            "input": task,
            "role": role,
            "tools": tools,
            "metadata": metadata or {},
            "fingerprint": print_,
            "created_at": now,
            "updated_at": now,
            "pending": None,
            "resume": None,
            "result": None,
            "error": None,
        }
        # Checked and reserved without an await in between, so a burst cannot slip past the limit.
        load = self._admitting + len(self._waiting) + self._running
        if load >= self.cfg.max_concurrent_runs + self.cfg.max_queued_runs:
            raise Overloaded(f"{load} runs are already queued or running")
        self._admitting += 1
        try:
            run, created = await self.store.create_run(run, idempotency_key)
            if not created:
                if run["fingerprint"] != print_:
                    raise Conflict("this idempotency key was already used with a different request")
                return run, False
            await self.emit(run["run_id"], "status", status="queued", input=task, role=role)
            self._spawn(run["run_id"])
            return run, True
        finally:
            self._admitting -= 1

    async def approve(
        self,
        run_id: str,
        decisions: dict[str, bool] | bool,
        *,
        approver: str = "anonymous",
        interrupt_id: str | None = None,
        reason: str = "",
    ) -> dict:
        """Answer a paused run. Exactly one of several concurrent answers wins."""
        run = await self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        pending = run["pending"]
        if run["status"] != "awaiting_approval" or not pending:
            raise Conflict(f"run is {run['status']}, not awaiting approval")
        if interrupt_id and interrupt_id != pending["interrupt_id"]:
            raise Conflict("this approval refers to an earlier interrupt")
        ids = [c["call_id"] for c in pending["calls"]]
        if isinstance(decisions, bool):
            decisions = dict.fromkeys(ids, decisions)
        if unknown := set(decisions) - set(ids):
            raise ValueError(f"no pending call with id {sorted(unknown)}")
        answer = {i: decisions.get(i) is True for i in ids}  # a call nobody mentioned is not approved
        # The answer is stored in the same atomic step that ends the pause, so a crash right after
        # this line cannot lose it: recover() replays it into the graph.
        won = await self.store.transition(
            run_id,
            ["awaiting_approval"],
            "running",
            pending=None,
            resume={"interrupt_id": pending["interrupt_id"], "answer": answer},
        )
        if not won:
            raise Conflict("another approval was faster")
        for approved in answer.values():
            self.metrics.approvals.labels("approved" if approved else "rejected").inc()
            if not approved:
                self.metrics.blocked.labels("any", "human").inc()
        await self.emit(
            run_id,
            "approval",
            interrupt_id=pending["interrupt_id"],
            decisions=answer,
            approver=approver,
            reason=reason,
        )
        await self.emit(run_id, "status", status="running")
        self._spawn(run_id)
        return await self.store.get_run(run_id)

    async def cancel(self, run_id: str) -> bool:
        ok = await self.store.transition(
            run_id, ["queued", "running", "awaiting_approval"], "cancelled", pending=None
        )
        if ok:
            if task := self._tasks.get(run_id):
                task.cancel()
            self.metrics.run_finished("cancelled")
            await self.emit(run_id, "status", status="cancelled")
        return ok

    async def retry(self, run_id: str) -> None:
        """Continue a run that failed on an error (e.g. the model endpoint was down) from its last
        checkpoint. Finished steps are not repeated."""
        run = await self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run["status"] != "failed" or not run["error"]:
            raise Conflict("only runs that failed on an error can be retried")
        if not await self.store.transition(run_id, ["failed"], "running", error=None, result=None):
            raise Conflict("the run was already picked up")
        await self.emit(run_id, "status", status="running", retried=True)
        self._spawn(run_id)

    async def events(self, run_id: str, after: int = 0, until_pause: bool = False) -> AsyncIterator[dict]:
        """Live event stream. Replays from `after`, then follows the run to its end (or next pause)."""
        while True:
            signal = self._signals.setdefault(
                run_id, asyncio.Event()
            )  # taken before reading: no lost wake-up
            batch = await self.store.get_events(run_id, after)
            for i, e in enumerate(batch):
                after = e["seq"]
                yield e
                # A status is final only if nothing follows it (a failed run may have been retried).
                last = i == len(batch) - 1
                if (
                    last
                    and e["type"] == "status"
                    and (e["status"] in TERMINAL or (until_pause and e["status"] == "awaiting_approval"))
                ):
                    return
            try:  # the timeout covers events written by another replica
                await asyncio.wait_for(signal.wait(), 0.5)
            except TimeoutError:
                pass

    async def wait(self, run_id: str) -> dict:
        """Until the run ends or pauses."""
        async for _ in self.events(run_id, until_pause=True):
            pass
        return await self.store.get_run(run_id)

    async def emit(self, run_id: str, type_: str, **data: Any) -> None:
        await self.store.append_event(run_id, {"type": type_, "ts": time.time(), **data})
        if signal := self._signals.pop(run_id, None):
            signal.set()

    # ---- driving -------------------------------------------------------------------------------

    async def _resolve(self, run_id: str) -> tuple[ToolRegistry, Role]:
        if run_id not in self._resolved:
            run = await self.store.get_run(run_id)
            tools = dry_run_registry(run["tools"]) if run["tools"] else self.tools
            self._resolved[run_id] = (tools, self.roles[run["role"]])
        return self._resolved[run_id]

    def _spawn(self, run_id: str) -> None:
        previous = self._tasks.get(run_id)
        task = asyncio.create_task(self._drive(run_id, previous), name=run_id)
        self._tasks[run_id] = task
        self._waiting.add(task)
        self.metrics.waiting.set(len(self._waiting))

        def done(t: asyncio.Task) -> None:
            self._left_queue(t)  # also covers a task cancelled before it started
            if self._tasks.get(run_id) is t:
                del self._tasks[run_id]
            if not t.cancelled() and t.exception():
                log.error("driver of %s crashed", run_id, exc_info=t.exception())

        task.add_done_callback(done)

    async def _drive(self, run_id: str, previous: asyncio.Task | None) -> None:
        if previous and not previous.done():  # the driver that paused the run is still cleaning up
            await asyncio.wait([previous])
        await self._slots.acquire()
        self._running += 1
        self._left_queue(asyncio.current_task())
        try:
            if not await self._take_lease(run_id):
                return  # another worker is on it; if that one dies, recover() takes over
            self.metrics.active.inc()
            try:
                await self._with_heartbeat(run_id)
            finally:
                self.metrics.active.dec()
                self._resolved.pop(run_id, None)
                await self.store.release_lease(run_id, self.worker)
        finally:
            self._running -= 1
            self._slots.release()

    def _left_queue(self, task: asyncio.Task | None) -> None:
        self._waiting.discard(task)
        self.metrics.waiting.set(len(self._waiting))

    async def _take_lease(self, run_id: str, patience_s: float = 2.0) -> bool:
        """An approval can arrive here while the replica that paused the run is still letting go of
        it, so a taken lease is tried again for a moment instead of waiting for it to expire."""
        deadline = time.monotonic() + patience_s
        while not await self.store.acquire_lease(run_id, self.worker, self.cfg.lease_ttl_s):
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)
        return True

    async def _with_heartbeat(self, run_id: str) -> None:
        work = asyncio.create_task(self._advance(run_id))

        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(self.cfg.lease_ttl_s / 3)
                if not await self.store.acquire_lease(run_id, self.worker, self.cfg.lease_ttl_s):
                    raise LeaseLost(run_id)

        beat = asyncio.create_task(heartbeat())
        try:
            await asyncio.wait({work, beat}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (work, beat):
                t.cancel()
            await asyncio.gather(work, beat, return_exceptions=True)
        if not work.cancelled() and work.exception():
            raise work.exception()

    async def _advance(self, run_id: str) -> None:
        run = await self.store.get_run(run_id)
        if run is None or run["status"] not in ("queued", "running"):
            return
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 6 * self.cfg.max_steps + 8}
        if run["status"] == "queued":
            if not await self.store.transition(run_id, ["queued"], "running"):
                return
            await self.emit(run_id, "status", status="running")
        try:
            # The checkpoint alone decides where to go on, so first start, approval, retry and crash
            # recovery are one code path.
            snapshot = await self.graph.aget_state(config)
            waiting = [i.value for t in snapshot.tasks for i in t.interrupts]
            graph_input: Any = None  # continue from the last checkpoint
            if waiting:
                resume = run["resume"]
                if not resume or resume["interrupt_id"] != waiting[0]["interrupt_id"]:
                    await self._pause(run_id, waiting[0])  # died between checkpoint and status change
                    return
                graph_input = Command(resume=resume["answer"])
            elif not snapshot.values:
                graph_input = initial_state(run["input"])
            elif not snapshot.next:
                await self._finish(run_id, snapshot.values)  # died after the last checkpoint
                return
            state = await self.graph.ainvoke(graph_input, config)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("run %s failed: %s", run_id, e)
            error = f"{type(e).__name__}: {e}"
            if await self.store.transition(run_id, ["running"], "failed", error=error):
                self.metrics.run_finished("failed")
                await self.emit(run_id, "error", error=error)
                await self.emit(run_id, "status", status="failed", reason="error")
            return
        if state.get("__interrupt__"):
            await self._pause(run_id, state["__interrupt__"][0].value)
        else:
            await self._finish(run_id, state)

    async def _pause(self, run_id: str, pending: dict) -> None:
        if await self.store.transition(run_id, ["running"], "awaiting_approval", pending=pending):
            await self.emit(run_id, "interrupt", **pending)
            await self.emit(run_id, "status", status="awaiting_approval")

    async def _finish(self, run_id: str, s: dict) -> None:
        ok = s["stop_reason"] == "answered"
        result = {
            "answer": s["final_answer"],
            "stop_reason": s["stop_reason"],
            "steps": s["step"],
            "tool_calls": s.get("tool_calls", 0),
            "prompt_tokens": s.get("prompt_tokens", 0),
            "completion_tokens": s.get("completion_tokens", 0),
        }
        status = "succeeded" if ok else "failed"
        if await self.store.transition(run_id, ["running"], status, result=result):
            self.metrics.run_finished(status)
            await self.emit(run_id, "status", status=status, reason=s["stop_reason"], result=result)

    # ---- recovery ------------------------------------------------------------------------------

    async def recover(self) -> list[str]:
        """Pick up runs nobody is driving: their worker crashed or was shut down."""
        found = []
        for run in await self.store.list_runs(limit=1000, status=["queued", "running"]):
            run_id = run["run_id"]
            if run_id in self._tasks:
                continue
            # Taking the lease here is only a cheap test; _drive takes it again as the owner.
            if await self.store.acquire_lease(run_id, self.worker, self.cfg.lease_ttl_s):
                await self.emit(run_id, "recovered", worker=self.worker)
                self._spawn(run_id)
                found.append(run_id)
        return found

    async def _recover_forever(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.lease_ttl_s)
            try:
                await self.recover()
            except Exception:
                log.exception("recovery scan failed")
