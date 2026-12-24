"""The runtime end to end, on both storage backends: loop, approval, recovery, concurrency."""

import asyncio
import json
import threading

import pytest

from agentcore.policy import PermissionPolicy, Role
from agentcore.resilience import TransientError
from agentcore.runtime import Conflict, Overloaded
from agentcore.tools import ToolRegistry
from tests.helpers import ScriptedModel, call, crash, pick, types


async def run(m, task, **kw):
    r, _ = await m.submit(task, **kw)
    return await asyncio.wait_for(m.wait(r["run_id"]), 10)


async def trace(m, r):
    return await m.store.get_events(r["run_id"])


async def test_multi_step_run(start, tmp_path):
    m = await start(
        {
            "t": [
                [call("write_file", path="a.txt", content="12")],
                [call("read_file", path="a.txt"), call("calculator", expression="12*3")],
                "It is 36.",
            ]
        }
    )
    r = await run(m, "t")
    assert r["status"] == "succeeded"
    assert r["result"] == {
        "answer": "It is 36.", "stop_reason": "answered", "steps": 3, "tool_calls": 3,
        "prompt_tokens": 30, "completion_tokens": 15,
    }  # fmt: skip
    assert (tmp_path / "ws" / "a.txt").read_text() == "12"
    ev = await trace(m, r)
    assert [e["seq"] for e in ev] == list(range(1, len(ev) + 1))
    assert [e["output"] for e in pick(ev, "tool_result")][0].startswith("Wrote 2")
    assert sorted(e["output"] for e in pick(ev, "tool_result"))[:2] == ["12", "36"]
    # results reach the model in call order, framed as data
    last = m.model.requests[-1]
    assert [x["content"] for x in last if x["role"] == "tool"][1:] == [
        "<data>\n12\n</data>",
        "<data>\n36\n</data>",
    ]


async def test_schema_repair_and_error_feedback(start):
    m = await start(
        {
            "t": [
                [call("read_file", file="a.txt")],  # wrong argument: goes back to the model
                [call("write_file", _raw='{"Path": "a.txt", "content": 5,}')],  # repaired
                "done",
            ]
        }
    )
    r = await run(m, "t")
    ev = await trace(m, r)
    assert "missing required argument(s): path" in pick(ev, "validation_error")[0]["error"]
    fix = pick(ev, "schema_repair")[0]
    assert fix["after"] == {"path": "a.txt", "content": "5"} and len(fix["repairs"]) == 3
    assert r["status"] == "succeeded"
    assert b'schema_repair_total{tool="write_file"} 1.0' in m.metrics.render()


async def test_gives_up_after_repeated_invalid_calls_and_step_limit(start):
    m = await start({"bad": [[call("nope")]] * 9, "loop": [[call("list_files")]] * 9}, max_steps=5)
    r = await run(m, "bad")
    assert (r["status"], r["result"]["stop_reason"], r["result"]["steps"]) == (
        "failed",
        "too_many_invalid_calls",
        3,
    )
    r = await run(m, "loop")
    assert (r["status"], r["result"]["stop_reason"], r["result"]["steps"]) == ("failed", "max_steps", 5)


async def test_denied_call_never_runs(start, tmp_path):
    m = await start({"t": [[call("write_file", path="protected/x", content="1")], "ok"]})
    r = await run(m, "t")
    ev = await trace(m, r)
    assert pick(ev, "policy_decision")[0]["decision"] == "deny"
    assert "tool_call" not in types(ev)
    assert not (tmp_path / "ws" / "protected").exists()
    assert "denied by the permission policy" in m.model.requests[-1][-1]["content"]


async def test_argument_review_completes_a_call_before_the_policy_sees_it(start):
    reg, ran = ToolRegistry(), []

    @reg.register
    def create_player(name: str, starting_level: int = 1) -> str:
        """Create a player."""
        ran.append((name, starting_level))
        return "created"

    task = "Create player Ada and set the starting level to 5"
    seen = []

    class Forgetful(ScriptedModel):
        async def chat(self, messages, tools):
            required = tools[0]["function"]["parameters"]["required"]
            seen.append(required)
            if len(messages) == 2:
                args = {"name": "Ada"} | ({"starting_level": "5"} if "starting_level" in required else {})
                self.script = {task: [[call("create_player", **args)], "done"]}
            return await super().chat(messages, tools)

    m = await start(model=Forgetful({}), tools=reg)
    r = await run(m, task)
    ev = await trace(m, r)
    assert ran == [("Ada", 5)] and seen == [["name"], ["name", "starting_level"], ["name"]]
    assert pick(ev, "policy_decision")[0]["args"] == {"name": "Ada", "starting_level": 5}
    assert "added" in m.model.requests[-1][-1]["content"]  # the model is told what actually ran
    assert r["result"]["prompt_tokens"] == 30
    ran.clear()
    m = await start(model=Forgetful({}), tools=reg, review_arguments=False)
    await run(m, task)
    assert ran == [("Ada", 1)]


# ---- human in the loop -------------------------------------------------------------------------


@pytest.mark.parametrize("approved", [True, False])
async def test_approval_pauses_and_resumes(start, tmp_path, approved):
    m = await start({"t": [[call("list_files"), call("delete_file", path="a.txt")], "finished"]})
    f = tmp_path / "ws" / "a.txt"
    f.write_text("x")
    r = await run(m, "t")
    assert r["status"] == "awaiting_approval" and f.exists()
    assert r["pending"]["calls"][0]["args"] == {"path": "a.txt"}
    assert "tool_call" not in types(await trace(m, r))  # nothing of this turn ran before the answer

    await m.approve(r["run_id"], approved, approver="ada", interrupt_id=r["pending"]["interrupt_id"])
    r = await m.wait(r["run_id"])
    assert r["status"] == "succeeded" and f.exists() is not approved
    ev = await trace(m, r)
    assert len(pick(ev, "reasoning")) == 2  # the model was not asked again for the paused turn
    assert pick(ev, "approval")[0]["approver"] == "ada"
    assert len(pick(ev, "tool_result")) == (2 if approved else 1)


async def test_per_call_decisions_default_to_no(start, tmp_path):
    m = await start({"t": [[call("delete_file", path=p) for p in ("a", "b", "c")], "ok"]})
    for p in "abc":
        (tmp_path / "ws" / p).write_text("x")
    r = await run(m, "t")
    with pytest.raises(ValueError, match="no pending call"):
        await m.approve(r["run_id"], {"call_9_9": True})
    await m.approve(r["run_id"], {"call_1_0": True, "call_1_1": False})
    await m.wait(r["run_id"])
    assert sorted(p.name for p in (tmp_path / "ws").iterdir()) == ["b", "c"]


async def test_concurrent_approvals_exactly_one_wins(start, tmp_path):
    m1 = await start({"t": [[call("delete_file", path="a")], "ok"]})
    m2 = await start({"t": [[call("delete_file", path="a")], "ok"]})  # a second replica
    (tmp_path / "ws" / "a").write_text("x")
    r = await run(m1, "t")
    answers = await asyncio.gather(
        *((m1 if i % 2 else m2).approve(r["run_id"], True) for i in range(10)), return_exceptions=True
    )
    assert sum(not isinstance(a, Exception) for a in answers) == 1
    assert all(isinstance(a, (dict, Conflict)) for a in answers)
    async with asyncio.timeout(3):  # below the lease TTL: the winner must not have to wait for it to expire
        r = await m1.wait(r["run_id"])
    assert r["status"] == "succeeded"
    assert len(pick(await trace(m1, r), "tool_result")) == 1


async def test_many_paused_runs_resume_independently(start, tmp_path):
    n = 20
    m = await start({f"t{i}": [[call("delete_file", path=f"f{i}")], f"answer {i}"] for i in range(n)})
    for i in range(n):
        (tmp_path / "ws" / f"f{i}").write_text("x")
    runs = await asyncio.gather(*(run(m, f"t{i}") for i in range(n)))
    assert {r["status"] for r in runs} == {"awaiting_approval"}
    await asyncio.gather(*(m.approve(r["run_id"], i % 2 == 0) for i, r in enumerate(runs)))
    done = await asyncio.gather(*(m.wait(r["run_id"]) for r in runs))
    assert [r["result"]["answer"] for r in done] == [f"answer {i}" for i in range(n)]
    assert {p.name for p in (tmp_path / "ws").iterdir()} == {f"f{i}" for i in range(n) if i % 2}


async def test_pause_survives_restart_and_other_replica_resumes(start, tmp_path):
    script = {"t": [[call("delete_file", path="a")], "ok"]}
    m1 = await start(script, lease_ttl_s=0.3)
    (tmp_path / "ws" / "a").write_text("x")
    r = await run(m1, "t")
    await crash(m1)
    m2 = await start(script, lease_ttl_s=0.3)
    await m2.approve(r["run_id"], True)
    r = await m2.wait(r["run_id"])
    assert r["status"] == "succeeded" and not (tmp_path / "ws" / "a").exists()
    assert len(m2.model.requests) == 1  # step 1 came from the checkpoint


# ---- crash recovery ------------------------------------------------------------------------------


async def until(cond, timeout=5):
    async with asyncio.timeout(timeout):
        while not cond():
            await asyncio.sleep(0.005)


async def test_crash_between_steps_resumes_from_checkpoint(start, tmp_path):
    script = {"t": [[call("write_file", path="a", content="1")], [call("read_file", path="a")], "ok"]}
    hang = ScriptedModel(script)
    original = hang.chat

    async def chat(messages, tools):
        if len(hang.requests) == 1:
            hang.requests.append([])
            await asyncio.sleep(60)
        return await original(messages, tools)

    hang.chat = chat
    m1 = await start(model=hang, lease_ttl_s=0.3)
    r, _ = await m1.submit("t")
    await until(lambda: len(hang.requests) == 2)
    await crash(m1)

    m2 = await start(script, lease_ttl_s=0.3)  # its recovery scan finds the run once the lease is old
    r = await asyncio.wait_for(m2.wait(r["run_id"]), 10)
    assert r["status"] == "succeeded" and r["result"]["steps"] == 3
    ev = await trace(m2, r)
    assert "recovered" in types(ev)
    assert len([e for e in pick(ev, "tool_result") if e["tool"] == "write_file"]) == 1
    assert len(m2.model.requests) == 2


async def test_crash_inside_a_side_effect_is_reported_not_repeated(start):
    effects = []
    entered, release = asyncio.Event(), asyncio.Event()

    def registry(block: bool):
        reg = ToolRegistry()

        async def pay(amount: int) -> str:
            """Pay."""
            effects.append(amount)
            if block:
                entered.set()
                await release.wait()
            return "paid"

        reg.register(pay)
        return reg

    script = {"t": [[call("pay", amount=5)], "I could not confirm the payment."]}
    m1 = await start(script, tools=registry(True), lease_ttl_s=0.3)
    r, _ = await m1.submit("t")
    await asyncio.wait_for(entered.wait(), 5)
    await crash(m1)
    m2 = await start(script, tools=registry(False), lease_ttl_s=0.3)
    r = await asyncio.wait_for(m2.wait(r["run_id"]), 10)
    assert effects == [5]  # not paid twice
    assert pick(await trace(m2, r), "tool_result")[0]["in_doubt"] is True
    assert "outcome is unknown" in m2.model.requests[-1][-1]["content"]


async def test_crash_after_approval_keeps_the_answer(start, tmp_path):
    script = {"t": [[call("delete_file", path="a")], "ok"]}
    m1 = await start(script, lease_ttl_s=0.3)
    (tmp_path / "ws" / "a").write_text("x")
    r = await run(m1, "t")
    m1._spawn = lambda *_: None  # the worker dies right after the answer was stored
    await m1.approve(r["run_id"], True)
    await crash(m1)
    m2 = await start(script, lease_ttl_s=0.3)
    r = await asyncio.wait_for(m2.wait(r["run_id"]), 10)
    assert r["status"] == "succeeded" and not (tmp_path / "ws" / "a").exists()


async def test_two_replicas_never_drive_the_same_run(start):
    script = {f"t{i}": [[call("write_file", path=f"f{i}", content="x")], "ok"] for i in range(10)}
    m1 = await start(model=ScriptedModel(script, delay_s=0.02))
    m2 = await start(model=ScriptedModel(script, delay_s=0.02))
    runs = [(await m1.submit(t))[0] for t in script]
    await asyncio.gather(*(m2.recover() for _ in range(5)))
    done = await asyncio.gather(*(m1.wait(r["run_id"]) for r in runs))
    assert {r["status"] for r in done} == {"succeeded"}
    assert len(m1.model.requests) + len(m2.model.requests) == 20  # two model calls per run in total
    for r in done:
        assert len(pick(await trace(m1, r), "tool_result")) == 1


# ---- failures, retries, duplicates -----------------------------------------------------------------


async def test_transient_model_errors_are_retried(start):
    model = ScriptedModel({"t": ["ok"]})
    model.failures["t"] = [TransientError("503"), ConnectionError("reset")]
    m = await start(model=model)
    r = await run(m, "t")
    assert r["status"] == "succeeded"
    assert [e["attempt"] for e in pick(await trace(m, r), "retry")] == [1, 2]


async def test_failed_run_can_be_retried_from_its_checkpoint(start, tmp_path):
    model = ScriptedModel({"t": [[call("write_file", path="a", content="1")], "ok"]})
    m = await start(model=model, retry_attempts=2)
    original = model.chat

    async def down_on_step_2(messages, tools):
        if len(model.requests) >= 1:
            raise TransientError("endpoint down")
        return await original(messages, tools)

    model.chat = down_on_step_2
    r = await run(m, "t")
    assert r["status"] == "failed" and "endpoint down" in r["error"]
    model.chat = original
    await m.retry(r["run_id"])
    r = await m.wait(r["run_id"])
    assert r["status"] == "succeeded"
    assert len(pick(await trace(m, r), "tool_result")) == 1  # step 1 was not repeated
    with pytest.raises(Conflict):
        await m.retry(r["run_id"])


async def test_open_circuit_fails_fast(start):
    model = ScriptedModel({"t": ["ok"]})
    model.failures["t"] = [TransientError("down")] * 50
    m = await start(model=model, breaker_threshold=3, retry_attempts=2)
    for _ in range(4):
        r = await run(m, "t")
    assert "CircuitOpenError" in r["error"]
    assert len(model.requests) == 3
    assert b'circuit_open_total{target="model"} 1.0' in m.metrics.render()


async def test_tool_timeout_and_tool_retry(start):
    reg, log = ToolRegistry(), []

    @reg.register(idempotent=True)
    async def flaky_read() -> str:
        """Read."""
        log.append("read")
        if log.count("read") < 3:
            raise ConnectionError("reset")
        return "value"

    @reg.register
    async def slow_write() -> str:
        """Write."""
        log.append("write")
        await asyncio.sleep(5)

    m = await start(
        {"t": [[call("flaky_read"), call("slow_write")], [call("slow_write")], "ok"]},
        tools=reg,
        step_timeout_s=0.1,
    )
    r = await run(m, "t")
    results = pick(await trace(m, r), "tool_result")
    assert {(e["tool"], e["ok"]) for e in results} == {("flaky_read", True), ("slow_write", False)}
    assert log.count("read") == 3
    assert log.count("write") == 1  # timed out: not retried, and the repeat is refused as in doubt
    assert results[-1]["in_doubt"] is True


async def test_duplicate_side_effects_run_once_but_sequences_are_respected(start):
    reg, log = ToolRegistry(), []

    @reg.register
    def write(x: str) -> str:
        """Write."""
        log.append(("write", x, threading.current_thread() is threading.main_thread()))
        return "ok"

    @reg.register
    def delete(x: str) -> str:
        """Delete."""
        log.append(("delete", x, False))
        return "ok"

    w, d = call("write", x="1"), call("delete", x="1")
    m = await start({"dup": [[w, w], [w], "ok"], "seq": [[w], [d], [w], "ok"]}, tools=reg)
    r = await run(m, "dup")
    assert log == [("write", "1", False)]  # once, and not on the event loop's thread
    assert [e.get("deduplicated", False) for e in pick(await trace(m, r), "tool_result")] == [
        False,
        True,
        True,
    ]
    log.clear()
    await run(m, "seq")
    assert [x[0] for x in log] == ["write", "delete", "write"]


async def test_failed_side_effect_may_be_tried_again(start, tmp_path):
    m = await start(
        {
            "t": [
                [call("delete_file", path="a")],
                [call("write_file", path="a", content="1")],
                [call("delete_file", path="a")],
                "ok",
            ]
        },
        default_role="free",
        roles={"free": Role("free", PermissionPolicy())},
    )
    r = await run(m, "t")
    assert [e["ok"] for e in pick(await trace(m, r), "tool_result")] == [False, True, True]


# ---- submission ---------------------------------------------------------------------------------------


async def test_idempotency_key(start):
    m1, m2 = await start({"t": ["ok"]}), await start({"t": ["ok"]})
    results = await asyncio.gather(
        *((m1 if i % 2 else m2).submit("t", idempotency_key="k") for i in range(12))
    )
    assert len({r["run_id"] for r, _ in results}) == 1
    assert sum(created for _, created in results) == 1
    await m1.wait(results[0][0]["run_id"])
    assert len(m1.model.requests) + len(m2.model.requests) == 1
    with pytest.raises(Conflict):
        await m1.submit("something else", idempotency_key="k")
    assert len(await m1.store.list_runs()) == 1


async def test_concurrency_limit_and_backpressure(start):
    gate = asyncio.Event()
    model = ScriptedModel({"t": ["ok"]})
    original = model.chat
    waiting = peak = 0

    async def chat(messages, tools):
        nonlocal waiting, peak
        waiting += 1
        peak = max(peak, waiting)
        await gate.wait()
        waiting -= 1
        return await original(messages, tools)

    model.chat = chat
    m = await start(model=model, max_concurrent_runs=4, max_queued_runs=8)
    results = await asyncio.gather(*(m.submit("t") for _ in range(20)), return_exceptions=True)
    runs = [r[0] for r in results if not isinstance(r, Exception)]
    assert len(runs) == 12 and sum(isinstance(r, Overloaded) for r in results) == 8  # 4 slots + 8 queued
    await until(lambda: waiting == 4)
    await asyncio.sleep(0.05)
    assert waiting == 4
    gate.set()
    done = await asyncio.gather(*(m.wait(r["run_id"]) for r in runs))
    assert {r["status"] for r in done} == {"succeeded"} and peak == 4
    await m.wait((await m.submit("t"))[0]["run_id"])  # there is room again


async def test_paused_runs_do_not_hold_worker_slots(start, tmp_path):
    m = await start({"p": [[call("delete_file", path="a")], "ok"], "q": ["ok"]}, max_concurrent_runs=1)
    assert (await run(m, "p"))["status"] == "awaiting_approval"
    assert (await run(m, "q"))["status"] == "succeeded"


async def test_cancel(start):
    m = await start(model=ScriptedModel({"t": ["ok"]}, delay_s=30))
    r, _ = await m.submit("t")
    await until(lambda: m.model.active == 1)
    assert await m.cancel(r["run_id"])
    await until(lambda: m.model.active == 0)
    r = await m.wait(r["run_id"])
    assert r["status"] == "cancelled" and not await m.cancel(r["run_id"])


async def test_long_history_is_compacted_for_the_model_only(start, tmp_path):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "big").write_text("y" * 3500)
    m = await start(
        {"t": [[call("read_file", path="big")] for _ in range(8)] + ["ok"]}, context_window_tokens=4500
    )
    r = await run(m, "t")
    ev = await trace(m, r)
    assert r["status"] == "succeeded" and pick(ev, "context_compacted")
    sent = max(len(json.dumps(q)) for q in m.model.requests)
    state = await m.graph.aget_state({"configurable": {"thread_id": r["run_id"]}})
    full = len(json.dumps(state.values["messages"]))
    assert sent < 13000 < 28000 < full
