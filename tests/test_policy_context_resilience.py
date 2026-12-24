import asyncio
import json

import pytest

from agentcore.context import ContextManager
from agentcore.policy import PermissionPolicy, load_roles
from agentcore.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    RetryPolicy,
    TransientError,
    guarded_call,
)

# ---- policy ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "action"),
    [
        ("write_file", {"path": "notes.txt"}, "allow"),
        ("write_file", {"path": "protected/a.txt"}, "deny"),
        ("write_file", {"path": "./x/../Protected//a.txt"}, "deny"),
        ("write_file", {"path": "protected./a.txt"}, "deny"),
        ("write_file", {"path": "protected\\a.txt"}, "deny"),
        ("delete_file", {"path": "notes.txt"}, "ask"),
        ("delete_file", {"path": "protected/a.txt"}, "deny"),
        ("read_file", {"path": "../secret"}, "deny"),
        ("read_file", {"path": "/etc/passwd"}, "deny"),
        ("read_file", {"path": "C:/Windows/x"}, "deny"),
        ("read_file", {"path": "a.txt"}, "allow"),
    ],
)
def test_operator_role(tool, args, action):
    assert load_roles()["operator"].policy.decide(tool, args).action == action


def test_viewer_denies_by_default():
    viewer = load_roles()["viewer"]
    assert viewer.policy.decide("write_file", {"path": "a"}).action == "deny"
    assert viewer.policy.decide("brand_new_tool", {}).action == "deny"
    assert viewer.policy.decide("read_file", {"path": "a"}).action == "allow"
    assert not viewer.can_approve


def test_path_rules_cover_source_and_destination():
    p = PermissionPolicy({"*(protected/*)": "deny"})
    assert p.decide("move", {"source": "a", "destination": "protected/a"}).action == "deny"


def test_workspace_boundary_applies_only_to_tools_that_run_here():
    p = PermissionPolicy({"rm": "ask", "*(/etc/*)": "deny"})
    assert p.decide("open", {"path": "/Volumes/x"}).action == "deny"
    assert p.decide("open", {"path": "/Volumes/x"}, workspace=False).action == "allow"
    assert p.decide("rm", {"path": "/Volumes/x"}, workspace=False).action == "ask"
    assert p.decide("open", {"path": "/var/../etc/passwd"}, workspace=False).action == "deny"


def test_deny_beats_ask_beats_allow_in_any_order():
    p = PermissionPolicy({"*": "allow", "x*": "deny", "xy": "ask"})
    assert p.decide("xy", {}).action == "deny"
    assert p.decide("xy", {}).rule == "x*"


def test_bad_rules_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        PermissionPolicy({"a": "maybe"})
    f = tmp_path / "roles.json"
    f.write_text(json.dumps({"intern": {"rules": {"read_*": "allow"}}}))
    assert load_roles(f)["intern"].policy.decide("write_file", {}).action == "deny"


# ---- context ---------------------------------------------------------------------------------


def conversation(turns: int, chars: int) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "the task"}]
    for i in range(turns):
        fn = {"name": "read_file", "arguments": json.dumps({"path": f"{i}.txt"})}
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{i}", "type": "function", "function": fn}],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": f"<data>\nfile {i} " + "x" * chars + "\n</data>",
            }
        )
    return msgs


def assert_pairs(messages):
    """Every tool result answers a call of the assistant message before it."""
    ids: set[str] = set()
    for m in messages:
        if m["role"] == "assistant":
            ids = {c["id"] for c in m.get("tool_calls") or []}
        if m["role"] == "tool":
            assert m["tool_call_id"] in ids


def test_short_context_is_unchanged():
    msgs = conversation(3, 100)
    assert ContextManager(16000).fit(msgs, []).messages is msgs


def test_old_results_are_shortened_first():
    msgs = conversation(6, 2000)
    c = ContextManager(3000, threshold=1.0).fit(msgs, [])
    assert c.digested == 4 and c.dropped_turns == 0
    assert c.after_tokens <= 3000 < c.before_tokens
    assert c.messages[-2:] == msgs[-2:] and c.messages[:2] == msgs[:2]
    assert_pairs(c.messages)


def test_then_old_turns_are_folded():
    msgs = conversation(60, 2000)
    original = json.dumps(msgs)
    c = ContextManager(4000, threshold=1.0).fit(msgs, [])
    assert c.dropped_turns > 30 and c.after_tokens <= 4000
    assert "read_file" in c.messages[2]["content"] and "file 0" in c.messages[2]["content"]
    assert_pairs(c.messages)
    assert json.dumps(msgs) == original  # the stored history is not touched


# ---- resilience ------------------------------------------------------------------------------

FAST = RetryPolicy(attempts=3, base_delay_s=0.001)


def flaky(errors: list[Exception]):
    calls = []

    async def fn():
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return "ok"

    return fn, calls


async def test_retry_then_success():
    fn, calls = flaky([TransientError("429"), ConnectionError("reset")])
    seen = []

    async def on_retry(attempt, e, delay):
        seen.append(attempt)

    out = await guarded_call(
        fn, name="m", timeout_s=1, retry=FAST, breaker=CircuitBreaker(), on_retry=on_retry
    )
    assert (out, len(calls), seen) == ("ok", 3, [1, 2])


async def test_permanent_errors_and_side_effects_are_not_retried():
    fn, calls = flaky([ValueError("no")])
    with pytest.raises(ValueError):
        await guarded_call(fn, name="m", timeout_s=1, retry=FAST, breaker=CircuitBreaker())
    fn2, calls2 = flaky([TransientError("x")])
    with pytest.raises(TransientError):
        await guarded_call(fn2, name="m", timeout_s=1, retry=FAST, breaker=CircuitBreaker(), retryable=False)
    assert len(calls) == len(calls2) == 1


async def test_timeout_names_the_step():
    with pytest.raises(TimeoutError, match="slow timed out after 0.01 s"):
        await guarded_call(
            lambda: asyncio.sleep(5),
            name="slow",
            timeout_s=0.01,
            retry=RetryPolicy(1),
            breaker=CircuitBreaker(),
        )


def test_backoff_grows_and_is_capped():
    p = RetryPolicy(base_delay_s=1, max_delay_s=8)
    for attempt, cap in [(1, 1), (2, 2), (3, 4), (4, 8), (9, 8)]:
        assert all(0 <= p.delay(attempt) <= cap for _ in range(50))
    assert p.delay(1, retry_after=6) == 6
    assert p.delay(1, retry_after=600) == 8


async def test_breaker_opens_and_recovers():
    now = [0.0]
    b = CircuitBreaker(threshold=2, cooldown_s=10, clock=lambda: now[0])
    opened = []

    async def attempt(errors):
        fn, calls = flaky(errors)
        try:
            await guarded_call(
                fn, name="m", timeout_s=1, retry=RetryPolicy(1), breaker=b, on_open=lambda: opened.append(1)
            )
        finally:
            attempt.calls = len(calls)

    for _ in range(2):
        with pytest.raises(TransientError):
            await attempt([TransientError("down")])
    assert b.state == "open" and opened == [1]
    with pytest.raises(CircuitOpenError):
        await attempt([])
    assert attempt.calls == 0  # refused without calling
    now[0] = 11
    assert b.state == "half_open"
    b.before_call()
    with pytest.raises(CircuitOpenError):  # only one trial at a time
        b.before_call()
    b.release()
    with pytest.raises(TransientError):
        await attempt([TransientError("still down")])
    assert b.state == "open"
    now[0] = 22
    await attempt([])
    assert b.state == "closed"


async def test_application_errors_do_not_open_the_breaker():
    b = CircuitBreaker(threshold=1)
    fn, _ = flaky([FileNotFoundError("x")])
    with pytest.raises(FileNotFoundError):
        await guarded_call(fn, name="t", timeout_s=1, retry=FAST, breaker=b)
    assert b.state == "closed"
