"""Shared test helpers: a scripted model and small tool sets."""

from __future__ import annotations

import asyncio
import json

from agentcore.config import Settings
from agentcore.llm import ModelReply, RawCall
from agentcore.runtime import RunManager


def call(name: str, /, _raw: str | None = None, **args) -> tuple[str, str]:
    return name, json.dumps(args) if _raw is None else _raw


class ScriptedModel:
    """Replies from a function of the conversation, so concurrent runs do not share a queue.

    script: {task: [reply, ...]}; a reply is a str (final answer), a list of call(...) or an exception.
    The reply index is the number of assistant messages so far.
    """

    name = "scripted"

    def __init__(self, script: dict[str, list], delay_s: float = 0.0):
        self.script, self.delay_s = script, delay_s
        self.requests: list[list[dict]] = []
        self.active = self.peak = 0
        self.failures: dict[str, list[Exception]] = {}

    async def chat(self, messages, tools) -> ModelReply:
        self.requests.append(messages)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay_s)
            task = next(m["content"] for m in messages if m["role"] == "user")
            if self.failures.get(task):
                raise self.failures[task].pop(0)
            reply = self.script[task][sum(m["role"] == "assistant" for m in messages)]
        finally:
            self.active -= 1
        if isinstance(reply, str):
            return ModelReply(reply, [], 10, 5)
        return ModelReply("", [RawCall(f"x{i}", n, a) for i, (n, a) in enumerate(reply)], 10, 5)


def settings(tmp_path, **kw) -> Settings:
    base = {
        "data_dir": str(tmp_path / "data"),
        "workspace": str(tmp_path / "ws"),
        "retry_base_delay_s": 0.001,
        "step_timeout_s": 5.0,
        "lease_ttl_s": 5.0,
    }
    return Settings(**{**base, **kw})


async def crash(manager: RunManager) -> None:
    """Stop driving without any clean-up a real crash would not do: leases stay, statuses stay."""

    async def nothing(*_):
        return None

    manager.store.release_lease = nothing
    for t in [manager._recovery, *manager._tasks.values()]:
        t.cancel()
    await asyncio.gather(manager._recovery, *manager._tasks.values(), return_exceptions=True)


def types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def pick(events: list[dict], type_: str) -> list[dict]:
    return [e for e in events if e["type"] == type_]
