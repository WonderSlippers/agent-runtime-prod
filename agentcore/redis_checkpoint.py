"""LangGraph checkpointer on plain Redis (hashes and sorted sets, no RediSearch / RedisJSON).

Same data model as LangGraph's SQLite saver: one entry per checkpoint plus the pending writes of the
step that follows it. Only the async interface is implemented; the runtime uses nothing else.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


def _s(v: Any) -> Any:
    return v.decode() if isinstance(v, bytes) else v


class AsyncRedisCheckpointer(BaseCheckpointSaver[str]):
    def __init__(self, client: Any, prefix: str = "agentcore"):
        super().__init__()
        self.r, self.p = client, prefix

    def _index(self, thread: str, ns: str) -> str:
        return f"{self.p}:ckpt:{thread}:{ns}:index"

    def _ckpt(self, thread: str, ns: str, cid: str) -> str:
        return f"{self.p}:ckpt:{thread}:{ns}:{cid}"

    def _writes(self, thread: str, ns: str, cid: str) -> str:
        return f"{self.p}:ckpt:{thread}:{ns}:{cid}:writes"

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        c = config["configurable"]
        thread, ns = str(c["thread_id"]), c.get("checkpoint_ns", "")
        cid = get_checkpoint_id(config)
        if not cid:
            # all scores are 0, so the order is lexicographic, and checkpoint ids sort by time
            latest = await self.r.zrevrange(self._index(thread, ns), 0, 0)
            if not latest:
                return None
            cid = _s(latest[0])
        return await self._load(thread, ns, cid)

    async def _load(self, thread: str, ns: str, cid: str) -> CheckpointTuple | None:
        raw = {_s(k): v for k, v in (await self.r.hgetall(self._ckpt(thread, ns, cid))).items()}
        if not raw:
            return None
        writes = []
        for field, meta in (await self.r.hgetall(self._writes(thread, ns, cid))).items():
            field = _s(field)
            if field.endswith("|v"):
                continue
            task_id, idx = field.rsplit("|", 1)
            channel, type_ = json.loads(meta)
            blob = await self.r.hget(self._writes(thread, ns, cid), field + "|v")
            writes.append((task_id, int(idx), channel, self.serde.loads_typed((type_, blob))))
        writes.sort(key=lambda w: (w[0], w[1]))

        def cfg(i: str) -> RunnableConfig:
            return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": i}}

        parent = _s(raw["parent"])
        return CheckpointTuple(
            cfg(cid),
            self.serde.loads_typed((_s(raw["type"]), raw["checkpoint"])),
            json.loads(raw["metadata"]),
            cfg(parent) if parent else None,
            [(t, ch, v) for t, _, ch, v in writes],
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            raise NotImplementedError("listing across threads is not supported")
        c = config["configurable"]
        thread, ns = str(c["thread_id"]), c.get("checkpoint_ns", "")
        stop = get_checkpoint_id(before) if before else None
        n = 0
        for cid in map(_s, await self.r.zrevrange(self._index(thread, ns), 0, -1)):
            if stop and cid >= stop:
                continue
            item = await self._load(thread, ns, cid)
            if item is None or any(item.metadata.get(k) != v for k, v in (filter or {}).items()):
                continue
            yield item
            n += 1
            if limit is not None and n >= limit:
                return

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = config["configurable"]
        thread, ns, cid = str(c["thread_id"]), c.get("checkpoint_ns", ""), checkpoint["id"]
        type_, blob = self.serde.dumps_typed(checkpoint)
        meta = json.dumps(get_checkpoint_metadata(config, metadata), ensure_ascii=False)
        async with self.r.pipeline(transaction=True) as pipe:  # entry and index become visible together
            pipe.hset(
                self._ckpt(thread, ns, cid),
                mapping={
                    "type": type_,
                    "checkpoint": blob,
                    "metadata": meta,
                    "parent": c.get("checkpoint_id") or "",
                },
            )
            pipe.zadd(self._index(thread, ns), {cid: 0})
            await pipe.execute()
        return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}}

    async def aput_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = ""
    ) -> None:
        c = config["configurable"]
        key = self._writes(str(c["thread_id"]), c.get("checkpoint_ns", ""), str(c["checkpoint_id"]))
        # Special channels (interrupt, resume, error) may be rewritten; ordinary writes are first-wins.
        overwrite = all(ch in WRITES_IDX_MAP for ch, _ in writes)
        async with self.r.pipeline(transaction=True) as pipe:
            for i, (channel, value) in enumerate(writes):
                field = f"{task_id}|{WRITES_IDX_MAP.get(channel, i)}"
                type_, blob = self.serde.dumps_typed(value)
                put = pipe.hset if overwrite else pipe.hsetnx
                put(key, field, json.dumps([channel, type_]))
                put(key, field + "|v", blob)
            await pipe.execute()

    async def adelete_thread(self, thread_id: str) -> None:
        async for key in self.r.scan_iter(match=f"{self.p}:ckpt:{thread_id}:*"):
            await self.r.delete(key)
