"""Durable run state: run records, event log, idempotency keys, tool ledger and leases.

Two backends with the same contract (tests run against both): SQLite for a single node, Redis for
several API replicas. Everything that must not race is one atomic operation here:

- create_run      one run per idempotency key
- transition      compare-and-set on the run status (two approvals: exactly one wins)
- ledger_begin    one execution per side effect
- acquire_lease   one worker drives a run
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

TERMINAL = ("succeeded", "failed", "cancelled")


class RunStore(Protocol):
    async def setup(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> bool: ...
    async def create_run(self, run: dict, idem_key: str | None) -> tuple[dict, bool]: ...
    async def get_run(self, run_id: str) -> dict | None: ...
    async def list_runs(self, limit: int = 50, status: Iterable[str] | None = None) -> list[dict]: ...
    async def transition(self, run_id: str, expected: Iterable[str], new: str, **fields: Any) -> bool: ...
    async def append_event(self, run_id: str, event: dict) -> int: ...
    async def get_events(self, run_id: str, after: int = 0) -> list[dict]: ...
    async def ledger_begin(self, run_id: str, key: str) -> dict | None: ...
    async def ledger_get(self, run_id: str, key: str) -> dict | None: ...
    async def ledger_finish(self, run_id: str, key: str, entry: dict) -> None: ...
    async def acquire_lease(self, run_id: str, owner: str, ttl_s: float) -> bool: ...
    async def release_lease(self, run_id: str, owner: str) -> None: ...


class SQLiteStore:
    """All statements run on one dedicated thread. An operation is one hop to that thread however many
    statements it needs, and operations cannot interleave, so each one is atomic within the process;
    BEGIN IMMEDIATE makes read-modify-write atomic across processes too."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._db: sqlite3.Connection
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="agentcore-sqlite")

    async def _do(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._thread, lambda: fn(self._db))

    async def setup(self) -> None:
        def connect() -> None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, isolation_level=None, timeout=5)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                    created_at REAL NOT NULL, idem_key TEXT UNIQUE, data TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at DESC);
                CREATE TABLE IF NOT EXISTS events(run_id TEXT, seq INTEGER, data TEXT NOT NULL,
                    PRIMARY KEY(run_id, seq)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS ledger(run_id TEXT, key TEXT, data TEXT NOT NULL,
                    PRIMARY KEY(run_id, key)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS leases(run_id TEXT PRIMARY KEY, owner TEXT, expires REAL);
            """)

        await asyncio.get_running_loop().run_in_executor(self._thread, connect)

    async def close(self) -> None:
        await self._do(lambda db: db.close())
        self._thread.shutdown(wait=False)

    async def ping(self) -> bool:
        return await self._do(lambda db: db.execute("SELECT 1").fetchone() == (1,))

    async def create_run(self, run: dict, idem_key: str | None) -> tuple[dict, bool]:
        def op(db: sqlite3.Connection) -> tuple[dict, bool]:
            cur = db.execute(
                "INSERT INTO runs VALUES(?,?,?,?,?) ON CONFLICT(idem_key) DO NOTHING",
                (run["run_id"], run["status"], run["created_at"], idem_key, _dump(run)),
            )
            if cur.rowcount == 1:
                return run, True
            row = db.execute("SELECT status, data FROM runs WHERE idem_key=?", (idem_key,)).fetchone()
            return _run(row), False

        return await self._do(op)

    async def get_run(self, run_id: str) -> dict | None:
        sql = "SELECT status, data FROM runs WHERE run_id=?"
        row = await self._do(lambda db: db.execute(sql, (run_id,)).fetchone())
        return _run(row) if row else None

    async def list_runs(self, limit: int = 50, status: Iterable[str] | None = None) -> list[dict]:
        status = list(status or [])
        where = f"WHERE status IN ({','.join('?' * len(status))})" if status else ""
        sql = f"SELECT status, data FROM runs {where} ORDER BY created_at DESC LIMIT ?"
        return [_run(r) for r in await self._do(lambda db: db.execute(sql, (*status, limit)).fetchall())]

    async def transition(self, run_id: str, expected: Iterable[str], new: str, **fields: Any) -> bool:
        expected = tuple(expected)

        def op(db: sqlite3.Connection) -> bool:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT status, data FROM runs WHERE run_id=?", (run_id,)).fetchone()
                ok = row is not None and row[0] in expected
                if ok:
                    data = {**json.loads(row[1]), **fields, "status": new, "updated_at": time.time()}
                    db.execute("UPDATE runs SET status=?, data=? WHERE run_id=?", (new, _dump(data), run_id))
                db.execute("COMMIT")
                return ok
            except BaseException:
                db.execute("ROLLBACK")
                raise

        return await self._do(op)

    async def append_event(self, run_id: str, event: dict) -> int:
        sql = (
            "INSERT INTO events SELECT ?, COALESCE(MAX(seq),0)+1, ? FROM events WHERE run_id=? RETURNING seq"
        )
        args = (run_id, _dump(event), run_id)
        return (await self._do(lambda db: db.execute(sql, args).fetchall()))[0][0]

    async def get_events(self, run_id: str, after: int = 0) -> list[dict]:
        sql = "SELECT seq, data FROM events WHERE run_id=? AND seq>? ORDER BY seq"
        rows = await self._do(lambda db: db.execute(sql, (run_id, after)).fetchall())
        return [{"seq": s, **json.loads(d)} for s, d in rows]

    async def ledger_begin(self, run_id: str, key: str) -> dict | None:
        def op(db: sqlite3.Connection) -> dict | None:
            cur = db.execute(
                "INSERT INTO ledger VALUES(?,?,?) ON CONFLICT(run_id, key) DO NOTHING",
                (run_id, key, _dump({"state": "started"})),
            )
            return None if cur.rowcount == 1 else _ledger(db, run_id, key)

        return await self._do(op)

    async def ledger_get(self, run_id: str, key: str) -> dict | None:
        return await self._do(lambda db: _ledger(db, run_id, key))

    async def ledger_finish(self, run_id: str, key: str, entry: dict) -> None:
        args = (run_id, key, _dump(entry))
        await self._do(lambda db: db.execute("INSERT OR REPLACE INTO ledger VALUES(?,?,?)", args))

    async def acquire_lease(self, run_id: str, owner: str, ttl_s: float) -> bool:
        """Take or renew the lease."""
        now = time.time()
        sql = (
            "INSERT INTO leases VALUES(?,?,?) ON CONFLICT(run_id) DO UPDATE SET owner=excluded.owner,"
            " expires=excluded.expires WHERE leases.owner=excluded.owner OR leases.expires<?"
        )
        args = (run_id, owner, now + ttl_s, now)
        return await self._do(lambda db: db.execute(sql, args).rowcount == 1)

    async def release_lease(self, run_id: str, owner: str) -> None:
        sql = "DELETE FROM leases WHERE run_id=? AND owner=?"
        await self._do(lambda db: db.execute(sql, (run_id, owner)))


def _run(row: tuple) -> dict:
    return {**json.loads(row[1]), "status": row[0]}


def _ledger(db: sqlite3.Connection, run_id: str, key: str) -> dict | None:
    row = db.execute("SELECT data FROM ledger WHERE run_id=? AND key=?", (run_id, key)).fetchone()
    return json.loads(row[0]) if row else None


class RedisStore:
    """Plain Redis commands only (no modules), so any Redis >= 6 works."""

    def __init__(self, client: Any, prefix: str = "agentcore"):
        self.r, self.p = client, prefix

    def _k(self, *parts: str) -> str:
        return ":".join((self.p, *parts))

    async def setup(self) -> None:
        await self.r.ping()

    async def close(self) -> None:
        await self.r.aclose()

    async def ping(self) -> bool:
        return bool(await self.r.ping())

    async def create_run(self, run: dict, idem_key: str | None) -> tuple[dict, bool]:
        # The record is written before the key is claimed: whoever finds the key also finds the run.
        await self.r.set(self._k("run", run["run_id"]), _dump(run))
        if idem_key and not await self.r.set(self._k("idem", idem_key), run["run_id"], nx=True):
            await self.r.delete(self._k("run", run["run_id"]))
            owner = _text(await self.r.get(self._k("idem", idem_key)))
            return await self.get_run(owner), False
        await self.r.zadd(self._k("runs"), {run["run_id"]: run["created_at"]})
        return run, True

    async def get_run(self, run_id: str) -> dict | None:
        raw = await self.r.get(self._k("run", run_id))
        return json.loads(raw) if raw else None

    async def list_runs(self, limit: int = 50, status: Iterable[str] | None = None) -> list[dict]:
        wanted, out, start = set(status or ()), [], 0
        while len(out) < limit:
            ids = await self.r.zrevrange(self._k("runs"), start, start + 199)
            if not ids:
                break
            start += len(ids)
            for raw in await self.r.mget([self._k("run", _text(i)) for i in ids]):
                run = json.loads(raw) if raw else None
                if run and (not wanted or run["status"] in wanted):
                    out.append(run)
        return out[:limit]

    async def transition(self, run_id: str, expected: Iterable[str], new: str, **fields: Any) -> bool:
        from redis.exceptions import WatchError

        key, expected = self._k("run", run_id), tuple(expected)
        while True:
            async with self.r.pipeline(transaction=True) as pipe:
                await pipe.watch(key)
                raw = await pipe.get(key)
                run = json.loads(raw) if raw else None
                if run is None or run["status"] not in expected:
                    return False
                pipe.multi()
                pipe.set(key, _dump({**run, **fields, "status": new, "updated_at": time.time()}))
                try:
                    await pipe.execute()
                    return True
                except WatchError:
                    continue  # somebody changed the run: look again

    async def append_event(self, run_id: str, event: dict) -> int:
        return await self.r.rpush(self._k("events", run_id), _dump(event))

    async def get_events(self, run_id: str, after: int = 0) -> list[dict]:
        raw = await self.r.lrange(self._k("events", run_id), after, -1)
        return [{"seq": after + i, **json.loads(e)} for i, e in enumerate(raw, 1)]

    async def ledger_begin(self, run_id: str, key: str) -> dict | None:
        k = self._k("ledger", run_id)
        if await self.r.hsetnx(k, key, _dump({"state": "started"})):
            return None
        return json.loads(await self.r.hget(k, key))

    async def ledger_get(self, run_id: str, key: str) -> dict | None:
        raw = await self.r.hget(self._k("ledger", run_id), key)
        return json.loads(raw) if raw else None

    async def ledger_finish(self, run_id: str, key: str, entry: dict) -> None:
        await self.r.hset(self._k("ledger", run_id), key, _dump(entry))

    async def acquire_lease(self, run_id: str, owner: str, ttl_s: float) -> bool:
        from redis.exceptions import WatchError

        key, ms = self._k("lease", run_id), int(ttl_s * 1000)
        if await self.r.set(key, owner, nx=True, px=ms):
            return True
        async with self.r.pipeline(transaction=True) as pipe:
            await pipe.watch(key)
            if _text(await pipe.get(key)) != owner:
                return False
            pipe.multi()
            pipe.set(key, owner, px=ms)
            try:
                await pipe.execute()
                return True
            except WatchError:
                return False

    async def release_lease(self, run_id: str, owner: str) -> None:
        from redis.exceptions import WatchError

        key = self._k("lease", run_id)
        async with self.r.pipeline(transaction=True) as pipe:
            await pipe.watch(key)
            if _text(await pipe.get(key)) == owner:
                pipe.multi()
                pipe.delete(key)
                try:
                    await pipe.execute()
                except WatchError:
                    pass


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _text(v: Any) -> Any:
    return v.decode() if isinstance(v, bytes) else v
