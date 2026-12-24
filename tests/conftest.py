import os

import pytest_asyncio

from agentcore.runtime import RunManager
from tests.helpers import ScriptedModel, settings


async def redis_client():
    """fakeredis by default; a real server when TEST_REDIS_URL is set (CI does this)."""
    if url := os.environ.get("TEST_REDIS_URL"):
        from redis.asyncio import Redis

        client = Redis.from_url(url)
        await client.flushdb()
        return client
    from fakeredis import FakeAsyncRedis

    return FakeAsyncRedis()


@pytest_asyncio.fixture(params=["sqlite", "redis"])
async def start(request, tmp_path):
    """Factory for started RunManagers. Managers of one test share their storage, like replicas do."""
    managers, shared = [], None
    if request.param == "redis":
        shared = await redis_client()
        close, shared.aclose = shared.aclose, _noop

    async def make(script=None, model=None, tools=None, roles=None, **cfg):
        m = RunManager(
            settings(tmp_path, **cfg),
            model=model or ScriptedModel(script or {}),
            tools=tools,
            roles=roles,
            redis=shared,
        )
        await m.start()
        managers.append(m)
        return m

    yield make
    for m in managers:
        await m.stop()
    if shared is not None:
        await close()


async def _noop(*_, **__):
    return None
