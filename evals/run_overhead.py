"""Load test of the runtime itself: how much time does it add, and does it keep up under concurrency?

    python -m evals.run_overhead

The model here is a stub that sleeps for a fixed time and proposes scripted calls, so everything beyond
that sleep is the runtime: HTTP, validation, policy, checkpoints, event log, tool execution. This says
nothing about answer quality; evals/run_public_bench.py measures that with a real model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import httpx

from agentcore.api import create_app
from agentcore.config import Settings
from agentcore.llm import ModelReply, RawCall
from agentcore.metrics import percentile

STEPS = 3
OUT = Path(__file__).resolve().parent.parent / "results" / "runtime_overhead.json"


class StubModel:
    name = "stub"

    def __init__(self, delay_s: float):
        self.delay_s = delay_s

    async def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        await asyncio.sleep(self.delay_s)
        step = sum(m["role"] == "assistant" for m in messages)
        if step == STEPS - 1:
            return ModelReply("done", [], 100, 10)
        return ModelReply("", [RawCall("x", "calculator", json.dumps({"expression": f"{step}+1"}))], 100, 10)


async def level(concurrency: int, runs: int, delay_s: float) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = Settings(
            data_dir=tmp, workspace=f"{tmp}/ws", max_concurrent_runs=concurrency, max_queued_runs=runs
        )
        app = create_app(cfg, model=StubModel(delay_s))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t", timeout=None) as c,
        ):
            gate, latencies, ok = asyncio.Semaphore(concurrency), [], 0

            async def one(i: int) -> None:
                nonlocal ok
                async with gate:
                    t0 = time.perf_counter()
                    r = await c.post("/v1/runs", json={"input": f"task {i}", "stream": False})
                    latencies.append(time.perf_counter() - t0)
                    ok += r.json()["status"] == "succeeded"

            await one(-1)
            latencies.clear()
            ok, t0 = 0, time.perf_counter()
            await asyncio.gather(*(one(i) for i in range(runs)))
            wall = time.perf_counter() - t0
    ideal = STEPS * delay_s
    over = [(x - ideal) * 1000 / STEPS for x in latencies]
    return {
        "concurrency": concurrency,
        "runs": runs,
        "succeeded": ok,
        "runs_per_s": round(runs / wall, 1),
        "ideal_runs_per_s": round(concurrency / ideal, 1),
        "latency_p50_ms": round(percentile(latencies, 0.5) * 1000, 1),
        "latency_p95_ms": round(percentile(latencies, 0.95) * 1000, 1),
        "overhead_per_step_p50_ms": round(percentile(over, 0.5), 1),
        "overhead_per_step_p95_ms": round(percentile(over, 0.95), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay-ms", type=float, default=500, help="simulated model latency per call")
    a = ap.parse_args()
    levels = [asyncio.run(level(c, max(20, 4 * c), a.delay_ms / 1000)) for c in (1, 8, 32, 64)]
    report = {
        "note": "stub model with fixed latency; measures the runtime, not model quality",
        "store": "sqlite",
        "model_delay_ms": a.delay_ms,
        "steps_per_run": STEPS,
        "date": time.strftime("%Y-%m-%d"),
        "host": f"{platform.system()} {platform.release()}, {os.cpu_count()} logical CPUs, one process",
        "levels": levels,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
