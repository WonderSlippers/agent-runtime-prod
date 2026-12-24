"""Prometheus metrics. One registry per app instance, so tests and replicas do not share state."""

from __future__ import annotations

from collections import deque

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)


class Metrics:
    def __init__(self, window: int = 1000):
        r = self.registry = CollectorRegistry()
        self.runs = Counter("run", "Finished runs", ["status"], registry=r)  # exposed as run_total
        self.success_rate = Gauge(
            "run_success_rate", "succeeded / (succeeded + failed) since start", registry=r
        )
        self.active = Gauge("runs_active", "Runs being driven by this process", registry=r)
        self.waiting = Gauge("runs_queued", "Runs waiting for a worker slot", registry=r)
        self.step_latency = Histogram(
            "step_latency_seconds", "Latency of one step", ["kind"], buckets=BUCKETS, registry=r
        )
        self.quantiles = Gauge(
            "step_latency_quantile_seconds",
            f"Exact quantile over the last {window} steps of this process",
            ["kind", "quantile"],
            registry=r,
        )
        self.tokens = Counter("token_usage", "Tokens reported by the model endpoint", ["type"], registry=r)
        self.blocked = Counter("policy_blocked", "Tool calls refused", ["tool", "reason"], registry=r)
        self.repairs = Counter("schema_repair", "Calls repaired against their schema", ["tool"], registry=r)
        self.completed = Counter(
            "argument_completed",
            "Calls completed with an argument the model had left out",
            ["tool"],
            registry=r,
        )
        self.invalid = Counter("schema_invalid", "Calls sent back to the model", registry=r)
        self.retries = Counter("retry", "Retries after transient errors", ["target"], registry=r)
        self.breaker = Counter("circuit_open", "Times a circuit breaker opened", ["target"], registry=r)
        self.compactions = Counter("context_compaction", "Model calls with a compacted context", registry=r)
        self.dedup = Counter("tool_dedup", "Duplicate side effects not executed again", ["tool"], registry=r)
        self.approvals = Counter("approval", "Human decisions", ["decision"], registry=r)
        self._window: dict[str, deque[float]] = {}
        self._size = window
        self._done = {"succeeded": 0, "failed": 0}

    def observe_step(self, kind: str, seconds: float) -> None:
        self.step_latency.labels(kind).observe(seconds)
        self._window.setdefault(kind, deque(maxlen=self._size)).append(seconds)

    def run_finished(self, status: str) -> None:
        self.runs.labels(status).inc()
        if status in self._done:
            self._done[status] += 1
            self.success_rate.set(self._done["succeeded"] / sum(self._done.values()))

    def render(self) -> bytes:
        for kind, values in self._window.items():
            data = sorted(values)
            for q in (0.5, 0.95):
                self.quantiles.labels(kind, str(q)).set(percentile(data, q))
        return generate_latest(self.registry)


def percentile(data: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not data:
        return 0.0
    data = sorted(data)
    pos = (len(data) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)
