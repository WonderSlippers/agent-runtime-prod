# AgentCore Runtime

An async service that runs tool-calling LLM agents the way production needs them: durable, bounded, auditable
and interruptible. A run survives a crash of its worker, waits days for a human answer without holding a
thread, never applies the same side effect twice, and leaves a trace you can replay.

FastAPI · LangGraph · SQLite or Redis · MCP · Prometheus · any OpenAI-compatible model

```mermaid
flowchart LR
    C[Client] -->|"POST /v1/runs (SSE)"| API[FastAPI gateway<br/>auth, idempotency, backpressure]
    H[Human] -->|"POST /approve"| API
    API --> RM[Run manager<br/>slots, leases, recovery]
    subgraph G[LangGraph state machine, one checkpoint per node]
        direction LR
        M[model] --> V[validate<br/>+ repair] --> R[review<br/>arguments] --> A[authorize<br/>allow / ask / deny]
        A -->|ask| I[[interrupt<br/>human approval]] --> X
        A --> X[execute<br/>tool ledger] --> M
        V --> A
    end
    RM --> G
    M <-->|"retry, timeout,<br/>circuit breaker"| LLM[(OpenAI-compatible<br/>model endpoint)]
    X <--> T[Local tools]
    X <-->|stdio / SSE / HTTP| MCP[MCP servers]
    G --> S[(SQLite or Redis<br/>checkpoints, events, ledger, leases)]
    S --> UI[Trace replay UI]
    G --> P["/metrics"]
```

## Benchmark

<!-- bench:start -->
320 tasks from the public [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
v4 (stratified sample, 40 from each of 8 single-turn categories). Same model (`Qwen2.5-1.5B-Instruct`), prompt, tools and
greedy decoding in all three configurations; only the runtime around the model changes.

| | (a) Baseline | (b) + Self-heal & retry | (c) Full runtime |
|---|---|---|---|
| **Accuracy** (official AST checker) | **69.7%** (223/320) | **71.6%** (229/320) | **74.7%** (239/320) |
| Argument error rate | 16.2% | 15.0% | 13.8% |
| Schema-invalid calls dispatched | 4.3% (18/415) | 0.0% (0/407) | 0.0% (0/407) |
| Latency P50 / P95 per task | 1.89 s / 5.62 s | 1.97 s / 6.06 s | 3.89 s / 16.83 s |
| Tokens per task (prompt + completion) | 559 + 58 | 607 + 65 | 1216 + 126 |
| Model calls per task | 1.00 | 1.07 | 1.98 |

Baseline to full runtime: **+5.0 points** (95% CI +2.8 to +7.5, McNemar p = 3e-05), 16 tasks fixed and none broken.

- (b) gains 1.9 points by stopping malformed calls before they reach a tool. All 6 fixed tasks are ones where no tool
  should have been called; error feedback did not rescue any task that needed a call.
- (c) gains another 3.1 points from the argument review, which asks once more for a value the user gave and the model left out.
- The price of (c) is 2.2 times the tokens and 3 times the P95 latency, mostly because it also generates the final
  answer that (a) and (b) skip.

These numbers compare the configurations with each other, not with leaderboard positions. Method and limits:
[docs/BENCHMARK.md](docs/BENCHMARK.md). All numbers: [results/public_bench.md](results/public_bench.md); every call of
every run: [results/public_bench_runs.jsonl](results/public_bench_runs.jsonl).
<!-- bench:end -->

## Trace replay

![A finished run: model and tool time, the approval pause, and the call the policy blocked](docs/screenshots/trace.png)

![A paused run waiting for a human decision](docs/screenshots/approval.png)

Both show real runs of the service with the benchmark model: deleting an old export needs an approval, deleting a
protected file is refused, listing files is allowed.

Open `http://localhost:8000/` for the runs of a server, or open `agentcore/static/trace.html` from disk and load a
trace file; [docs/example_trace.jsonl](docs/example_trace.jsonl) is one.

## Quick start

```bash
pip install -r requirements.lock -e ".[dev]"
export AGENTCORE_LLM_BASE_URL=https://api.example.com/v1 AGENTCORE_LLM_MODEL=your-model AGENTCORE_LLM_API_KEY=...
python -m agentcore                 # http://127.0.0.1:8000, state in ./data (SQLite)
```

With Redis in containers: `docker compose up --build`. For a local model on a GPU:
`pip install -e ".[bench]"`, then `python serving/local_openai_server.py`.

```bash
curl -N localhost:8000/v1/runs -H 'content-type: application/json' -H 'idempotency-key: 42' \
     -d '{"input": "Delete tmp/old.log and tell me what is left."}'
# event: reasoning ... event: policy_decision {"decision": "ask"} ... event: interrupt

curl localhost:8000/v1/runs/$RUN_ID/approve -H 'content-type: application/json' -d '{"approved": true}'
curl localhost:8000/v1/runs/$RUN_ID/trace     # JSONL: every event, then the time spent in each state
```

| Endpoint | |
|---|---|
| `POST /v1/runs` | Start a run. Streams events as SSE until it ends or pauses; `"stream": false` waits and returns JSON. `Idempotency-Key` makes retries safe. `tools` replaces the server's tools with client-declared ones that are checked and traced but not executed. |
| `POST /v1/runs/{id}/approve` | Answer a pause: `approved` for all calls or `decisions` per call. Calls nobody mentions are rejected. |
| `GET /v1/runs/{id}/trace` | JSONL trace and state timeline (`?format=json` for one document) |
| `GET /v1/runs/{id}/events` | SSE from any point (`Last-Event-ID`), across pauses |
| `POST /v1/runs/{id}/cancel`, `/retry` | Stop a run; continue a failed one from its last checkpoint |
| `GET /metrics`, `/healthz`, `/readyz` | Prometheus metrics, liveness, readiness |

Configuration is environment variables with the prefix `AGENTCORE_`; [agentcore/config.py](agentcore/config.py)
lists all of them. Roles are JSON ([config/roles.example.json](config/roles.example.json)); MCP servers too:
`AGENTCORE_MCP_SERVERS='{"notes": {"command": ["python", "mcp_servers/notes_server.py"]}}'`.

## What it guarantees, and how

| Problem | Mechanism |
|---|---|
| Worker dies mid-run | Every graph node ends in a checkpoint. A lease with a heartbeat marks who drives a run; when it expires, another worker continues from the checkpoint. |
| Crash between a side effect and its record | The ledger entry is written before the tool starts. If it has no result after a crash, a tool that is not idempotent is **not** run again: the model is told the outcome is unknown. |
| Model repeats itself | The same side effect proposed again in the same or the next acting turn returns the stored result. Write, delete, write is not a repeat and runs. |
| Two people approve at once | Approval is a compare-and-set on the run status, stored in one step with the answer. One wins, the others get 409, and a crash right after cannot lose the answer. |
| Malformed calls | Unambiguous mistakes are repaired against the schema (types, enum spelling, argument-name spelling, broken JSON). Anything else goes back to the model with what was expected. |
| Model leaves out something the user said | On the first turn, optional arguments that the request seems to specify are asked for once more. Only values found in the request are accepted, and existing arguments never change. |
| Tool or path not allowed | Rules on tool names and normalised paths, per role; deny beats ask beats allow. The policy sees the final arguments, so nothing can change after the decision. With API keys, the key decides the role. |
| Slow or failing dependency | Per-attempt timeout, exponential backoff with full jitter that honours `Retry-After`, one circuit breaker per dependency. Tools with side effects are never retried automatically. |
| Traffic spike | Bounded worker slots and queue, then 429 with `Retry-After`. Paused runs hold no slot. |
| Long history | Old tool results are shortened, then old turns folded into one line each. Only the copy sent to the model is compacted; the checkpoint keeps everything. |

`/metrics` exposes `run_total`, `run_success_rate`, `step_latency_seconds` (histogram, plus exact P50/P95 in
`step_latency_quantile_seconds`), `token_usage_total`, `policy_blocked_total`, `schema_repair_total`, and counters for
retries, open circuits, duplicates, approvals and compactions.

## Tests

`python -m pytest -n 4` runs 143 tests in about 15 seconds without a GPU. The runtime tests run twice, on SQLite and
on Redis: 20 paused runs resumed concurrently, ten simultaneous approvals from two replicas, crashes between
steps, inside a side effect and right after an approval. Locally Redis is `fakeredis`; the CI workflow also has
a job against a real Redis server and one that starts the compose stack.

## Limits

- Exactly-once for side effects is impossible in general. The runtime gives at-most-once for tools that are not
  idempotent and reports the uncertain case.
- A Python thread cannot be killed: a synchronous tool that times out stops counting, but its thread runs on.
- SQLite is for one node. In a single process the runtime itself becomes the bottleneck at some tens of
  concurrent steps per second ([results/runtime_overhead.json](results/runtime_overhead.json)); beyond that, use Redis and replicas.
- All API keys of a deployment see all its runs; there is no per-tenant isolation.

## Licence

MIT. `evals/vendor` and `evals/data` come from the Berkeley Function Calling Leaderboard (Apache-2.0).
