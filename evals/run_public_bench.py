"""Ablation on a frozen BFCL v4 subset (see evals/bfcl.py), scored with the official AST checker.

    python serving/local_openai_server.py --port 8001            # or any OpenAI-compatible endpoint
    python -m evals.run_public_bench --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-1.5B-Instruct
    python -m evals.run_public_bench --report-only               # rebuild the tables from the raw runs

Same model, system prompt, tools and greedy decoding in all three configurations:

  baseline   one model call; every tool call the server parsed is dispatched as it is
  selfheal   + schema validation, argument repair, error feedback (2 more attempts), retry, circuit breaker
  full       the whole service through its HTTP API: LangGraph loop, checkpoints, policy, approval,
             duplicate suppression, context management

What counts is the set of calls that would have reached a tool. The three configurations of one sample run
back to back in rotating order, so that other load on the machine hits all of them alike.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import random
import sys
import tempfile
import time
from pathlib import Path

import httpx
import jsonschema

from agentcore.api import create_app
from agentcore.config import Settings
from agentcore.graph import SYSTEM_PROMPT
from agentcore.llm import OpenAICompatModel, parse_arguments, recover_text_calls
from agentcore.metrics import percentile
from agentcore.policy import PermissionPolicy, Role
from agentcore.resilience import CircuitBreaker, RetryPolicy, guarded_call
from agentcore.tools import dry_run_registry
from evals import bfcl

CONFIGS = ("baseline", "selfheal", "full")
RESULTS = bfcl.ROOT / "results"
# Tools whose name says they change something need an approval. BFCL's tools cannot be executed, so the
# harness plays the human and always approves: this measures the cost of the pause, not its benefit.
SIDE_EFFECTS = (
    "*delete*",
    "*remove*",
    "*cancel*",
    "*send*",
    "*transfer*",
    "*pay*",
    "*book*",
    "*order*",
    "*update*",
    "*create*",
    "*set_*",
)
BENCH_ROLE = Role("bench", PermissionPolicy(dict.fromkeys(SIDE_EFFECTS, "ask")), can_approve=True)


def _outcome(calls, prompt, completion, model_calls, seconds, **extra) -> dict:
    return {
        "calls": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "model_calls": model_calls,
        "latency_s": round(seconds, 4),
        **extra,
    }


def _messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": bfcl.task_text(row)}]


async def baseline(model: OpenAICompatModel, row: dict) -> dict:
    t0 = time.perf_counter()
    reply = await model.chat(_messages(row), bfcl.openai_tools(row))
    calls = []
    for c in reply.tool_calls:
        try:
            args = json.loads(c.arguments)
        except json.JSONDecodeError:
            args = c.arguments
        calls.append({"name": c.name, "args": args})
    return _outcome(
        calls, reply.prompt_tokens, reply.completion_tokens, 1, time.perf_counter() - t0, text=reply.content
    )


async def selfheal(model: OpenAICompatModel, row: dict, breaker: CircuitBreaker, attempts: int = 3) -> dict:
    t0, specs = time.perf_counter(), bfcl.openai_tools(row)
    tools, messages = dry_run_registry(specs), _messages(row)
    accepted, prompt, completion, repairs, rejected = [], 0, 0, 0, 0
    for attempt in range(1, attempts + 1):
        reply = await guarded_call(
            lambda m=messages: model.chat(m, specs),
            name="model",
            timeout_s=120,
            retry=RetryPolicy(),
            breaker=breaker,
        )
        prompt, completion = prompt + reply.prompt_tokens, completion + reply.completion_tokens
        content, raw = reply.content, reply.tool_calls
        if not raw and "<tool_call>" in content:
            content, raw = recover_text_calls(content)
        feedback = []
        for i, c in enumerate(raw):
            parsed, fix = parse_arguments(c.arguments)
            v = tools.validate(c.name, parsed) if parsed is not None else None
            if v and v.args is not None:
                accepted.append({"name": c.name, "args": v.args})
                repairs += bool(fix or v.repairs)
                feedback.append('<data>\n{"status": "ok"}\n</data>')
            else:
                rejected += 1
                feedback.append(f"Error: {v.error if v else 'the arguments are not valid JSON'}")
            raw[i].id = f"call_{attempt}_{i}"
        if not any(f.startswith("Error") for f in feedback):
            break
        messages = messages + [
            {
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in raw
                ],
            },
            *(
                {"role": "tool", "tool_call_id": c.id, "content": f}
                for c, f in zip(raw, feedback, strict=True)
            ),
        ]
    return _outcome(
        accepted, prompt, completion, attempt, time.perf_counter() - t0, repairs=repairs, rejected=rejected
    )


async def full(client: httpx.AsyncClient, row: dict) -> dict:
    t0 = time.perf_counter()
    r = await client.post(
        "/v1/runs", json={"input": bfcl.task_text(row), "tools": bfcl.openai_tools(row), "stream": False}
    )
    r.raise_for_status()
    run, approvals = r.json(), 0
    while run["status"] == "awaiting_approval":
        approvals += len(run["pending"]["calls"])
        r = await client.post(
            f"/v1/runs/{run['run_id']}/approve", json={"approved": True, "approver": "bench"}
        )
        r.raise_for_status()
        run = r.json()
    seconds = time.perf_counter() - t0
    events = (await client.get(f"/v1/runs/{run['run_id']}/trace", params={"format": "json"})).json()["events"]
    if run["error"]:
        raise RuntimeError(run["error"])

    def pick(kind: str) -> list[dict]:
        return [e for e in events if e["type"] == kind]

    calls = [{"name": e["tool"], "args": e["args"]} for e in pick("tool_call")]
    reviews = pick("argument_review")
    model_s = sum(e["duration_ms"] for e in pick("reasoning") + reviews) / 1000
    res = run["result"]
    return _outcome(
        calls,
        res["prompt_tokens"],
        res["completion_tokens"],
        res["steps"] + len(reviews),
        seconds,
        repairs=len(pick("schema_repair")),
        rejected=len(pick("validation_error")),
        approvals=approvals,
        reviews=len(reviews),
        completed=sum(len(e["added"]) for e in reviews),
        deduplicated=sum(bool(e.get("deduplicated")) for e in pick("tool_result")),
        compactions=len(pick("context_compacted")),
        stop_reason=res["stop_reason"],
        runtime_overhead_ms=round((seconds - model_s) * 1000, 2),
    )


def schema_valid(row: dict, call: dict) -> bool:
    """Strict check of a dispatched call against its tool definition; no repair."""
    spec = {t["function"]["name"]: t["function"]["parameters"] for t in bfcl.openai_tools(row)}.get(
        call["name"]
    )
    if spec is None or not isinstance(call["args"], dict):
        return False
    try:
        jsonschema.validate(call["args"], {**spec, "additionalProperties": False})
    except jsonschema.ValidationError:
        return False
    except jsonschema.SchemaError:  # a few BFCL definitions carry invalid keywords: check the names only
        return set(spec.get("required", [])) <= set(call["args"]) <= set(spec.get("properties", {}))
    return True


async def run(args: argparse.Namespace, raw_path: Path) -> None:
    rows = bfcl.load(args.split)
    per = len(rows) // len(bfcl.CATEGORIES)  # round robin, so an interrupted run is still balanced
    rows = [rows[c * per + i] for i in range(per) for c in range(len(bfcl.CATEGORIES))][:: args.stride]
    done = set()
    if raw_path.exists():
        done = {
            (r["id"], r["config"]) for r in map(json.loads, raw_path.read_text(encoding="utf-8").splitlines())
        }
    model = OpenAICompatModel(args.base_url, args.model, args.api_key, timeout_s=300)
    breaker = CircuitBreaker()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings = Settings(
            llm_base_url=args.base_url,
            llm_model=args.model,
            llm_api_key=args.api_key,
            data_dir=tmp,
            workspace=f"{tmp}/ws",
            default_role="bench",
            step_timeout_s=300,
        )
        app = create_app(settings, roles={"bench": BENCH_ROLE})
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://bench", timeout=None
            ) as client,
        ):
            await baseline(model, rows[0])  # warm-up, not recorded
            for i, row in enumerate(rows):
                for config in CONFIGS[i % 3 :] + CONFIGS[: i % 3]:
                    if (row["id"], config) in done:
                        continue
                    if config == "baseline":
                        out = await baseline(model, row)
                    elif config == "selfheal":
                        out = await selfheal(model, row, breaker)
                    else:
                        out = await full(client, row)
                    rec = {
                        "id": row["id"],
                        "category": row["category"],
                        "config": config,
                        **bfcl.score(row, out["calls"]),
                        "schema_invalid": sum(not schema_valid(row, c) for c in out["calls"]),
                        **out,
                    }
                    with raw_path.open("a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (i + 1) % 20 == 0:
                    print(f"{i + 1}/{len(rows)}", flush=True)
    await model.aclose()


# ---- report --------------------------------------------------------------------------------------


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p-value for b fixed and c broken samples."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n) if n else 1.0


def diff_ci(a: list[bool], b: list[bool], reps: int = 5000) -> list[float]:
    rng, d = random.Random(0), [int(y) - int(x) for x, y in zip(a, b, strict=True)]
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(reps))
    return [round(means[int(reps * q)], 4) for q in (0.025, 0.975)]


# Checker verdicts about an argument (missing, unexpected, wrong type or value) of the right function
_ARG = (
    "type_error",
    "value_error",
    "missing_required",
    "unexpected_param",
    "missing_optional",
    "dict_checker",
)


def summarise(raw_path: Path) -> dict:
    recs = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    by = {c: {r["id"]: r for r in recs if r["config"] == c} for c in CONFIGS}
    ids = [i for i in by["baseline"] if all(i in by[c] for c in CONFIGS)]
    out: dict = {"samples": len(ids), "configs": {}, "comparisons": {}}
    for c in CONFIGS:
        rs = [by[c][i] for i in ids]
        need = [r for r in rs if "irrelevance" not in r["category"]]
        calls = sum(len(r["calls"]) for r in rs)
        lat = [r["latency_s"] for r in rs]
        cats = {}
        for cat in bfcl.CATEGORIES:
            sub = [r["valid"] for r in rs if r["category"] == cat]
            cats[cat] = round(sum(sub) / len(sub), 4) if sub else None
        out["configs"][c] = {
            "accuracy": round(sum(r["valid"] for r in rs) / len(rs), 4),
            "correct": sum(r["valid"] for r in rs),
            "accuracy_by_category": cats,
            "argument_error_rate": round(
                sum(any(k in r["error_type"] for k in _ARG) for r in need) / len(need), 4
            ),
            "schema_invalid_call_rate": round(sum(r["schema_invalid"] for r in rs) / max(calls, 1), 4),
            "schema_invalid_calls": sum(r["schema_invalid"] for r in rs),
            "dispatched_calls": calls,
            "latency_p50_s": round(percentile(lat, 0.5), 3),
            "latency_p95_s": round(percentile(lat, 0.95), 3),
            "prompt_tokens_avg": round(sum(r["prompt_tokens"] for r in rs) / len(rs), 1),
            "completion_tokens_avg": round(sum(r["completion_tokens"] for r in rs) / len(rs), 1),
            "model_calls_avg": round(sum(r["model_calls"] for r in rs) / len(rs), 3),
            "repaired_calls": sum(r.get("repairs", 0) for r in rs),
            "rejected_calls": sum(r.get("rejected", 0) for r in rs),
        }
        errors: dict[str, int] = {}
        for r in rs:
            if not r["valid"]:
                errors[r["error_type"]] = errors.get(r["error_type"], 0) + 1
        out["configs"][c]["errors"] = dict(sorted(errors.items(), key=lambda kv: -kv[1]))
    f = [by["full"][i] for i in ids]
    out["configs"]["full"] |= {
        "approvals": sum(r["approvals"] for r in f),
        "argument_reviews": sum(r["reviews"] for r in f),
        "calls_completed_by_review": sum(r["completed"] for r in f),
        "deduplicated_calls": sum(r["deduplicated"] for r in f),
        "context_compactions": sum(r["compactions"] for r in f),
        "runtime_overhead_p50_ms": round(percentile([r["runtime_overhead_ms"] for r in f], 0.5), 1),
        "runtime_overhead_p95_ms": round(percentile([r["runtime_overhead_ms"] for r in f], 0.95), 1),
    }
    for a, b in (("baseline", "selfheal"), ("selfheal", "full"), ("baseline", "full")):
        x, y = [by[a][i]["valid"] for i in ids], [by[b][i]["valid"] for i in ids]
        fixed = sum(q and not p for p, q in zip(x, y, strict=True))
        broken = sum(p and not q for p, q in zip(x, y, strict=True))
        out["comparisons"][f"{a} -> {b}"] = {
            "accuracy_diff": round((sum(y) - sum(x)) / len(ids), 4),
            "ci95": diff_ci(x, y),
            "fixed": fixed,
            "broken": broken,
            "mcnemar_p": round(mcnemar(fixed, broken), 5),
        }
    return out


def markdown(s: dict) -> str:
    names = {"baseline": "(a) Baseline", "selfheal": "(b) + Self-heal & retry", "full": "(c) Full runtime"}
    cs = [s["configs"][c] for c in CONFIGS]

    def line(label: str, fmt) -> str:
        return f"| {label} | " + " | ".join(fmt(c) for c in cs) + " |"

    pct = lambda v: "–" if v is None else f"{100 * v:.1f}%"
    head = ["| | " + " | ".join(names[c] for c in CONFIGS) + " |", "|---|---|---|---|"]
    rows = [
        line(
            "**Accuracy** (official AST checker)",
            lambda c: f"**{pct(c['accuracy'])}** ({c['correct']}/{s['samples']})",
        ),
        line("Argument error rate", lambda c: pct(c["argument_error_rate"])),
        line(
            "Schema-invalid calls dispatched",
            lambda c: (
                f"{pct(c['schema_invalid_call_rate'])} ({c['schema_invalid_calls']}/{c['dispatched_calls']})"
            ),
        ),
        line(
            "Latency P50 / P95 per task", lambda c: f"{c['latency_p50_s']:.2f} s / {c['latency_p95_s']:.2f} s"
        ),
        line(
            "Tokens per task (prompt + completion)",
            lambda c: f"{c['prompt_tokens_avg']:.0f} + {c['completion_tokens_avg']:.0f}",
        ),
        line("Model calls per task", lambda c: f"{c['model_calls_avg']:.2f}"),
    ]
    cats = [line(cat, lambda c, cat=cat: pct(c["accuracy_by_category"][cat])) for cat in bfcl.CATEGORIES]
    cmp_ = [
        "| Comparison | Δ accuracy | 95% CI (paired bootstrap) | fixed / broken | McNemar p |",
        "|---|---|---|---|---|",
    ]
    for k, v in s["comparisons"].items():
        lo, hi = v["ci95"]
        cmp_.append(
            f"| {k.replace('->', '→')} | {100 * v['accuracy_diff']:+.1f} pts | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
            f"{v['fixed']} / {v['broken']} | {v['mcnemar_p']:.4g} |"
        )
    m = s["meta"]
    return "\n".join(
        [
            "# Public benchmark: BFCL v4 subset",
            "",
            f"{s['samples']} samples ({m['split']} split, 40 per category), model `{m['model']}`, greedy decoding, {m['date']}.",
            f"Data: gorilla commit `{m['bfcl_commit'][:12]}`, subset sha256 `{m['subset_sha256'][:16]}…`. {m['hardware']}.",
            "",
            *head,
            *rows,
            "",
            "## Paired comparisons",
            "",
            *cmp_,
            "",
            "## Accuracy by category",
            "",
            *head,
            *cats,
            "",
            "Definitions and limits: [docs/BENCHMARK.md](../docs/BENCHMARK.md). Every call of every run: "
            "`public_bench_runs.jsonl`.",
            "",
        ]
    )


def hardware() -> str:
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    except ImportError:
        gpu = "GPU unknown"
    return f"{gpu}, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--stride", type=int, default=1, help="every n-th sample only (smoke test)")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw, summary_path = a.out / "public_bench_runs.jsonl", a.out / "public_bench_summary.json"
    if a.report_only:
        meta = json.loads(summary_path.read_text(encoding="utf-8"))["meta"]
    else:
        t0 = time.time()
        asyncio.run(run(a, raw))
        meta = {
            "benchmark": "BFCL v4",
            "split": a.split,
            "model": a.model,
            "decoding": "greedy",
            "date": time.strftime("%Y-%m-%d"),
            "bfcl_commit": bfcl.COMMIT,
            "subset_sha256": bfcl.subset_sha256(),
            "hardware": hardware(),
            "wall_minutes": round((time.time() - t0) / 60, 1),
            "command": "python -m evals.run_public_bench " + " ".join(sys.argv[1:]),
        }
    s = {"meta": meta, **summarise(raw)}
    summary_path.write_text(
        json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (a.out / "public_bench.md").write_text(markdown(s), encoding="utf-8", newline="\n")
    print(markdown(s))


if __name__ == "__main__":
    main()
