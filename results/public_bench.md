# Public benchmark: BFCL v4 subset

320 samples (test split, 40 per category), model `Qwen/Qwen2.5-1.5B-Instruct`, greedy decoding, 2026-12-24.
Data: gorilla commit `6ea57973c7a6`, subset sha256 `37f96eb32cd706c0…`. NVIDIA GeForce RTX 4070 Laptop GPU, Windows 11, Python 3.12.3.

| | (a) Baseline | (b) + Self-heal & retry | (c) Full runtime |
|---|---|---|---|
| **Accuracy** (official AST checker) | **69.7%** (223/320) | **71.6%** (229/320) | **74.7%** (239/320) |
| Argument error rate | 16.2% | 15.0% | 13.8% |
| Schema-invalid calls dispatched | 4.3% (18/415) | 0.0% (0/407) | 0.0% (0/407) |
| Latency P50 / P95 per task | 1.89 s / 5.62 s | 1.97 s / 6.06 s | 3.89 s / 16.83 s |
| Tokens per task (prompt + completion) | 559 + 58 | 607 + 65 | 1216 + 126 |
| Model calls per task | 1.00 | 1.07 | 1.98 |

## Paired comparisons

| Comparison | Δ accuracy | 95% CI (paired bootstrap) | fixed / broken | McNemar p |
|---|---|---|---|---|
| baseline → selfheal | +1.9 pts | [+0.6, +3.4] | 6 / 0 | 0.03125 |
| selfheal → full | +3.1 pts | [+1.2, +5.3] | 10 / 0 | 0.00195 |
| baseline → full | +5.0 pts | [+2.8, +7.5] | 16 / 0 | 3e-05 |

## Accuracy by category

| | (a) Baseline | (b) + Self-heal & retry | (c) Full runtime |
|---|---|---|---|
| simple_python | 85.0% | 85.0% | 85.0% |
| multiple | 82.5% | 82.5% | 82.5% |
| parallel | 82.5% | 82.5% | 85.0% |
| parallel_multiple | 60.0% | 60.0% | 75.0% |
| irrelevance | 65.0% | 72.5% | 72.5% |
| live_simple | 72.5% | 72.5% | 75.0% |
| live_multiple | 55.0% | 55.0% | 60.0% |
| live_irrelevance | 55.0% | 62.5% | 62.5% |

Definitions and limits: [docs/BENCHMARK.md](../docs/BENCHMARK.md). Every call of every run: `public_bench_runs.jsonl`.
