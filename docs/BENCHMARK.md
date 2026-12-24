# Benchmark method

Results: [results/public_bench.md](../results/public_bench.md) (tables),
[public_bench_summary.json](../results/public_bench_summary.json) (all numbers),
[public_bench_runs.jsonl](../results/public_bench_runs.jsonl) (every run, with the calls it made).

## Data

[Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
v4, pinned to commit `6ea57973c7a6`. Eight single-turn categories: `simple_python`, `multiple`, `parallel`,
`parallel_multiple`, `irrelevance`, `live_simple`, `live_multiple`, `live_irrelevance`.

`evals/bfcl.py` drew a stratified random sample once (seed 20261224) and froze it in
`evals/data/bfcl_v4_subset.jsonl`:

- **dev**, 10 per category (80): used while building the runtime. Never reported.
- **test**, 40 per category (320): run once, for the report.

BFCL's leaderboard weights its categories differently and also has multi-turn, Java and JavaScript parts,
so these accuracies are comparable with each other, not with leaderboard positions.

## Scoring

The official AST checker, vendored unchanged except for its imports (`evals/vendor/bfcl_ast_checker.py`).
Function name, required and optional arguments, types and values must match one of the accepted answers;
for the irrelevance categories the right behaviour is to call nothing.

What is scored is the set of calls that **reached a tool**: for the baseline everything the server parsed,
for the other two what their checks let through. Self-test: accepted answers fed back into the checker
score valid in 299 of 300 cases (the exception is an int/float quirk of the checker).

## Configurations

Same model, system prompt, tool definitions and greedy decoding everywhere.

| | What runs |
|---|---|
| (a) baseline | one model call, no checks |
| (b) self-heal | (a) + schema validation, argument repair, error feedback (up to 2 more attempts), retry with backoff, circuit breaker |
| (c) full | (b) + argument review, inside the complete service through its HTTP API: LangGraph loop until the model gives a final answer, checkpoints, policy, approval pauses, duplicate suppression, context management |

BFCL tools have no implementation, so the runtime runs them as *dry run*: checked, authorised and traced like
any call, then acknowledged with `{"status": "ok"}`. Tools whose name suggests a side effect (`*delete*`,
`*send*`, `*order*`, ...) need an approval, which the benchmark client always gives. That measures what the
pause costs; it cannot show what it prevents. No rule of the benchmark role denies a call, so the policy cannot
earn points by blocking calls in the irrelevance categories.

**Argument review** is the one part of (c) that can change which calls are made. It was designed on failures seen
in the dev split, where the usual mistake was an optional argument that the request specifies and the model
leaves out. If a first-turn call omits such an argument, the model is asked once more with that argument marked
as required, and only values that can be found in the request are added. It never sees the accepted answers, and
nothing was changed after the test split was run. The rest of (c) is about safety and recovery and is not
expected to move accuracy on a single-turn benchmark.

The three configurations of a sample run back to back in rotating order, so other load on the machine
affects them alike.

## Metrics

- **Argument error rate**: of the samples that need a call, how many failed on an argument (missing,
  unexpected, wrong type or wrong value) according to the checker.
- **Schema-invalid calls dispatched**: calls that reached a tool although they violate its JSON schema, checked
  strictly with `jsonschema`, independently of the runtime's own validator.
- **Latency**: wall-clock time per task, all attempts included. (c) also generates the final answer, which
  (a) and (b) do not, so that extra model call, and the review's when it triggers, are part of the difference.
- **Tokens**: as reported by the endpoint, summed over all model calls of the task.
- **Intervals**: 95% paired bootstrap over samples; McNemar's exact test on fixed versus broken samples.

## Reading the result

- **What (b) adds.** 18 tasks had at least one call rejected. In 10 of them no tool should have been called; 6 of these
  became correct because the malformed call never ran. The other 8 needed a call and stayed wrong after the
  feedback. The automatic type and spelling repairs did not fire at all: the rejected
  calls had values outside an enum, invented or misspelt tool names, or missing arguments, which are not repaired by
  guessing. One of the 6 is a call to a tool that does not exist, which any dispatcher would refuse. One task
  failed on `geodistance.find` for `geodistance_find`; matching tool names as leniently as argument names would be
  a fair next step, but the runtime was left as it was after the test run.
- **What (c) adds.** The argument review ran on 28 tasks and added arguments in 15: 10 became correct, 1 stayed
  correct, 4 stayed wrong. No task got worse.
- **What does not move.** Of the 80 tasks where nothing should be called, the model still calls a tool in 26. A
  well-formed but unnecessary call is valid for every check here.
- **What is not measured.** The context was never compacted (single-turn tasks), and approvals were always given.
- **Latency** comes from one laptop GPU at about 24 output tokens per second that also served a desktop, one request at a time. The
  ratios between the configurations carry over better than the seconds.

## Reproduce

```bash
pip install -e ".[dev,bench]"        # for a CUDA build of PyTorch see pytorch.org
python serving/local_openai_server.py --model Qwen/Qwen2.5-1.5B-Instruct --port 8001
python -m evals.run_public_bench --out runs/bench
python -m evals.run_overhead         # runtime overhead with a stub model, no GPU
```

Any OpenAI-compatible endpoint works: `--base-url`, `--model`, `--api-key`. An interrupted run continues where
it stopped. The recorded run used model revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in bfloat16.
