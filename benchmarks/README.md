# Benchmarks & evaluation

| Suite | What it measures |
|---|---|
| [`longmemeval/`](longmemeval/README-benchmark.md) | LongMemEval_S/M retrieval and the answer-aware decision-vs-naive-RAG headline (94.4% correct / 5.6% wrong / −71% tokens); one command: `python benchmarks/longmemeval/run_benchmark.py --with-perf` |
| [`decision_safety/`](decision_safety/README.md) | Decision-safety batteries with negative controls and paired comparison (`paired_compare.py` refuses mismatched haystacks) |
| [`support_replay_pilot/`](support_replay_pilot/README.md) | Paired 20-question constructed support replay pilot (#83): simulated calls/tokens, stale replays reported honestly |
| [`datasets/`](datasets/) | Eval datasets for `agent-memory eval` (below) |
| [`competitive/`](competitive/) | Cross-project comparison contract — see the [benchmark RFC](../docs/competitive-benchmark-rfc.md) |
| [`stress/`](stress/) | Latency/throughput stress harness — see [stress-testing](../docs/stress-testing.md) |

Results at a glance with caveats: [docs/benchmarks.md](../docs/benchmarks.md).

## Evaluation datasets for `agent-memory eval`

Each JSON file in `datasets/` defines:

- `memories` — seeded before evaluation
- `cases` — query + expected action (`replay`, `restore`, `verify`, `none`); at least one case required

Run:

```bash
agent-memory eval
agent-memory benchmark --seed
```

`agent-memory eval` exits 1 when any case fails or a dataset has zero
cases, so it can gate CI; failing cases are named with expected vs
actual action.
