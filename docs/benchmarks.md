# Benchmarks & Evaluation

## Results at a glance

| Benchmark | Result | Caveat |
|---|---|---|
| Decision layer vs naive RAG, LongMemEval_S full 500, answer-aware KU n=72 | Correct 94.4% vs 95.8% · wrong value in context 5.6% vs 91.7% · tokens 810 vs 2,817 (−71%) | Served context measured, no LLM judge; not correct more often than RAG |
| LongMemEval_S retrieval, 500 haystacks | Recall@5 98.1% semantic, 96.0% lexical | Retrieval proxy, not end-to-end answer accuracy |
| LongMemEval_M retrieval, 500 haystacks | Recall@5 87.0% lexical | Cleaned re-release, turn-pair indexing; not comparable to paper baselines |
| Adversarial decision eval | 34/36 (94.4%), misses fail safe to VERIFY | Internal suite, 36 cases |
| Decision latency tail, lexical n=10,024/arm | p50 57.9 ms · p99 195.0 · p99.9 247.7 · p99.99 282.7 ms (near-max) | Throttled shared VM; rerun on target hardware |
| Negative control (unrelated → NONE) | ~36% | Published weakness after calibration |
| Support replay pilot, 20 constructed questions (#83, OakcoderX) | SDK default 13/20 simulated calls, 895 tokens vs 2,138 naive, 17/20 exact, 2 stale direct replays reported | Constructed workload, oracle by construction, not production traffic; above no-memory 648 tokens — [pilot report](../benchmarks/support_replay_pilot/README.md) |
| Paired lexical → semantic retrieval | k=5 gained 12 / lost 2 (coverage 41/6); k=10 gained 7 / lost 4 | Same haystacks enforced by fingerprint; historical artifacts lack rank evidence — [full report](../benchmarks/longmemeval/REPORT.md) |

Plots: [LongMemEval recall by type](assets/longmemeval_recall.png) ·
[LongMemEval_M context](assets/longmemeval_vs_baselines.png) ·
full report with per-type tables and negative results:
[benchmarks/longmemeval/REPORT.md](../benchmarks/longmemeval/REPORT.md).
One command reproduces the headline:
`python benchmarks/longmemeval/run_benchmark.py --with-perf`
(pinned MIT dataset, SHA-256 verified, never vendored).

All numbers below are reproducible from this repository — no synthetic
baselines. Run them yourself:

```bash
agent-memory --data-dir /tmp/eval eval                      # decision quality
agent-memory --data-dir /tmp/bench benchmark --seed --repeat 3   # latency & action mix
python -m pytest tests/test_scale.py -v                     # correctness at scale
```

## Decision quality

The eval suite covers 36 cases across 4 datasets, including **adversarial
trap cases** — queries that share a word with a stored memory but ask a
different question, which naive retrieve-and-inject systems answer wrongly.

| Dataset | Cases | What it tests |
|---|---|---|
| `customer_support` | 4 | FAQ replay, paraphrase restore, unrelated → none |
| `coding_agent` | 4 | Workflow replay/restore, fact verification |
| `research_agent` | 4 | Summary replay, cross-document restore |
| `decision_traps` | 24 | Shared-word traps, `requires_verification` facts, paraphrases |

Results (measured 2026-09; the suite has grown to 36 cases):

| Backend | Precision |
|---|---|
| SQLite + `semantic` extra (sqlite-vec + fastembed) | **34/36 (94.4%)** |

Both misses are shared-word traps that return VERIFY instead of NONE — a
cautious failure (VERIFY never uses the memory without validation), never a
wrong REPLAY. External benchmark: see the
[LongMemEval retrieval report](../benchmarks/longmemeval/REPORT.md).

Scoring: an expected `restore` also accepts `replay`/`verify` (all three
surface the memory; verify is simply more cautious). The hard boundaries —
replaying the *wrong* answer, or using memory when `none` was expected —
are never accepted.

Example trap case that must return `none`:

> Stored: "What payment methods do you **support**?" → "Visa, Mastercard, PayPal."
> Query: "Does the platform **support** two-factor authentication?"
> Expected: `none` (a naive top-1 retriever replays the payment answer)

## Decision layer vs naive RAG (LongMemEval, answer-aware)

Paired, same store/retrieval/top-5: naive injects all five entries;
the decision layer serves only approved context. Full 500
LongMemEval_S, lexical, dated ingestion, knowledge-update n=72,
intent-aware (current/previous/comparative) scoring:

| Metric | Decision | Naive |
|---|---:|---:|
| Correct value served | 94.4% | 95.8% |
| Wrong value also in context | 5.6% | 91.7% |
| Current / previous / comparative | 94.9 / 87.5 / 100% | — |
| Mean tokens (answerable) | 810 (−71%) | 2,817 |
| Evidence served | 86.6% | 91.7% |

Claim supported: near-naive correctness, far less contamination,
71% fewer tokens. Not supported: correct more often than RAG.
Weakness, published: negative-control NONE ~36% after calibration.
Served context measured, not generated answers; no LLM judge.

```bash
python benchmarks/longmemeval/run_benchmark.py              # full 500
python benchmarks/longmemeval/run_benchmark.py --with-perf  # + tail latency
python benchmarks/longmemeval/run_benchmark.py --quick 50   # smoke
```

Pinned MIT dataset, SHA-256 verified, never vendored; deterministic;
results schema + plots in
[benchmarks/longmemeval/README-benchmark.md](../benchmarks/longmemeval/README-benchmark.md).

## Latency

Latency and write cost depend on corpus shape, query terms, cache state,
embedding mode, batch size, machine, and operating system. The reproducible
stress harness records p50/p75/p90/p95/p99 latency, CPU, RSS, and seed rate for
the exact workload; the LongMemEval perf harness reports
p50/p95/p99/p99.9/p99.99/max with exceedance counts and reliability
flags (decision p99 195.0 ms, p99.9 247.7 ms, p99.99 282.7 ms
near-max at n=10,024/arm on a throttled shared VM; naive retrieval
p99 69.3 ms). Tail numbers, not p50 alone, are the headline; see
[stress-testing](stress-testing.md). CI uses a
regression bound rather than treating one machine's measurements as a portable
performance guarantee.

Before v0.2, keyword search loaded up to 10,000 rows and rebuilt a Python
BM25 index on **every query** — roughly 1s per resolve at 5,000 memories.
The FTS5 index removed that. `stats()` and `cleanup()` are pure SQL
aggregates with no row cap.

## What we do NOT claim

- No comparison against a hardcoded "LLM baseline". If you pass
  `--baseline-ms` with a latency you measured in your own app, the benchmark
  will compare against that, clearly labeled as user-supplied.
- Token-savings depend entirely on your hit rate and prompt sizes; measure
  them in your own pipeline.

## Competitive benchmark RFC

Before publishing a cross-project comparison, follow the matched-workload,
reproducibility, and maintainer-review rules in the
[competitive benchmark RFC](competitive-benchmark-rfc.md). The companion
[`benchmarks/competitive/`](../benchmarks/competitive/) directory defines the
result contract and adapter requirements.

## Roadmap for external benchmarks

**Done:** LongMemEval retrieval-proxy harness — `_S` (98.1% Recall@5 semantic)
and `_M` (87.0% lexical on independent cleaned-release haystacks). It is not an
end-to-end evaluation or a direct comparison with the paper's original-release
session-index baselines. Full results:
[benchmarks/longmemeval/REPORT.md](../benchmarks/longmemeval/REPORT.md).

**Planned:** the end-to-end stage (LLM answering + the benchmark's official
GPT-4o judge, directly comparable to Zep's published accuracy), LoCoMo (the
benchmark mem0 publishes on), and a repeated-query decision-layer benchmark
(cost/latency/wrong-replay curves — the REPLAY/VERIFY value proposition no
public benchmark covers). Contributions welcome — see
[CONTRIBUTING.md](../CONTRIBUTING.md).
