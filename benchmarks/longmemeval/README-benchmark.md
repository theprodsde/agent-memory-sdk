# LongMemEval_S benchmark package — reproducible run, perf, plots

Paired comparison of **naive RAG injection** (inject top-5 retrieved
entries as-is) vs the **agent-memory-sdk decision layer**
(`resolve(question, top_k=5)`) on the public LongMemEval_S dataset,
plus latency/resource measurements and tradeoff plots. Same store,
same retrieval, same top-k budget for both arms; served context is
measured, not generated answers (no LLM judge).

## Quick start (one command)

```bash
pip install -e .            # from the repo root; add [semantic] / [charts] as needed
python benchmarks/longmemeval/run_benchmark.py            # lexical, full 500
```

That downloads the pinned dataset to a cache directory outside the
repo, verifies its SHA-256, runs all 500 questions, and writes
`benchmarks/longmemeval/results/run-<utc>-lexical-full/` containing
`results.json` and `plots/` (SVG always; PNG when matplotlib is
installed via `pip install 'agent-memory-sdk[charts]'`).

Other modes:

```bash
python benchmarks/longmemeval/run_benchmark.py --quick        # ~25q stratified smoke
python benchmarks/longmemeval/run_benchmark.py --quick 50     # ~50q
python benchmarks/longmemeval/run_benchmark.py --semantic     # 138q semantic subset
python benchmarks/longmemeval/run_benchmark.py --semantic --full   # semantic, all 500
python benchmarks/longmemeval/run_benchmark.py --with-perf    # + perf.json, 10k tail samples/arm
python benchmarks/longmemeval/run_benchmark.py --with-perf --perf-tail-samples 0  # small perf
python benchmarks/longmemeval/run_benchmark.py --data /path/to/longmemeval_s_cleaned.json
python benchmarks/longmemeval/perf.py --tail-samples 10000    # perf only, tail run
python benchmarks/longmemeval/perf.py                         # perf only, small (10 reps/q)
python benchmarks/longmemeval/perf.py --semantic              # perf only, semantic 7q
python benchmarks/longmemeval/plots.py --results <results.json> \
    [--results-semantic <results.json>] [--perf <perf.json>] \
    [--perf-semantic <perf.json>] --out-dir plots/
```

Semantic mode needs `pip install 'agent-memory-sdk[semantic]'`
(fastembed + sqlite-vec; downloads the BAAI/bge-small-en-v1.5 model
on first use). An optional `--embed-cache cache.npz` persists document
vectors between runs, keyed by SHA-256 of the exact text.

Rough runtimes on a 4-core machine: lexical full 500 ≈ 10–35 min
(depends on cores; `--jobs` defaults to `min(4, cores)`, row order is
preserved so results are identical for any job count); `--quick`
≈ 1 min; semantic subset is dominated by batched document embedding
on first run and is much faster with `--embed-cache` warm.

## Dataset pin (never vendored)

| | |
|---|---|
| Dataset | `xiaowu0162/longmemeval-cleaned` (LongMemEval_S, 500 questions) |
| Licence | MIT |
| File | `longmemeval_s_cleaned.json` |
| HF revision | `98d7416c24c778c2fee6e6f3006e7a073259d48f` |
| SHA-256 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| Cache dir | `$AGENT_MEMORY_BENCH_CACHE`, else `~/.cache/agent-memory-sdk/longmemeval` (platform equivalent on macOS/Windows); override with `--cache-dir` |

Every run hash-verifies the file before use and aborts on mismatch.
`--allow-unpinned` overrides that and records
`"sha256_verified": false` in the results — numbers from such a run
are not comparable to pinned runs.

## Methodology

Pre-registered design lives in the `compare_naive_rag.py` docstring;
this package wraps it without changing scoring. Summary:

- **Ingestion**: one fresh SQLite store per question; consecutive
  user→assistant turns paired into one entry, session id in metadata,
  session timestamps via `valid_from` and a `ManualClock` at the
  question date (dated ingestion). Headline config:
  `auto_supersede=True`, declared-change gate on,
  `statement_jaccard=0.4`, `top_k=5`. Flags `--undated`,
  `--no-auto-supersede`, `--no-declared-gate`,
  `--statement-jaccard` run sensitivities; the exact config is
  recorded in every results file.
- **Arms**: naive injects all top-5 retrieved entries, always (no
  abstention mechanism exists in that arm by construction). Decision
  blind-serves `decision.context` on REPLAY/RESTORE; VERIFY context
  is counted separately, never as blind-served; NONE serves nothing.
- **Selection is deterministic** — dataset order only, no randomness.
  Full = 500. Semantic subset = all knowledge-update (72) + all
  abstention (30) + every 12th of each other type (138 total),
  because semantic ingestion is the expensive arm. `--quick N` =
  stratified evenly-spaced sample across all types.
- **Negative control**: each knowledge-update store is also queried
  with the *next* knowledge-update question (deterministic rotation).
- **Semantic embedding**: documents are batch-embedded up front and
  injected through a cache embedder (`Memory(embedder=...)`, the
  documented injection point), because the store otherwise embeds one
  text per `remember()` call. Retrieval, decision and scoring are
  unchanged; cache misses fall back to the real embedder and are
  counted in the output (`embedder_cache_misses`).

### Metrics

- **Answer-aware knowledge-update (headline)**: question intent
  (current / previous / comparative) from the decision layer's own
  temporal grammar, shared with scoring so they cannot drift.
  *Correct* = the value(s) the question asks for are in served
  context; *wrong* = the other value is also present (context
  contamination). Comparative questions need both values and have no
  "wrong" by definition. Serving the previous value on a
  previous-value question is correct, not contamination.
- **Session metric (reported alongside)**: current/stale evidence
  session served, both, stale-only — current-biased by construction,
  kept for comparability with earlier runs.
- **Answerable questions**: any-evidence served, evidence coverage,
  false-abstention (NONE) and VERIFY rates, action mix.
- **Abstention + negative control**: NONE rate, wrong-REPLAY rate.
- **Context cost**: entries served and estimated tokens
  (chars/4 estimate, labelled an estimate wherever reported).
- **Paired discordant counts** for headline metrics (naive-only vs
  decision-only), fixed denominator = all questions run.

Limits, stated plainly: served context is measured, not generated
answers — an LLM handed both stale and current values with dates
might still answer correctly, so "wrong present" is contamination,
not a proven wrong answer; stale-only context is the case with no
correct value available. Lexical retrieval is the full-500 arm;
semantic is a 138-question subset unless `--full` is passed.

### Performance methodology (`perf.py`)

Per question store (stratified sample: 4 per type = 28 lexical,
1 per type = 7 semantic by default), headline config:

- **Arms**: `decision` = `resolve(top_k=5)`; `naive_retrieval` =
  `retriever.retrieve(top_k=5)`; `no_memory` = same calls against an
  empty store (call floor, zero context).
- **Cache states**: *cold* = first call on a freshly ingested store
  with the retriever's LRU query cache invalidated before each arm;
  *warm-uncached* = repetitions with `invalidate_cache()` before
  each call (real retrieval+decision cost, warm OS/SQLite) — the
  primary number; *warm-cached* = identical-query repetitions with
  the LRU cache live. Default 10 + 10 repetitions per question.
- **Percentiles**: nearest-rank p50/p95/p99/**p99.9/p99.99**/max
  with sample counts, exceedance counts and reliability flags, by
  default in every perf output and plot (log scale). `--with-perf`
  defaults to `--perf-tail-samples 10000` (>=10,000 warm-uncached
  samples per arm; on a throttled VM that is tens of minutes --
  `--perf-tail-samples 0` for a small run). At n=10,000, p99 has
  ~100 exceedances and p99.9 ~10 (meaningful), but p99.99 has ~1:
  it is a near-max estimate, flagged `p9999_reliable: false` until
  n>=100,000. CPU-ms percentiles and RSS baseline/peak/added are
  reported alongside wall latency.
- **Ingestion**: per-`remember()` latency, entries/s, chars/s.
- **Resources**: RSS baseline/peak/added (`resource.getrusage` +
  `/proc/self/status`), CPU time and utilisation per phase and per
  query (`time.process_time`), store disk size and bytes/entry.
  Stdlib only.
- **Semantic**: embedding cost is reported separately — model load,
  batched document throughput, single-query embedding latency — and
  store/decision timings use cached vectors. End-to-end semantic
  resolve on a fresh query ≈ query-embedding latency +
  warm-uncached decision latency; both parts are in `perf.json`.

## Results schema (`results.json`, `schema_version: "1.0"`)

```jsonc
{
  "schema_version": "1.0",
  "kind": "longmemeval_accuracy",
  "generated_at_utc": "...",
  "environment": {          // python, OS, CPU model/cores, RAM,
    "python_version": "...", "os": "...", "cpu_model": "...",
    "cpu_logical_cores": 4, "ram_total_gb": 8.0,
    "agent_memory_sdk_version": "...",
    "git": {"commit": "...", "branch": "...", "dirty": false}
  },
  "dataset": {              // pin + verification result
    "repo": "xiaowu0162/longmemeval-cleaned", "revision": "...",
    "sha256_expected": "...", "sha256_actual": "...",
    "sha256_verified": true, "size_bytes": 0
  },
  "config": {               // exact run configuration + question ids
    "retrieval": "lexical", "selection_mode": "full",
    "n_questions": 500, "jobs": 4, "dated_ingestion": true,
    "top_k": 5, "auto_supersede": true, "statement_jaccard": 0.4,
    "declared_gate": true, "question_ids": ["..."]
  },
  "run_info": {"accuracy_wall_s": 0.0},
  "summary": { "...": "harness summarise() output: answer_aware_ku, knowledge_update, answerable, abstention, negative_control, per_type" },
  "rows": [ "... per-question rows ..." ],
  "plots": {"svg": ["..."], "png": ["..."]}
}
```

`perf.json` mirrors this shape with `"kind": "longmemeval_perf"`,
plus `methodology`, `embedding` (semantic only), `resources`, and a
`summary` of pooled latency/ingestion/disk statistics. Legacy
`{config, summary, rows}` result files (pre-package runs) are still
accepted by `plots.py`.

## Plots

`plots.py` (also run automatically by `run_benchmark.py`) writes:

| File | Shows |
|---|---|
| `correct_wrong_tokens_by_arm` | KU correct/wrong % and mean est. tokens per arm |
| `correct_wrong_by_intent` | correct/wrong split by current/previous/comparative |
| `latency_percentiles` | cold/warm-uncached/warm-cached p50/p95/p99/p99.9/p99.99/max per arm, log scale (needs perf) |
| `pareto_tokens_vs_correct` | tokens (lower better) vs correct %, Pareto frontier |
| `pareto_wrong_vs_correct` | wrong-in-context % vs correct %, Pareto frontier |

Correct/wrong denominators are knowledge-update questions; token
means are over answerable questions. Axis labels state both.

## Tradeoff table

Template — fill from `plots.py` output (it prints this table) or the
`summary` block; never copy numbers between runs with different
configs, subsets, or dataset pins.

| Run | Arm | KU correct | KU wrong in context | Both | Neither | Mean est. tokens (answerable) | Evidence served (answerable) |
|---|---|---:|---:|---:|---:|---:|---:|
| lexical (n=500) | naive RAG | | | | | | |
| lexical (n=500) | decision | | | | | | |
| semantic (n=138) | naive RAG | | | | | | |
| semantic (n=138) | decision | | | | | | |
| — | no memory | 0.0% | 0.0% | 0.0% | 100.0% | 0 | 0.0% |

Reading it honestly: naive RAG's correct rate is bought by injecting
everything, including the wrong value most of the time; the decision
layer's claim is near-naive correctness with far less contamination
and far fewer tokens — not "correct more often than RAG" unless a
run actually shows that. No-memory anchors the frontier at zero
cost / zero correctness; it is not a competitor.

## Files

| File | Role |
|---|---|
| `run_benchmark.py` | one-command runner (download+verify, accuracy, plots, optional perf) |
| `perf.py` | latency / ingestion / RSS / CPU / disk measurements |
| `plots.py` | SVG (stdlib) + PNG (matplotlib if present) figures, tradeoff table |
| `bench_common.py` | dataset pin, download/verify, deterministic selection, environment capture, statistics |
| `compare_naive_rag.py` | pre-registered paired harness + scoring (unchanged by this package) |
| `run_retrieval.py` | retrieval-only benchmark + shared ingestion helpers |
