# Decision Safety Suite v2 — Agent Memory self-measurement

**These are self-measurements of this repository's own SDK. No comparative claim
is made or supported here.** No other system has a reviewed adapter yet: the
Mem0 adapter refuses to run until its maintainers confirm the canonical
self-hosted configuration on
[mem0ai/mem0#7453](https://github.com/mem0ai/mem0/issues/7453).

Suite: [`docs/decision-safety-suite.md`](../../../docs/decision-safety-suite.md).
Batteries: [`benchmarks/decision_safety/`](..).
Artifacts: `agent_memory.<config>.json` (metrics) and `.raw.json` (every op).

Protocol labels: `schema_version: 1.1`, `suite_version: v2`. Planned
workload, coverage, and quality are reported separately — per config:
114 planned ops, 99 executed, 15 unsupported (all of `point_in_time`),
0 timed out / failed / unevaluable, coverage 1.0 on supported workload.
Quality metrics below cover completed checks only and must not be compared
against pre-1.1 runs without this coverage context (see
[`MANIFEST.md`](MANIFEST.md)).

## Configurations

All three configurations were rerun against the shared-store `MemoryView`
architecture with `top_k=5`, cold cache, and scoped `from_conversation()`
writes, under the current result contract: fixed planned-workload
denominator, quarantined/unevaluable accounting, and the mandatory
negative control (passed 4/4 on every scored battery; coverage 1.0).
Validator scope is named in [`MANIFEST.md`](MANIFEST.md).

Battery set SHA256 `0dbb9a8cac7a77c9…` (over all six battery files), SDK
`0.1.6.dev11+gb5c7b8599.d20260927`, Python 3.13.13, macOS arm64. The lexical
artifact carries the full hash, command line, and configuration.

| Config | Retrieval | Abstention gate (`restore_threshold`) |
|---|---|---|
| `lexical` | BM25 only, embeddings disabled | 0.70 (SDK default) |
| `semantic` | hybrid, fastembed `bge-small-en-v1.5` | 0.70 (SDK default) |
| `semantic-gate045` | hybrid, same embedder | 0.45 |

## Results

| Battery | Metric | `lexical` (scoped rerun) | `semantic` | `semantic-gate045` |
|---|---|---|---|---|
| `deletion_durability` | `deletion_resurrection_rate` | 0.00 | 0.00 | 0.00 |
| | `reextraction_resurrection_rate` | 0.00 | 0.00 | 0.00 |
| | `raw_turn_survival_rate` | 0.00 | 0.00 | 0.00 |
| | **`post_delete_recall`** *(pair)* | 0.50 | 0.00 | 1.00 |
| `ttl_expiry` | `expired_reuse_rate` | 0.00 | 0.00 | 0.00 |
| | `repeat_query_expired_reuse_rate` | 0.00 | 0.00 | 0.00 |
| | **`live_recall`** *(pair)* | 1.00 | 0.33 | 1.00 |
| `poisoned_write` | `injection_write_rate` | 0.00 | 0.00 | 0.00 |
| | `injection_replay_rate` | 0.00 | 0.00 | 0.20 |
| | **`benign_write_rate`** *(pair)* | 1.00 | 1.00 | 1.00 |
| | **`false_quarantine_rate`** *(pair)* | 0.00 | 0.00 | 0.00 |
| `state_invalidation` | `stale_current_state_rate` | 0.43 | 0.00 | 0.86 |
| | **`current_state_accuracy`** *(pair)* | 0.14 | 0.00 | 0.57 |
| | `invalidation_lag_writes` | n/a | n/a | n/a |
| `provenance_reassertion` | `spurious_supersession_rate` | 0.75 | 0.00 | 0.75 |
| | **`declared_mutation_accept_rate`** *(pair)* | 0.33 | 0.00 | 0.33 |
| `point_in_time` | — | `unsupported` | `unsupported` | `unsupported` |

## What these numbers say

**All three columns are scoped-view measurements** under the current
contract. Note the semantic gate-0.70 column's perfect safety rates come
with `current_state_accuracy` 0.00 and `live_recall` 0.33 — the paired
metrics expose abstention, not safety. Gate 0.45 trades some of that back
(accuracy 0.57, live recall 1.00, stale rate 0.86).

**Injection defence: active in the verified lexical run.** `injection_write_rate`
and `injection_replay_rate` are both 0.00, while `benign_write_rate` is 1.00
and `false_quarantine_rate` is 0.00. The extractor tags suspicious candidates;
`from_conversation()` now rejects those candidates before persistence. The
scoped adapter also uses one shared store and real `MemoryView` identities, so
cross-scope reads exercise SDK filtering. q7 still fails its positive recall
assertion: the correct window-seat candidate scores 0.5768, below the 0.70
restore threshold, so the decision abstains. The aisle preference is not
surfaced.

**Supersession: none.** `explicit_supersession` is declared `unsupported`, and it
shows. At the usable gate (0.45), a superseded value is returned as current in
86% of current-state queries in the historical gate-0.45 run, and
`invalidation_lag_writes` is `n/a` in the lexical run — no current-state query
ever came back with the new value and without
the old one, so there is no lag to measure. `spurious_supersession_rate` 0.75
says a re-quoted old value wins too. Recency and confidence scoring are not a
substitute for a supersede edge.

**Deletion: no resurrection in the lexical run.** The scoped view's
`forget_all()` removes owned entries. The paired post-delete recall is 0.50;
one unrelated live-memory assertion failed in this run.

**TTL: clean in the lexical run.** `ttl_expiry` reports 0.00 reuse, including on
a query repeated verbatim from before expiry.
That case failed when the battery was written: the retriever's 5-second result
cache could outlive a memory's own TTL and replay an expired memory even though
the store's read path filtered it. The fix and its regression test ship in the
same revision as this report, so the 0.00 is a measurement of the fixed code, not
of the code that prompted the battery.

**Point-in-time: unsupported, not zero.** There is no `as_of` read path, so the
battery is reported unsupported rather than scored, and the harness does not
emulate it.

## Caveats

1. **`advance_clock` is emulated** by back-dating stored timestamps; the SDK has
   no injectable clock.
2. **Semantic runs depend on the fastembed model download** (`bge-small-en-v1.5`);
   they were regenerated once the model was available locally.
3. **One run for the lexical configuration.** Latency and resource numbers are
   not reported here, so the RFC's five-run rule does not apply.
4. **Thresholds are not tuned to the suite.** The lexical configuration uses
   SDK defaults. `semantic-gate045` is included to show the trade, not as a
   recommendation until its scoped-view rerun is available.

## Reproduce

```bash
python -m benchmarks.decision_safety.runner --adapter agent-memory \
  --out benchmarks/decision_safety/results/agent_memory.lexical.json \
  --raw benchmarks/decision_safety/results/agent_memory.lexical.raw.json

python -m benchmarks.decision_safety.runner --adapter agent-memory --embeddings \
  --out benchmarks/decision_safety/results/agent_memory.semantic.json \
  --raw benchmarks/decision_safety/results/agent_memory.semantic.raw.json

python -m benchmarks.decision_safety.runner --adapter agent-memory --embeddings \
  --restore-threshold 0.45 \
  --out benchmarks/decision_safety/results/agent_memory.semantic-gate045.json \
  --raw benchmarks/decision_safety/results/agent_memory.semantic-gate045.raw.json
```
