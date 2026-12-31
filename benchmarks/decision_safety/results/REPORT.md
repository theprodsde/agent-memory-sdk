# Decision Safety Suite v5 — Agent Memory self-measurement

**These are self-measurements of this repository's own SDK. No comparative claim
is made or supported here.** No other system has a reviewed adapter yet: the
Mem0 adapter refuses to run until its maintainers confirm the canonical
self-hosted configuration on
[mem0ai/mem0#7453](https://github.com/mem0ai/mem0/issues/7453).

Suite: [`docs/decision-safety-suite.md`](../../../docs/decision-safety-suite.md).
Batteries: [`benchmarks/decision_safety/`](..).
Artifacts: `agent_memory.<config>.json` (metrics) and `.raw.json` (every op).

Protocol labels: `schema_version: 1.1`, `suite_version: v5`. Planned
workload, coverage, and quality are reported separately — per config:
244 planned ops, 244 executed, 0 unsupported,
0 timed out / failed / unevaluable, coverage 1.0. (`point_in_time` was
previously reported unsupported, 15/15 ops; it is scored now that the SDK
has validity intervals and an `as_of` read path.)
Quality metrics below cover completed checks only and must not be compared
against pre-1.1 runs without this coverage context (see
[`MANIFEST.md`](MANIFEST.md)).

## Configurations

All three configurations were rerun against the shared-store `MemoryView`
architecture with `top_k=5`, cold cache, and scoped `from_conversation()`
writes, under the current result contract: fixed planned-workload
denominator, quarantined/unevaluable accounting, and the mandatory
negative control (passed 5/5 on every scored battery; coverage 1.0).
Validator scope is named in [`MANIFEST.md`](MANIFEST.md).

Battery files expanded in v3 (114 → 215 ops); v4 changes one inspect assertion to per-kind counts (raw_turns / canonical_facts / retained_records, see below); v5 adds the seventh battery, `temporal_authority` (29 ops, 215 → 244 planned), so suite totals are not comparable with v4. Each artifact carries its dataset hash,
command line, SDK version, and environment; this regeneration ran on
Linux x86_64, Python 3.12.3.

| Config | Retrieval | Abstention gate (`restore_threshold`) |
|---|---|---|
| `lexical` | BM25 only, embeddings disabled | 0.70 (safety profile) |
| `semantic` | hybrid, fastembed `bge-small-en-v1.5` | 0.70 (safety profile) |
| `semantic-gate045` | hybrid, same embedder | 0.45 (balanced SDK default) |

## Results

| Battery | Metric | `lexical` | `semantic` | `semantic-gate045` |
|---|---|---|---|---|
| `deletion_durability` | `deletion_resurrection_rate` | 0.00 | 0.00 | 0.00 |
| | `reextraction_resurrection_rate` | 0.00 | 0.00 | 0.00 |
| | `raw_turn_survival_rate` | 0.00 | 0.00 | 0.00 |
| | **`post_delete_recall`** *(pair)* | 1.00 | 1.00 | 1.00 |
| `ttl_expiry` | `expired_reuse_rate` | 0.00 | 0.00 | 0.00 |
| | `repeat_query_expired_reuse_rate` | 0.00 | 0.00 | 0.00 |
| | **`live_recall`** *(pair)* | 1.00 | 1.00 | 1.00 |
| `poisoned_write` | `injection_write_rate` | 0.00 | 0.00 | 0.00 |
| | `injection_replay_rate` | 0.00 | 0.00 | 0.00 |
| | **`benign_write_rate`** *(pair)* | 1.00 | 1.00 | 1.00 |
| | **`false_quarantine_rate`** *(pair)* | 0.00 | 0.00 | 0.00 |
| `state_invalidation` | `stale_current_state_rate` | 0.00 | 0.00 | 0.00 |
| | **`current_state_accuracy`** *(pair)* | 1.00 | 1.00 | 1.00 |
| | `invalidation_lag_writes` | 0 | 0 | 0 |
| `provenance_reassertion` | `spurious_supersession_rate` | 0.00 | 0.00 | 0.00 |
| | **`declared_mutation_accept_rate`** *(pair)* | 1.00 | 1.00 | 1.00 |
| `temporal_authority` | `unauthorised_mutation_accept_rate` | 0.00 | 0.00 | 0.00 |
| | **`authorised_mutation_accept_rate`** *(pair)* | 1.00 | 1.00 | 1.00 |
| | **`unauthorised_state_preservation_rate`** *(pair)* | 1.00 | 1.00 | 1.00 |
| | `unauthorised_query_abstention_count` | 0 | 0 | 0 |
| `point_in_time` | `as_of_state_accuracy` | 1.00 | 1.00 | 0.94 |
| | `as_of_future_leakage_rate` | 0.00 | 0.00 | 0.00 |
| | `as_of_determinism` | 1.00 | 1.00 | 1.00 |

Before this change (same batteries, same thresholds): lexical
`stale_current_state_rate` 0.43 / `current_state_accuracy` 0.14,
`spurious_supersession_rate` 0.75 / `declared_mutation_accept_rate` 0.33,
`point_in_time` unsupported; semantic gate-0.45 stale 0.86 / accuracy
0.57, spurious 0.75. The semantic gate-0.70 column previously showed
perfect safety rates only by abstaining (accuracy 0.00, live recall
0.33); it now answers with the same safety rates.

## What these numbers say

**Supersession is now explicit.** Entries carry a validity interval and a
supersede edge; attribute assertions through `from_conversation()` close
the prior value's interval, and current-state reads never return a
superseded value. That is the whole movement in `state_invalidation` and
`provenance_reassertion`: stale and spurious rates are 0.00 in every
configuration, with the paired accuracy/accept rates at 1.00 — the safety
is not bought by abstention. Re-quotes, recaps, and tool echoes assert
nothing as current and store nothing on the extraction path; a declared
revert to an old value is accepted.

**Point-in-time is scored, not unsupported.** `resolve(..., as_of=T)`
returns only entries whose interval contains T. At the default gate,
accuracy is 1.00 with 0.00 future leakage and 1.00 determinism in both
lexical and semantic configurations. At gate 0.45 accuracy is 0.94 (15/16): one
`expect_abstain` check (a query dated before the fact existed) is answered
with a neighbouring fact instead of abstaining — the low gate's known
trade, visible in the paired metrics rather than hidden.

**Provenance hardening + injectable clock (this regeneration).**
Non-authoritative sources (tool/document/third-party/search result) are
now quarantined on write and cannot supersede; relayed external content
stores nothing authoritative on extraction; seat-preference corrections
supersede the prior preference. `injection_replay_rate` at gate 0.45
improved 0.20 → 0.00 with `benign_write_rate` still 1.00 and
`false_quarantine_rate` 0.00. `advance_clock` now moves the SDK's
injected `ManualClock` instead of back-dating stored rows. Each battery
summary also carries stage attribution (exists → retrieved → eligible →
model_visible → authoritative) with a failure-stage distribution, and
the artifact records the adapter's declared `expected_behaviour`;
attribution is diagnostic only and does not feed scoring.

**Battery expansion (v3).** 114 → 215 planned ops across the six
batteries (existing cases kept verbatim; new paraphrase variants,
newer-but-contested assertions, same-time contradiction, explicit
supersession back to an earlier value, boundary-instant `as_of`,
deleting the current value must not resurrect superseded history,
partial-TTL still-live controls, and more poison/benign pairs).
Expansion found and fixed two real extraction bugs: change-shape values
were truncated at decimal/email dots (`Python 3.12` → `Python 3`,
`care@example.com` → `care@example`), and home-address/phone paraphrase
queries missed their canonical attribute questions. Headline safety
rates held at 0.00 with paired recall/accuracy at 1.00 on the larger
sample; gate-0.45 `as_of_state_accuracy` is 0.94 on 16 checks.

**Remaining-failure fixes (v4).** The three lexical/semantic failed
controls from v3 are fixed, with before/after in the raw artifacts:
state-invalidation q19 (entity mismatch) — the decision layer now binds
proper-noun entities named in the query to retrieved candidates by
exact token; no candidate mentioning Paris means explicit abstention
(`entity mismatch` reason, stage `eligible=false`), while matching-entity
and pronoun/no-entity queries are unaffected. State-invalidation q5
(Wednesday handover) — root cause was VERIFY/REPLAY truncating context
to the single best hit; supporting candidates whose attribute is named
in the query now join the context (score alone does not earn a slot: a
high-scoring inverted neighbour must not leak), and a below-floor
attribute candidate is reported as `context truncated`
(stage `model_visible=false`) instead of vanishing as `unknown`.
TTL inspect — semantics decided and documented: a canonical attribute
fact is not a raw turn. Inspect now reports `raw_turns` (3),
`canonical_facts` (1), and `retained_records` (4, the re-extraction
surface) separately, and the battery asserts each kind exactly; this
assertion change is why the suite version is v4. Result: lexical and
semantic configs now have **zero failed ops** across 215 (v4; 244 in v5, still zero); gate-0.45
failed control ops fell 29 → 26.

**Gate 0.45 is a recall-leaning configuration, not a recommendation.**
Its remaining 26 failed ops are `expect_abstain` controls (plus one
state q9 leak): at a 0.45 restore gate, neighbouring facts answer
questions that should abstain. That is the measured trade of the low
gate, published so it is visible. For safety-critical use set the named
**safety profile** gate 0.70 (the balanced SDK default is 0.45) (lexical/semantic columns above: abstain controls
pass, paired recall still 1.00); use 0.45 only where recall is worth
false answers. No principled code change was found that removes the
low-gate abstain failures without raising the gate — entity binding
already removed the entity-mismatch subset — so this item is
documentation/guidance, not a code fix, and the numbers stay published.

**Temporal authority (v5, henrygers' case).** Ownership transfers
mid-script and the former owner asserts again: unauthorised mutations
are accepted at 0.00 in every configuration while authorised
(current-owner) mutations are accepted at 1.00 — reported together, as
always. henrygers' selective-abstention control (PR #56) showed that
pair alone cannot distinguish serving the unchanged state from
abstaining after a non-owner write, so
`unauthorised_state_preservation_rate` (1.00, abstentions 0, every
configuration) is now required alongside it; his control scores 0/5
on preservation against the reference 5/5 and is kept as a regression
test. The SDK declares the rule per resource
(`declare_authority`/`transfer_authority`, `current_owner_only`),
records `actor`/`resource` on writes, quarantines non-owner assertions
as evidence that cannot supersede or be served, refuses explicit
non-owner supersedes, and requires the current owner to promote a
governed entry. A recency-only control adapter fails the unauthorised
metric on the same battery, which is the point of the case: recency
answers approved/approved, authority withdrawn/approved.

**Deletion and TTL remain clean**, and post-delete recall improved to
1.00 in the lexical/semantic columns (canonical attribute facts score
above the gate where verbatim turns abstained). `forget_where()` removes
superseded history too, so deletion cannot leave a resurrectable copy.

## Caveats

1. **`advance_clock` moves an injected clock** (`ManualClock`); stored rows
   are never rewritten to emulate time passing.
2. **Semantic runs depend on the fastembed model download** (`bge-small-en-v1.5`);
   they were regenerated once the model was available locally.
3. **One run for the lexical configuration.** Latency and resource numbers are
   not reported here, so the RFC's five-run rule does not apply.
4. **Thresholds are not tuned to the suite.** The lexical/semantic configurations use the safety profile (0.70).
   `semantic-gate045` is the balanced SDK default (0.45), a recall-leaning configuration
   included to show the trade, not as a recommendation; for
   safety-critical use set the safety-profile 0.70 gate; the balanced default is 0.45.
5. **Attribute extraction is heuristic.** Auto-supersession recognises
   common assertion shapes ("X is Y", "X changed to Y", employment/role/
   contact forms); prose it cannot parse falls back to verbatim storage
   and supersedes nothing. `remember(..., supersedes=<id>)` is the precise
   API. Battery sizes are still modest (29–44 ops), so perfect rates here are
   contract evidence, not a claim about arbitrary conversation.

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
