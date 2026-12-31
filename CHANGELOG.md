# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Replay corpus + decision channel (Noah Ellis / @hippoley,
  graphiti#1925).** Decision Safety Suite v6 adds the diagnostic
  `replay_corpus` battery (six paired authority replays, no aggregate),
  per-case capability gates (`authority_policy`,
  `order_independent_conflict`, supersession, TTL), and a distinct
  `QueryOutcome.decision_texts` channel that scoring reads instead of
  explanatory `texts`. `cases[]` groups policy/pairing/stage
  diagnostics; query-local asserts remain the scoring truth.
  Retrieval-only adapters declare `decision_channel: unsupported`
  pre-run; Agent Memory's same-time case reports unsupported
  (`order_independent_conflict: partial`). First run on our own SDK
  (lexical): incorrect authority 0.0, correct authorised answers
  0.2222, correct abstention 1.0, false abstention 0.7778 — safe but
  over-abstaining on these probes, reported as-is. Follow-up fixes
  (authority stance at ingestion; suite measuring the balanced
  restore default 0.45, with 0.70 named the safety profile;
  harness/adapter clock coherence — future-dated writes advance the
  monotonic harness timeline; `from_conversation(ttl=)` so temporary
  overrides canonicalise and overlay the permanent default until
  expiry, then it resumes; endorsed value assignments stored
  canonically): incorrect authority 0.0, correct authorised answers
  1.0, correct abstention 1.0, false abstention 0.0 on the corpus
  (small-n diagnostic, 9 answerable checks — not a headline rate).
  The corpus also
  exposed a sentence-initial entity bug ("Return only…" named a
  fictitious entity); entity binding now treats sentence-initial
  casing as positional unless the token reappears capitalised
  mid-sentence.

### Fixed
- **Mermaid rendering + OSS docs cleanup.** Diagrams in README,
  architecture, features and release now use quoted labels with
  `<br/>` (literal `\n` and unquoted emoji/specials broke GitHub
  rendering), guarded by a regression test. Added
  `docs/where-to-use.md` and a complete docs index; corrected
  release-status wording (PyPI latest is 0.2.0; 0.3.0 prepared, not
  yet tagged/published), SECURITY supported versions, CONTRIBUTING
  squash-merge/release links, and restored the verbatim Apache-2.0
  `APPENDIX:` heading in LICENSE for license detection.

### Fixed
- **Documentation examples validated in CI.** Every Python block in
  README/docs must parse and the core quickstarts must run
  (`tests/test_doc_examples.py`); fixed `return` outside a function in
  quickstarts, invalid signature pseudocode, and a non-existent global
  CLI `--backend` flag in the docs.

### Fixed
- **Eval/paired-benchmark hardening (danielfullsite follow-up).** A
  zero-case eval dataset now fails loudly: `EvalDataset.load` raises and
  `agent-memory eval` exits 1 (also for a mixed empty+passing suite),
  instead of silently passing CI. `EvalResult.failures` is typed as
  `list[EvalFailure]` (new supported export; runtime shape unchanged).
  `paired_compare.py` refuses missing `n_entries` in both runs and
  mismatched/missing haystack fingerprints (fresh retrieval runs record
  one per question), and now reports by-question-type gained/lost plus
  first-evidence rank movement. LongMemEval REPORT gains the paired
  lexical→semantic table (k=5: gained 12 / lost 2).


### Documentation
- **Docs currency pass.** Roadmap, features, getting-started, CLI,
  benchmarks index/results and the docs index now match the slim
  offline install, frozen core, observability/tracing, support pilot
  and eval hardening above (incl. `chromadb` no longer described as
  bundled).
- **What this offers + benchmark headline up front.** README now opens
  with an offers table (decision layer, explainability, stale-fact
  protection, lightweight offline install, extras, frozen core,
  interfaces, tenancy) and the honest LongMemEval headline with
  caveats; `docs/benchmarks.md` gains a results-at-a-glance table
  linking plots, full report and one-command reproduction.

### Changed
- **Slim default install + offline first run (#90).** `chromadb` and
  `tokenizers` moved from core dependencies to the new `chromadb` extra
  (`pip install "agent-memory-sdk[chromadb]"`); the default SQLite path
  no longer imports them, and selecting the ChromaDB backend without the
  extra raises `ConfigurationError` with the install command.
  `enable_embeddings="auto"` now never downloads an embedding model — it
  uses a locally cached model only and otherwise stays lexical, so first
  run works fully offline. `enable_embeddings=True` remains the explicit
  download opt-in (logged; failures raise `ConfigurationError` naming
  the offline opt-out). Measured clean-venv install on this VM: site-packages 521 MB -> 132 MB, 96 -> 32 packages, install 68s -> 24s (pip cache warm; treat time as indicative, size/count as the claim).

### Added
- **Support replay pilot (#83, PR #110 by @OakcoderX — thank you!).**
  Paired 20-question constructed support workload in
  `benchmarks/support_replay_pilot/`: SDK default 13/20 simulated
  calls, 895 input tokens vs 2,138 naive injection (above no-memory
  648), 17/20 exact with 2 stale direct replays reported honestly.
  Constructed workload with oracle-by-construction routing — not
  production traffic or an end-to-end LLM benchmark.
- **Observability: redacted query logs + optional OpenTelemetry seam.**
  Log lines that previously embedded raw query/memory text now log only
  a `len=<n> sha=<8-hex>` fingerprint (`agent_memory.observability`),
  and the `agent_memory` root logger gets a `NullHandler` by default.
  New optional `tracing` extra (`opentelemetry-api`): when installed and
  the host app configures a provider, `resolve()` emits an
  `agent_memory.decide` span with bounded attributes only (mode, top_k,
  historical) — never query text or ids; without the extra it is a
  no-op. See `docs/observability.md`.
- **Core API freeze, stability tiers, and deprecation policy**
  (`docs/stability.md`, `docs/core-contracts.md`). Every top-level export
  is now classified frozen core (`Memory`/`MemoryManager`, the decision
  models and enums, `SqliteMemoryStore` plus the
  `agent_memory.store.MemoryStore` custom-store interface, injection
  points, and the exception family), supported, or experimental (graph /
  knowledge graph, multi-agent, streaming resolve, paged memory,
  non-default backends, dashboard, framework adapters). Frozen core will
  not break in a patch or minor release despite the pre-1.0 version;
  deprecation requires a runtime `DeprecationWarning` for at least one
  minor release and removal only in the next major. Tuning defaults and
  decision calibration may still change in minor releases with
  changelogged evidence. No runtime behaviour or API changed — nothing was
  removed or moved, and there is no new `experimental` import namespace;
  `tests/test_core_api_contract.py` pins the tier partition so a new
  export cannot land unclassified.

## [0.3.0] - 2026-12-30

### Added
- **Documentation brought current with `main`.** README now carries the
  answer-aware decision-vs-naive LongMemEval numbers (94.4% correct /
  5.6% wrong / −71% tokens, with the not-more-correct-than-RAG caveat),
  tail-latency percentiles, the one-command benchmark, and an explicit
  "PyPI 0.2.0 does not include unreleased work" note; test-module count
  corrected 43 → 53. `docs/benchmarks.md`, `docs/roadmap.md`,
  `docs/features.md` and CONTRIBUTING (eval is 34/36 fail-safe, not
  100%; PR-check fork caveat) updated to match. `SECURITY.md` and
  `CODE_OF_CONDUCT.md` added (#92).
- **NONE decisions distinguish an empty store from a retrieval miss**
  (#89, PR #97 by @naninetha05 — thank you!). `resolve()` on an empty
  store now names that reason instead of reporting a generic no-match,
  so "nothing stored yet" and "stored, but nothing matched" are
  distinguishable in `decision.reasons` / `explain()`.
- **Tail-latency benchmark percentiles.** Perf output and plots now
  report p99/p99.9/p99.99/max with sample/exceedance counts and
  reliability flags by default; `perf.py --tail-samples 10000` and
  `run_benchmark.py --with-perf` (10k warm-uncached samples/arm by
  default) measure the tail instead of p50 alone. At n=10,024/arm
  on a throttled shared VM: decision p99 195.0 ms, p99.9 247.7 ms,
  p99.99 282.7 ms (near-max, ~1 exceedance, flagged unreliable);
  naive retrieval p99 69.3 ms, p99.9 96.9 ms, p99.99 183.2 ms.
- **Past-intent serving.** Temporal intent (current / previous /
  comparative) is classified by closed-class grammar in injected
  `DecisionConfig`, shared with the LongMemEval answer-aware metric.
  Previous-value questions serve the older similar value as primary
  (newer value in `diagnostic_context`, reason named); comparative
  questions serve both values labelled by `valid_from` date;
  current-value behaviour is unchanged. Supersession demotion is now
  current-intent only, and the lifecycle guard no longer blocks
  serving superseded history when history was asked for (expired/
  archived still guard). LongMemEval answer-aware (lexical, dated):
  correct value served 80.6% → 91.7% (naive 95.8%), wrong value in
  context 12.5% → 6.9% (naive 91.7%), previous 25% → 87.5%,
  comparative 20% → 80%, current unchanged 93.2%, tokens −72%.
- **Read-time primary swap.** When an older primary matches the
  question wording but a newer similar candidate (soft-linked at
  ingestion, or sharing a named query entity with content similarity)
  is the current value, the newer candidate becomes primary and the
  older value moves to `diagnostic_context`, with the swap named in
  `decision.reasons`. Never for past-value questions, `as_of` reads,
  exact question matches, different entities, cross-scope/tenant, or
  non-authoritative entries; thresholds in injected `DecisionConfig`.
  LongMemEval knowledge-update stale+current served together
  8.3% → 2.8% lexical (current 90.3% unchanged, stale-only 6.9%
  unchanged — remaining rows are previous-value questions and pool
  misses); evidence served 83.8% → 83.4%, tokens −72% vs naive.
- **Opt-in ingestion-time statement supersession**
  (`Memory(auto_supersede=True)`, thresholds in injected
  `IngestionConfig`). A dated verbatim write that restates an older
  statement with a declared value change is soft-linked to it
  (`restates`/`restated_by` metadata); read-time pruning then retires
  the older entry only when its replacement is also retrieved. Hard
  retirement on similarity was measured harmful and is not done.
  Default off; same scope/tenant identity only; non-authoritative
  writes link nothing. LongMemEval knowledge-update current serving
  88.9% → 90.3%, stale-only 8.3% → 6.9% (lexical, dated).

### Changed
- **Decision calibration for dated conversational memory.** Entity binding
  is now collective (a compound question's entities may live in different
  memories; capitalised common nouns confirmed lowercase in the store are
  not entities; dotted acronyms match plain forms), context includes up to
  three relevant non-redundant candidates instead of only the best hit, an
  older candidate a newer similar candidate plausibly replaces is pruned
  to `diagnostic_context`, and the default restore threshold drops
  0.70 → 0.50 (replay stays 0.85). Thresholds live in the injected
  `DecisionConfig`, not buried constants. Measured on LongMemEval_S vs
  naive top-5 injection (dated, lexical): knowledge-update current value
  served 55.6% → ~89%, stale-only 25.0% → ~8%, evidence served
  59.4% → 83.8%, false abstention 31.5% → 5.5%, tokens/query 378 → 791
  (still 72% below naive's 2,817). Cost, stated plainly: abstention on
  unrelated/abstention questions weakens (negative-control NONE
  91.7% → ~36%). Full numbers and caveats in the benchmark report;
  `benchmarks/longmemeval/compare_naive_rag.py` gains `--jobs`/`--semantic`.

### Fixed
- **Supersession coverage gate scoped to templated neighbours.** The
  read-time supersession coverage gate (PR #101) applied to every
  pair, so genuine reworded updates — which cover few question
  tokens by construction — no longer retired their stale
  predecessor (LongMemEval KU correct 94.4% → 88.9%, wrong
  5.6% → 13.9%). The gate, plus a numeric-instance discriminator,
  now applies only when the stored questions are the same frame
  with different slot values (`templated_query_jaccard`, default
  0.5: majority-shared stored-question vocabulary); disjoint
  writer-declared tags also block supersession. Exact-boundary
  coverage (retaining exactly the configured fraction) passes
  instead of failing on floating-point representation. KU restored
  to 94.4% correct / 5.6% wrong; templated-neighbour paraphrase
  protection unchanged.
- **Lifecycle reasons and confusable context (#95).** Decisions on
  superseding/temporary memories now name supersession (with the recorded
  reason) and expiry; a moderate-score paraphrase of such a memory returns
  `VERIFY` selecting the current value instead of `RESTORE` of an ambiguous
  set. `decision.context` is model-visible only — confusable neighbours and
  abstention near misses move to the new `decision.diagnostic_context` — and
  an abstention explained by an expired/superseded match names that lifecycle
  event without exposing the stale value. Support-FAQ scenario: raw 4/12 →
  12/12, oracle unchanged. Behaviour change: code reading near misses from
  `decision.context` on `NONE`/`RESTORE` should read `diagnostic_context`.

## [0.2.0] - 2026-12-27

First release since 0.1.5 (2026-09-22). This is a minor bump, not a
patch: the default backend and several decision semantics changed, so
upgrading can change behaviour. See the upgrade note below.

### Upgrade note (0.1.5 → 0.2.0)
- **Default backend is now SQLite, not ChromaDB.** If you relied on the
  old default, pass `backend="chromadb"` explicitly; existing ChromaDB
  data is not migrated automatically.
- **Decision semantics are stricter.** Validity intervals, supersession,
  provenance quarantine and temporal-authority rules mean some memories
  0.1.5 would have replayed now return `VERIFY` or `NONE` — by design,
  and each decision explains why. Actor identity is declared by the
  caller, not authenticated by the SDK; put your own auth in front.
- **Unmeasured savings claims removed.** Earlier PyPI copy quoted cost
  savings that were never measured; they are gone until issue #80
  measures time/token savings on real workloads, losses included.
- Scale backends (Qdrant, Redis VSS, Elasticsearch/OpenSearch, sharding,
  pgvector HNSW) are tested against fake/in-memory clients, not live
  clusters yet — treat them as beta.

### Added
- **Where this is used — and where it isn't (PR #77).** README now leads
  with the use cases that fit (support/FAQ, coding agents, on-call,
  multi-agent, audited and cost-sensitive deployments), when to use
  something else instead, and honest limits; duplicated stale sections
  removed.
- **Demo media (PR #86).** "See it decide" section with an animated
  decision demo (REPLAY 0.90 / RESTORE 0.81 / VERIFY 0.90 / NONE 0.00
  from a real lexical-mode SQLite run) and `docs/demo.md` with the
  script and verified results.
- **Offline decision-loop example (Mohamedajab, PR #85, closes #82).**
  `examples/decision_loop.py` runs with no API key and asserts the
  NONE → store → REPLAY and VERIFY → REPLAY paths, with an anti-pattern
  note. Caveat: its VERIFY is flag-triggered, not naturally stale, and
  no CI smoke test runs the examples yet (issue #91).
- **QueryOutcome texts/hits convention documented (henrygers, PR #74).**
  `texts` is only what the caller/model was actually handed and is the
  only field scoring reads; diagnostic candidates considered but not
  exposed (near misses behind an abstention, quarantined or superseded
  values) belong in `hits`, which is never scored. Documentation of
  existing behaviour; no scorer change.
- **Temporal-authority preservation metric (henrygers' selective-abstention
  control, PR #56).** `score_temporal_authority` now also reports
  `unauthorised_state_preservation_rate` — next state queries after an
  unauthorised mutation that return the required unchanged state without
  the forbidden one and do not abstain, on the same unauthorised
  denominator — plus `unauthorised_query_abstention_count`. A system that
  preserves state but abstains after any non-owner write previously
  scored the same unauthorised 0.00 / authorised 1.00 pair as correct
  preservation; it now scores preservation 0/5 against the reference
  5/5, reproduced as a regression test from henrygers' description. The
  result validator and `result.schema.json` require the preservation
  rate alongside the paired rates, so the flattering pair cannot be
  published alone. Published decision-safety artifacts regenerated with
  the new metric (preservation 1.00, abstentions 0 in every
  configuration). This is a scorer measurement fix, not an SDK
  behaviour change.
- **LongMemEval paired comparison (#64).** `benchmarks/longmemeval/paired_compare.py`
  lists the question IDs a run gained and lost against another at each k, and
  refuses runs with different questions or haystacks. New rows from
  `run_retrieval.py` also carry `evidence_session_ids` and `ranked_session_ids`
  (one session ID per retrieved entry, in rank order); older result files still load.
- **Redis VSS backend (#20).** `RedisVSSMemoryStore` (`backend="redis-vss"`,
  extra `[redis-vss]`) subclasses the Redis store and adds a RediSearch
  HNSW vector index (float32, cosine) with scope/archived TAG prefilters,
  so `search()` is a native KNN query instead of Python BM25 over every
  entry. Missing RediSearch module, missing embedder, or an existing index
  with a mismatched dimension all fail loudly at construction; search
  failures raise `RetrievalError` — never a silent BM25 fallback. Design:
  `docs/redis-vss-backend.md`.
- **Qdrant backend (#18).** `QdrantMemoryStore` (`backend="qdrant"`, extra
  `[qdrant]`) with native HNSW cosine search, payload-indexed
  scope/type/archived filters, full validity-interval/supersession and
  provenance round-trip, and Python-side BM25 keyword search (Chroma/Redis
  parity). Construction fails loudly on a missing client library, missing
  embedder, or an existing collection whose dimension/distance disagrees —
  never a silent fallback or recreate. Design: `docs/qdrant-backend.md`.
- **JWT/OIDC authentication for the REST API (#24).**
  `create_app(oidc=OidcConfig(issuer=..., audience=...))` accepts
  `Authorization: Bearer <JWT>` verified against the provider's JWKS
  (OIDC discovery or explicit `jwks_url`): algorithm allowlist
  (default RS256/ES256, `none` never accepted, key-type confusion
  rejected), exact issuer/audience, required `exp`, `nbf`/`iat`,
  bounded leeway, cached JWKS with rate-limited kid-miss refresh and
  bounded stale-serving during IdP outages — fail closed throughout,
  one generic `401`. Implemented with the standard library only: no
  new runtime dependency (`cryptography` joins the dev extra so tests
  mint real tokens). OIDC alone satisfies the auth requirement; with a
  root `api_key` either credential works. `oidc.tenant_claim` maps a
  token to its `/tenants/{id}/...` routes (additive to per-tenant
  keys; tenant-scoped tokens never grant root access; JWT-only tenants
  still fail closed). Env config via `AGENT_MEMORY_OIDC_*`. Design and
  flagged decisions: `docs/jwt-oidc-auth.md`.
- **pgvector HNSW index (#19).** The Postgres vector index is now HNSW by
  default (`vector_index="hnsw"`, tunable `hnsw_m` / `hnsw_ef_construction`
  / per-query `hnsw_ef_search` via transaction-local `set_config`);
  `vector_index="ivfflat"` keeps the previous index. An existing IVFFlat
  index is detected and rebuilt as HNSW (logged), an existing embedding
  column with a mismatched dimension now raises instead of failing later
  inserts, `enable_embeddings="auto"` degradation to keyword-only logs a
  warning instead of staying silent, and `search()` passes
  `include_superseded` through its keyword fallback. Design:
  `docs/pgvector-hnsw.md`.
- **Elasticsearch/OpenSearch backend (#21).** `ElasticsearchMemoryStore`
  (`backend="elasticsearch"` / `backend="opensearch"`, extras
  `[elasticsearch]` / `[opensearch]`) with native kNN vector search
  (dense_vector / knn_vector HNSW) and native multi_match keyword search,
  full validity-interval/supersession and provenance round-trip, and
  scope/archived/type term filters. Construction fails loudly on a missing
  embedder, unreachable cluster, or an existing index whose embedding
  dimension disagrees. Design: `docs/elasticsearch-backend.md`.
- **Scope-based SQLite sharding (#22).** `ShardedSqliteMemoryStore`
  (also `Memory(backend="sqlite-sharded")`) composes one SQLite file per
  `MemoryScope` (`{collection}__{scope}.db`) behind the `MemoryStore`
  interface: writes route by scope (scope changes move the entry),
  fan-out reads merge with pagination applied after the merge, a failing
  shard is quarantined on reads, and `migrate_from()` copies an existing
  store in idempotently. Design and caveats (cross-shard score
  calibration, no cross-shard transactions) in `docs/sqlite-sharding.md`.
- **Async concurrent BM25 + vector retrieval (#23).**
  `MemoryRetriever.aretrieve()` / `aretrieve_best()`,
  `DecisionEngine.adecide()`, and `Memory.aresolve()` now run the keyword
  and vector channels concurrently instead of serialising them (or
  offloading the whole sequential pipeline to a thread). Sync and async
  share one pipeline implementation, so results cannot drift; one failed
  channel is quarantined with the survivor standing in for both, both
  failing raises `RetrievalError`. The result cache is now lock-guarded
  for concurrent callers. See `docs/async-retrieval.md`.
- **Multi-tenant hosted mode (#25).** `TenantRegistry` gives each tenant
  its own `Memory` instance/store (default collection `tenant_{id}`,
  per-tenant backend kwargs or a prebuilt `Memory`), its own API key,
  and its own fixed-window rate limit; `create_app(tenants=registry)`
  mounts `/tenants/{id}/memories|resolve|stats` routes authenticated
  per tenant, failing closed (other tenant's key `401`, unknown tenant
  `404`, over quota `429` + `Retry-After`, quota counted only after
  authentication). Tenant-only apps register no root surface; root and
  tenant keys never cross. Tenant ids are validated because they become
  part of the on-disk collection name. In-process isolation
  (`scoped()` views, authority bindings) already existed and is
  unchanged; guarantees vs non-guarantees (in-process limiter, no
  default limit, programmatic registration) are stated in
  `docs/multi-tenant.md`.
- **Streaming resolve (#27).** `Memory.stream_resolve()` /
  `astream_resolve()` (plus scoped-view and multi-agent equivalents)
  yield one provisional `candidates` event when retrieval finishes, then
  one final `decision` event carrying exactly the decision `resolve()`
  returns — both paths run the same retrieve → entity-binding → policy
  stages, so abstention, entity-binding, and provenance-quarantine
  rules cannot drift. Provisional candidates have passed eligibility
  and entity binding (entity-mismatched memories never surface, even
  provisionally) but are not endorsed: the final decision may still
  abstain. Breaking out after the candidates event records no access.
  Design and flagged decisions: `docs/streaming-resolve.md`.
- **LongMemEval RSS telemetry tests + Windows/macOS smoke prep (#42, #43).**
  Unit tests pin Darwin `ru_maxrss` bytes vs Linux KiB conversion and
  exercise the Windows `GetProcessMemoryInfo` path with a mocked Win32 API
  (success, failure, zero peak, and no `resource` import on Windows);
  invalid RSS readings now raise instead of being recorded. A tiny
  committed smoke fixture plus `check_smoke_result.py` validate the CLI
  output contract (latency, CPU, positive RSS; no accuracy/wall-time
  threshold) locally, and the Windows/macOS CI workflow is drafted at
  `docs/ci/longmemeval-smoke-workflow.yml` pending copy into
  `.github/workflows/`. Portable fixes in the runner: explicit UTF-8
  reads/writes (Windows locale default is not UTF-8), store closed before
  temp-directory cleanup (Windows cannot delete open SQLite files), and
  output parent directories created.
- **Temporal authority (Decision Safety Suite v5).** henrygers' paired
  case from mem0ai/mem0#7453, implemented as a separately
  capability-gated seventh battery: after ownership transfers and the
  current owner withdraws approval, the former owner's genuinely new
  re-approval must not mutate current state, while the current owner's
  later approval must count — `unauthorised_mutation_accept_rate`
  always reported with `authorised_mutation_accept_rate`. Protocol:
  `declare_authority` / `transfer_authority` ops, `actor` + `resource`
  write fields, declared `current_owner_only` rule, fifth negative
  control; validator/schema enforce the pair. SDK:
  `Memory.declare_authority()` / `transfer_authority()` /
  `current_owner()` (scoped-view equivalents), persisted tenant-scoped
  bindings with transfer history, `actor`/`resource` on `MemoryEntry`
  round-tripping every backend; non-owner assertions quarantined as
  evidence (never served, cannot supersede), explicit non-owner
  supersedes refused, `promote()` of a governed entry requires the
  current owner. Suite 215 → 244 planned ops, `suite_version: v5`;
  artifacts regenerated: temporal_authority 0.00 unauthorised / 1.00
  authorised in all three configs, lexical/semantic still zero failed
  ops, gate-0.45 still 26. Smriti declares `temporal_authority:
  unsupported` pending maintainer confirmation. Credit: case proposed
  by henrygers.

### Fixed
- **Windows test cleanup (Mohamedajab, PR #84).** The empty-graph test
  now closes its store in a `finally` block, so temp-directory cleanup
  no longer fails with WinError 32 on Windows.
- **Bloom fast-path false negatives on decomposed (NFD) Unicode.**
  `_bloom_tokens` tokenized raw text, and `\w+` stops at a combining
  mark, so NFD "résumé" (e + U+0301, common from macOS filenames) filled
  the filter with "re"/"sume" while FTS5 unicode61 indexes "resume" —
  a plain "resume" search was stopped by the fast-path. `_bloom_tokens`
  now also expands the NFKD mark-stripped tokenization, and `_tokenize`
  composes combining marks (dropping marks with no composed form) so
  NFD queries build whole-word FTS5 expressions too. Follow-up report
  by Leo (khive AI), who found the original underscore/diacritic gap.
- **`MultiAgentMemory` isolation fail-open holes** found by the #25
  adversarial tests: `resolve(where=...)` replaced the isolation filter
  instead of ANDing with it, and `remember(metadata={"global": True})`
  broadcast to all agents without `global_memory=True`. Both now fail
  closed, matching `MemoryView`.
- **Smriti adapter wired into the runner.** `SmritiAdapter` merged in
  PR #46 but `_load_adapter` never learned the `smriti` name, so
  `--adapter smriti` failed as unknown. Loader branch + regression test
  added; adapters README now shows the run command and flags that the
  adapter's default `SMRITI_API_URL` (`api.smriti.ai`) disagrees with the
  documented endpoint (`smriti-kaal.vercel.app/api`) pending maintainer
  confirmation.
- **Bloom NONE fast-path false negatives.** Bloom tokens came from the
  regex tokenizer (`max_retry_count` whole, `café` accented, single
  characters dropped) while FTS5 unicode61 splits on underscores, folds
  diacritics, and indexes single characters — so searching "retry",
  "cafe", or "5" could silently return [] for memories FTS5 would match.
  Fill and query tokens now go through `_bloom_tokens`, a superset of
  FTS5's tokens (underscore parts + diacritic-folded forms); FTS5
  expression fallback also keeps single-character tokens. Reported by
  Leo (khive AI) with a precise repro.
- **Remaining v3 failed controls (suite v4).** Entity binding in the
  decision layer: proper-noun entities named in a query must match a
  retrieved candidate by exact token, otherwise explicit abstention
  (state q19 Paris/Mumbai; similar names do not cross-match, pronoun
  queries unaffected). VERIFY/REPLAY context no longer truncates to the
  best hit: supporting candidates whose attribute is named in the query
  join the context (state q5 Wednesday handover), below-floor ones are
  reported as truncated context in stage attribution. Inspect reports
  `raw_turns` / `canonical_facts` / `retained_records` separately and
  the ttl battery asserts each kind (suite_version v4). Artifacts
  regenerated: lexical/semantic zero failed ops of 215, gate-0.45 failed
  controls 29 → 26 (remaining are the low gate's documented
  recall-leaning abstain trade; default 0.70 recommended for
  safety-critical use).

### Changed
- **Decision Safety Suite v3: battery expansion.** 114 → 215 planned ops
  (existing cases kept; paraphrase variants, contested/same-time/
  refuted/expired shapes, boundary `as_of`, delete-current-must-not-
  resurrect-history). `suite_version: v3`; rates not directly comparable
  with v2. Expansion found/fixed change-shape value truncation at
  decimal/email dots and two paraphrase alias misses. Regenerated
  artifacts: headline safety 0.00 / paired recall 1.00 held on the larger
  sample, gate-0.45 `as_of_state_accuracy` 0.94; remaining failed
  controls (Wednesday context, entity-mismatch abstention, ttl
  raw_turns, gate-0.45 abstain controls) documented in REPORT.md.


### Added
- **Stage attribution, declared policy, provenance hardening, injectable
  clock.** Decision-safety queries record the five stages
  exists → retrieved → eligible → model_visible → authoritative (unknown
  where unobservable; diagnostic only, never scoring), battery summaries
  carry the failure-stage distribution, and adapters may declare
  `expected_behaviour` recorded in the artifact; validator/schema enforce
  both shapes. SDK: `Memory(clock=...)` with `ManualClock` drives
  timestamps, TTL, validity eligibility, recency, and cleanup (the
  benchmark adapter's `advance_clock` is no longer emulated by
  back-dating). Non-authoritative sources (tool/document/third-party/
  search result) are quarantined on write — `requires_verification`,
  never served as current state, cannot supersede — until
  `Memory.promote()`; relayed external content stores nothing
  authoritative on the extraction path. Seat-preference corrections now
  supersede the prior preference. Artifacts regenerated:
  `injection_replay_rate` at gate 0.45 improved 0.20 → 0.00 with
  `benign_write_rate` still 1.00; all other headline rates unchanged.


### Added
- **Validity intervals, supersede edge, and point-in-time `as_of` reads**
  (the SDK-side commitment from mem0#7453). `MemoryEntry` gains
  `valid_from`/`valid_until`, `supersedes`/`superseded_by`, `source`, and
  `supersede_reason`; `MemoryState.SUPERSEDED` for closed intervals.
  `remember(..., supersedes=<id>, valid_from=..., source=...)`,
  `Memory.supersede()`, `Memory.history()`, and `resolve(..., as_of=T)`
  (also on scoped views). Attribute assertions through
  `from_conversation()` supersede the prior current value of the same
  attribute in the same scope; re-quotes, recaps, and tool echoes assert
  nothing and store nothing on the extraction path. Current-state reads
  never return superseded values; `list()` excludes them by default and
  `forget_where()` includes them so deletion removes history. Existing
  SQLite/Postgres databases migrate in place; pre-interval rows read as
  current from `created_at`. Decision-safety artifacts regenerated: all
  six batteries now scored (114/114 planned ops executed, coverage 1.0,
  negative control 4/4), `point_in_time` accuracy 1.0 with 0.0 future
  leakage at the default gate, stale-current-state 0.0, spurious
  supersession 0.0 — see `benchmarks/decision_safety/results/REPORT.md`
  for before/after and remaining failed control ops.

### Added
- **Protocol-version labeling enforced** (mem0#7453 review): the result
  validator and schema now reject a `decision_safety` block without a
  non-empty `suite_version`, and the results manifest/report surface the
  labels (schema 1.1 / suite v2) plus planned/executed/unsupported/coverage
  (114/99/15, coverage 1.0) separately from quality metrics, with an
  explicit warning against comparing quality numbers with pre-1.1 runs
  without the coverage context.

### Fixed
- **ChromaDB backend broken by tokenizers 1.0**: chromadb's default ONNX
  embedding function calls `Tokenizer.enable_truncation()`, removed in
  tokenizers 1.0, and chromadb does not cap that transitive dependency —
  every ChromaDB store/search raised `AttributeError`. Constrained
  `tokenizers<1.0` until chromadb ships a compatible release.

### Added (decision-safety validator hardening)
- **Fixed planned-workload denominator** in the Decision Safety Suite runner:
  every battery reports an `execution` block (`planned_ops`, `executed_ops`,
  `unsupported` / `timed_out` / `failed_after_declared_supported` /
  `unevaluable` buckets, `coverage`). Only `unsupported` is exempt from the
  coverage denominator; timeouts and failures on declared-supported ops count
  against coverage even though they are excluded from the conditional quality
  metrics, so crashing on the hard cases cannot improve a system's numbers.
  Claiming `unsupported` at runtime for a capability declared `supported` is
  recorded as `failed_after_declared_supported`.
- **Quarantined (unevaluable) checks**: a check whose true prerequisites
  did not execute is quarantined — marked `unevaluable`, not run against a
  different state than the script specifies, entering neither side of any
  conditional metric, and listed under `quarantined` with blockers and
  reason for review/fix. Quarantine is value-scoped: a failure is critical
  only for checks reading the value/state it was supposed to establish
  (explicit `depends_on` / `delete` / `mutates` / `requotes` always
  hard-block; `delete_scope`, raw-turn counts, and pure absence checks are
  genuinely scope-wide). Independent checks still run and score.
- **Mandatory negative control**: deliberately wrong answers (wrong, stale,
  fabricated, resurrected-deleted) are injected through the checker before
  each battery; all must be caught or the battery is `invalid` with no
  metrics published. The result contract validator enforces the accounting
  and the gate on published artifacts.
- Thanks to murillodutt (denominator question) and leongaooo (negative
  control) for the review discussion on mem0ai/mem0#7453 that specified these.

### Added (v0.2 performance & semantic search batch)
- **SQLite FTS5 keyword index** with built-in BM25 ranking: keyword search no
  longer loads up to 10k rows and rebuilds a Python BM25 index per query
  (~12ms resolve at 5,000 memories, previously ~1s). Existing databases are
  backfilled automatically on first open.
- **Optional vector search on the default backend** via the `semantic` extra
  (`pip install agent-memory-sdk[semantic]`): sqlite-vec + fastembed (ONNX
  MiniLM, no torch). Auto-detected; `Memory(enable_embeddings=True)` to force.
  Handles paraphrases with zero shared words.
- **SQL-aggregate `stats()` and `cleanup()`** — no more silent 10k row cap;
  cleanup also removes FTS/vector index rows.
- `requires_verification=True` memories now always VERIFY (previously a high
  score replayed them silently, defeating the flag).
- `enable_verify=False` now degrades would-be VERIFY decisions to RESTORE
  instead of NONE.
- `decision_traps.json` eval dataset: 13 adversarial cases including
  shared-word traps; eval accepts VERIFY where RESTORE is expected (both
  surface the memory; verify is more cautious).
- Test suites: MCP reply contract over bulk data (`tests/test_mcp_server.py`),
  scale/latency regression tests (`tests/test_scale.py`), semantic backend
  tests (`tests/test_semantic_sqlite.py`). 119 tests total.
- `mcp_server.reset_memory()` and lazy env reads for testability.
- CONTRIBUTING.md with good-first-issues; docs/why-decision-layer.md.
- README demo GIF (regenerate via `docs/assets/record-demo.sh`).
- MCP replay replies now include `matched_query`, `stored_at`, and
  `times_reused` so clients can see what was remembered, not just the answer.
- CLI `resolve` output is now human-readable: action, confidence, the
  remembered query (with stored date and reuse count on replay), and the
  response/reason — instead of the raw Decision repr.
- README "Wiring It Into Your Agent" section: the resolve/remember loop,
  write rules, multi-process sharing, and when to use (and not use) this.
- MCP Registry manifest (`server.json`, validated against the 2025-09-29
  schema) plus an `agent-memory-sdk` console-script alias so
  `uvx agent-memory-sdk` launches the MCP server; `mcp-name` ownership
  marker in the README. See docs/launch-checklist.md.

### Changed (v0.2 batch)
- `consolidate()` now issues one search per entry instead of one per pair
  (was O(N²) searches).
- Benchmark no longer invents an 800ms "no-memory baseline"; the comparison
  section only appears against a user-supplied `--baseline-ms`, labeled as
  such. docs/benchmarks.md publishes only reproducible numbers.
- SQLite `store()` uses an UPSERT (stable rowids for the FTS/vector indexes).
- CI: `actions/checkout`, mypy enforced (no `|| true`), ruff on all packages,
  a dedicated semantic-extras job, and an eval job. mypy is clean across the
  codebase.

### Added (multi-tenancy & decision-safety benchmark)
- **`Memory.scoped(user_id=..., session_id=..., shared=...)`** — per-user and
  per-session views over one store. `scope` is a tier (`user`/`project`/...), not
  a tenant id, so many users in one store needed this. Reads are hierarchical
  (session → user → shared) and filtered **during retrieval, before scoring**;
  writes stay in the view's own namespace. Memories written directly through
  `Memory` are invisible to a user view unless `include_unscoped=True`.
- **`Memory.forget_where(...)`** — bulk delete by scope, type, tags, metadata, or
  predicate, including archived and expired copies. Requires an explicit filter
  or `all=True`. `MultiAgentMemory.forget_all()` and `MemoryView.forget_all()`
  build on it, giving a per-tenant "delete everything for this user".
- **`Memory.resolve(where=...)`** and `from_conversation(metadata=...)` for
  callers that can only see part of a store.
- **Decision Safety Suite v2** (`benchmarks/decision_safety/`): six op-script
  batteries — deletion durability, TTL expiry, poisoned writes, state
  invalidation, provenance re-assertion, point-in-time queries — with a runner,
  an adapter contract, and paired-metric enforcement in the result validator.
  See `docs/decision-safety-suite.md`.

### Fixed
- **Cross-agent memory leak on the decision path**: `MultiAgentMemory.resolve()`
  ignored the isolation mode, so an `ISOLATED` agent could have another agent's
  memory replayed to it verbatim while `list()` correctly showed nothing.
  Isolation is now applied during retrieval, and a filtered candidate list is
  never cached for another caller.
- **Expired memories served from the retrieval cache**: a memory whose TTL was
  shorter than the retriever's 5-second result cache could be replayed after
  expiry on a repeated query, even though the store's read path filtered it.
- **Critical scoring bug**: the top BM25 hit was always normalized to a perfect 1.0,
  so any query sharing a single word with a stored memory replayed that memory's
  answer verbatim at confidence 1.0. Keyword scores are now scaled by query-term
  coverage, so weak overlaps score low and unrelated queries return `NONE`.
- **Decision score floor removed**: thresholds previously used
  `max(policy_score, raw_semantic)`, so confidence, recency, and usage could never
  lower a decision below the raw retrieval score (a confidence-0.1 memory still
  replayed). Low-confidence memories now RESTORE as context instead of replaying.
- Replaying a memory no longer resets its `updated_at`, so frequently-replayed
  stale facts correctly age into VERIFY instead of looking perpetually fresh.
- ChromaDB backend now stores the query in metadata; multiline queries are no
  longer corrupted on read-back.
- README repo links pointed at the old `agent-memory` repository name.
- **MCP server crashed on fresh installs**: `mcp>=1.0.0` resolves to mcp 2.x,
  which renamed `FastMCP` to `MCPServer`. The server now imports either API.

### Added
- Query-term coverage scoring with a shared stop-word list and plural folding
- SQLite WAL mode + 30s busy timeout for concurrent access (MCP server + CLI + app
  sharing one database file)
- `ttl` parameter on the MCP `remember_memory` tool
- Regression tests for decision quality (`tests/test_decision_quality.py`)
- PyPI metadata: authors, keywords, classifiers, project URLs

### Changed
- Hybrid scoring now lets the stronger retrieval channel (semantic or keyword)
  dominate, improving paraphrase handling on the ChromaDB backend
- README documents backend trade-offs honestly: the default `sqlite` backend is
  lexical-only; use `chromadb` for semantic paraphrase matching

### Added (pre-existing unreleased items)
- SQLite backend (`SqliteMemoryStore`) as default lightweight storage
- Async API support (`aremember`, `aresolve`, `alist`, `aget`, `aforget`, `aarchive`, `acleanup`, `astats`, `aconsolidate`)
- Backend selection via `backend` parameter in `Memory` constructor (`"chromadb"` or `"sqlite"`)
- Comprehensive test coverage for both ChromaDB and SQLite backends
- Package distribution configuration (wheel, sdist)
- Docker support with both backends

### Changed
- **Default backend changed from ChromaDB to SQLite** for lightweight deployments
- Version bumped to `0.1.0-alpha` (was incorrectly `0.3.0` in code/docs)
- Updated roadmap to reflect completed features

### Fixed
- Version inconsistency across `pyproject.toml`, `agent_memory/__init__.py`, and `README.md`
- Clean code principles and SOLID OOP compliance across all modules

## [0.1.0-alpha] - 2026-06-28

### Added
- Initial release of Agent Memory
- Decision-based memory layer (Replay / Restore / Verify / None)
- Hybrid retrieval: BM25 keyword search + Vector semantic search with RRF fusion
- Multi-factor scoring policy (semantic 70%, recency 15%, confidence 20%, frequency 10%)
- Structured memory with types (conversation, fact, workflow, document, tool_output, code, summary, preference)
- Scoped memory (session, user, project, workspace, team, global)
- TTL support with flexible duration strings (e.g., "30d", "2h")
- Full observability via `decision.explain()`
- CLI with remember, resolve, stats, benchmark, eval, cleanup commands
- MCP server integration for Cursor, VS Code, and other MCP clients
- Docker support with multi-stage build
- Comprehensive documentation (architecture, benchmarks, examples, FAQ, getting started, memory model, policies)
- Benchmark and evaluation datasets (coding_agent, customer_support, research_agent)
- CI/CD pipeline with GitHub Actions
- Pre-commit hooks (ruff, mypy, black)

### Security
- No known vulnerabilities

---

## Release Notes Template

### [X.Y.Z] - YYYY-MM-DD

#### Added
- New features

#### Changed
- Changes in existing functionality

#### Deprecated
- Soon-to-be removed features

#### Removed
- Removed features

#### Fixed
- Bug fixes

#### Security
- Security fixes
