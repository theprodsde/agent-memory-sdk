# API stability and deprecation policy

This document freezes the core Python API of `agent-memory-sdk` and labels
everything else, so adopters can tell what they may build on, what may still
move, and how a removal will be announced. It takes effect with the first
release that ships it; it changes no runtime behaviour and removes nothing.

How to use each component correctly is in
[core-contracts.md](core-contracts.md). Release mechanics are in
[release.md](release.md).

## The three tiers

Every name in `agent_memory.__all__` belongs to exactly one tier.
`tests/test_core_api_contract.py` pins that partition: adding a top-level
export without classifying it here (and in the test) fails CI, on purpose.
Classifying a new export is part of adding it.

### 1. Frozen core

Import these from the top level (`from agent_memory import Memory, ...`).
Within the policy below they will not be removed, renamed, or changed
incompatibly in a patch or minor release:

- **Entry point:** `Memory`, `MemoryManager` (the same class; `MemoryManager`
  is a permanent alias, not a subclass), `MemoryView` (returned by
  `Memory.scoped(...)`)
- **Models:** `MemoryEntry`, `MemoryDecision`, `RetrievalResult`
- **Enums:** `MemoryAction`, `MemoryType`, `MemoryScope`, `MemoryState`
  (member names and string values)
- **Default store:** `SqliteMemoryStore`, plus the custom-store contract
  `agent_memory.store.MemoryStore` (see below — it is deliberately not a
  top-level export today, and its module path is part of the freeze)
- **Injection points:** `DecisionPolicy`, `DefaultPolicy`, `DecisionConfig`,
  `IngestionConfig`
- **Exceptions:** `AgentMemoryError`, `BackendConnectionError`,
  `ConfigurationError`, `DecisionError`, `ExtractionError`,
  `MemoryNotFoundError`, `MemoryStoreError`, `MemoryWriteError`,
  `RetrievalError` (including the subclass relationships:
  `MemoryNotFoundError` and `MemoryWriteError` are `MemoryStoreError`s, and
  every SDK exception is an `AgentMemoryError`)
- `agent_memory.__version__`

For `Memory`, the frozen methods are `remember` / `aremember`,
`resolve` / `aresolve`, `get` / `aget`, `list` / `alist`, `forget` /
`aforget`, `forget_where` / `aforget_where`, `supersede`, `history`,
`archive` / `aarchive`, `cleanup` / `acleanup`, `stats` / `astats`,
`scoped`, `format_restore_context`, and `format_verify_context`, with the
argument names and return types documented in
[core-contracts.md](core-contracts.md). Other `Memory` methods
(`stream_resolve`, `paged`, `knowledge_graph`, `from_conversation`,
authority and confidence-feedback methods, …) follow the tier of the
feature they belong to, below.

For the models, existing field names and types are frozen. New fields may
be added in a minor release only with a default, so old payloads still
validate and old code that constructs or reads the models keeps working.

For `DecisionConfig`, `IngestionConfig`, and `DefaultPolicy`, the class
names and keyword construction are frozen, and removing or renaming a
field/parameter follows the deprecation process. Their *default values* are
tuning, not API: a default may change in a minor release when benchmark
evidence supports it, and the change is called out in `CHANGELOG.md`.
The same applies to `Memory`'s threshold defaults and to decision
outcomes: the freeze covers the shape and meaning of a decision
(`REPLAY` / `RESTORE` / `VERIFY` / `NONE`, model-visible `context` vs
diagnostic-only `diagnostic_context`), not the exact score a given query
produces. Calibration fixes ship in minor releases with numbers, not
silently.

### 2. Supported public API

Public, documented, and intended for real use, but not frozen: these may
gain parameters, fields, or members in a minor release, and an incompatible
change follows the deprecation process where practical. Pin a minor version
(`agent-memory-sdk~=0.3`) if you depend on their finer details.

- `DecisionEngine` (advanced direct use; most callers go through `Memory`)
- `ManualClock`, `configure_debug_logging`, `get_logger`
- `EntityExtractor`, `ExtractedMemory`
- `ConfidenceEvent`, `ConfidenceLearner`, `ConfidenceUpdate`
- `FusionStrategy`, `LinearFusionStrategy`, `RRFFusionStrategy`
- `AuthorityBinding`, `CURRENT_OWNER_ONLY`, `AttributeFact`, `TurnKind`,
  `classify_turn`
- `Tenant`, `TenantRegistry`, `FixedWindowRateLimiter`
- `AuthError`, `JwtVerifier`, `OidcConfig`
- Eval: `EvalDataset`, `EvalFailure`, `EvalResult`, `format_eval_report`, `run_eval`,
  `run_eval_suite`
- Benchmarks: `BenchmarkDataset`, `BenchmarkHarness`, `BenchmarkResult`,
  `HarnessConfig`, `HarnessResult`, `format_benchmark_report`,
  `run_benchmark`

### 3. Experimental

Usable and tested, but the surface may change in a minor release. Changes
are noted in `CHANGELOG.md` with a migration note, but there is no
deprecation-warning guarantee. Pin an exact version if you depend on these.

- **Graph / knowledge graph:** `MemoryEdge`, `MemoryGraph`,
  `KnowledgeGraph`, `KnowledgeEntity`, `KnowledgeRelation`, `GraphBuilder`,
  `EntityType`, `RelationType`, `EntityExtractionStrategy`,
  `CompositeExtractionStrategy`, `PatternExtractionStrategy`,
  `SpacyExtractionStrategy`, `ExtractionResult`, and
  `Memory.knowledge_graph()` / `Memory.refresh_graph_scores()`
- **Multi-agent:** `MultiAgentMemory`, `IsolationMode`
- **Streaming resolve:** `ResolveEventKind`, `ResolveStreamEvent`, and
  `Memory.stream_resolve()` / `Memory.astream_resolve()`
- **Paged memory:** `PagedMemory`, `PagedContext`, and `Memory.paged()`
- **Non-default backends:** `ShardedSqliteMemoryStore` and the
  `backend="sqlite-sharded" | "chromadb" | "redis" | "redis-vss" |
  "postgres" | "qdrant" | "elasticsearch" | "opensearch"` selectors,
  including their backend-specific constructor kwargs and the optional
  extras that install them (`redis`, `postgres`, `qdrant`, … in
  `pyproject.toml`). The `MemoryStore` interface they implement is frozen;
  their own knobs and server-side schemas are not.
- **Dashboard and framework adapters:** `agent_memory.dashboard`
  (`agent-memory-dashboard`, the `dashboard` extra) and
  `agent_memory.adapters` (LangChain / LlamaIndex, their extras)

"Experimental" is a stability label, not an import path: there is no
`agent_memory.experimental` package today, and this policy does not move
any import. If an experimental namespace is ever introduced, the old import
paths will keep working through the deprecation process below rather than
breaking in place.

## Other surfaces

The CLI (`agent-memory`), the MCP server (`agent-memory-mcp`), and the REST
API (`agent-memory-api`, the `api` extra) are separate surfaces documented
in [cli.md](cli.md) and [mcp.md](mcp.md). They are not covered by the
Python core freeze; user-visible changes to them are changelogged, and
behaviour changes that break scripts (for example an exit-code change) are
called out as such in `CHANGELOG.md`.

Anything not listed above — names starting with `_`, and modules or helpers
not named in this document — is private, even if Python lets you import it.
Private names may change in any release.

## Versioning and deprecation

The project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(see also [release.md](release.md)). Because the SDK is still pre-1.0,
where SemVer alone would permit breaking changes in a minor release, this
policy is deliberately stricter for the frozen core:

- **Patch (`0.x.y`):** bug fixes only. No API removal, rename, or
  incompatible signature/field change in any tier.
- **Minor (`0.x.0`):** new features and new optional parameters/fields with
  defaults. Frozen core does not break. Supported API may evolve;
  experimental API may change, with a changelog migration note.
- **Major (`1.0.0`, then `2.0.0`, …):** the only place a frozen-core name
  is removed or changed incompatibly.

Deprecating a frozen-core or supported name takes all of:

1. A `DeprecationWarning` at runtime naming the replacement, emitted for at
   least one full minor release before removal. (Warnings are how Python
   users actually see this; a changelog line alone is not a deprecation.)
2. A `Deprecated` entry under `[Unreleased]` in `CHANGELOG.md` stating the
   replacement and the earliest removal version.
3. Removal only in the next major release, never in the minor that
   introduced the warning.

Two narrow exceptions, both still changelogged: a change required to fix a
security hole or data-loss bug may land in a patch/minor release without
the full deprecation cycle, with the reason stated plainly; and obviously
broken behaviour (a crash, a wrong exit code, a decision that leaks
diagnostic candidates into model-visible context) may be fixed without
preserving the broken output.

## What this means for adopters

- Build on the frozen core and upgrade minor releases freely; read the
  changelog for tuning/default changes that may shift decision outcomes.
- Use supported API with a minor-version pin if you need its details to
  hold still.
- Use experimental features knowing they may move in a minor release; pin
  an exact version and budget a small migration on upgrade.
- Do not import private names, and do not parse human-readable strings
  (`decision.reason`, `decision.explain()`, log lines) as API — branch on
  `decision.action` and the structured fields instead.
