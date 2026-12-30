# Where to use Agent Memory — and where not to

Agent Memory sits between your agent and its past. Before an LLM call,
`memory.resolve(query)` decides whether a remembered answer may be
**replayed** as-is, **restored** as context, must be **verified** first,
or should be **ignored** (`NONE`) — with scores you can inspect via
`decision.explain()`. It is for agents whose answers repeat, whose facts
go stale, or whose memory writes cannot all be trusted.

## Fits well

| Setting | What the decision layer buys you |
|---|---|
| Support / FAQ agents | Repeat questions replay without an LLM call; a policy change routes old answers to VERIFY instead of silently serving them |
| Coding agents | Project conventions restored fresh each session instead of re-derived; a convention from a different repo/owner does not leak in |
| On-call / incident agents | A remembered fix is reused only if it still matches; a drifted environment is refused with reasons, not re-applied blindly |
| Multi-agent systems | Shared memory with namespaces, tenant isolation and provenance; external/untrusted writes are quarantined until promoted |
| Regulated or audited workflows | Every reuse is traceable to a stored entry, its validity interval, who wrote it, and why it scored as it did |
| Cost-sensitive pipelines | REPLAY skips the model call entirely; NONE stops irrelevant memory inflating every prompt |

Start with [Getting Started](getting-started.md), then the
[core contracts](core-contracts.md) for correct use and
[stability tiers](stability.md) for what is frozen vs experimental.
Measured results and caveats: [Benchmarks](benchmarks.md).

## Use something else when

- You need document RAG over a corpus of files — use a vector database;
  this stores query→answer *experiences*, not a document index.
- You need a temporal knowledge graph of entities and relationships —
  Graphiti/Zep model that natively; here validity intervals and
  supersede edges cover "which fact was true when", not graph traversal.
- You want the LLM to manage its own memory autonomously — that is
  Letta's model; here decisions are deterministic and scored, with no
  LLM in the loop.
- Your agent never sees similar queries twice, or answers must always
  be freshly generated — memory adds latency and risk for no saving.
- You need a source-of-truth database — this is agent knowledge with
  TTL/decay/confidence, deliberately not a system of record. Do not
  store secrets in memories.

## Honest limits today

- Extraction is heuristic, not LLM-grade: `from_conversation()` will
  miss nuance a model-backed extractor catches.
- Actor identity is declared, not authenticated: temporal-authority
  rules check who a write *claims* to be; pair with your own auth
  (JWT/OIDC support is included for the REST API).
- Scale backends (pgvector, Qdrant, Redis VSS, Elasticsearch/OpenSearch,
  SQLite sharding) are tested against fakes/in-memory clients, not yet
  live clusters — treat them as experimental/beta. The default
  SQLite/FTS5 path is the frozen core.
- Published retrieval numbers are a LongMemEval proxy, not end-to-end
  answer accuracy; see [Benchmarks](benchmarks.md) for what is and is
  not claimed.
