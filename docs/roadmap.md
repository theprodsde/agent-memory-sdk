# Roadmap & Current Status

Track live progress on the **[GitHub Project board →](https://github.com/users/theprodsde/projects/2)**

## Latest published: v0.2.0; v0.3.0 prepared, not yet tagged/published

Unreleased on `main` (in the prepared 0.3.0 / `[Unreleased]`): slim offline-first default install
(`chromadb`/`tokenizers` moved to the `[chromadb]` extra, measured
521 MB → 132 MB clean-venv), frozen core API with stability tiers and
core contracts, redacted query logging + optional OpenTelemetry
tracing seam (`[tracing]`), offers/benchmark-headline docs, the
paired support replay pilot (#83), and eval/paired-benchmark
hardening (zero-case datasets fail, typed `EvalFailure`, haystack
fingerprints). See CHANGELOG `[Unreleased]`; PyPI installs include
these only once a release containing them is published.

## ✅ Shipped

### Core
- Decision engine (REPLAY / RESTORE / VERIFY / NONE) with adversarial eval suite — 34/36 (94%); both misses fail safe to VERIFY
- `decision.explain()` — full per-component score breakdown
- Hybrid retrieval: BM25 FTS5 + coverage scaling + RRF fusion; latency is measured by the reproducible stress harness
- Optional vector search via sqlite-vec + fastembed ONNX (`[semantic]` extra)
- TTL, memory states (active / archived / expired), near-duplicate consolidation
- SQL-aggregate `stats()` / `cleanup()` — no Python-side row loading
- WAL mode + busy timeout for concurrent MCP / CLI / app access
- Full async API (`aremember`, `aresolve`, `alist`, `astats`, …)
- Streaming resolve with provisional candidates then a final decision
- Validity intervals, supersession with provenance, `as_of` point-in-time reads
- Temporal authority + preservation metric; provenance quarantine for external writes
- Multi-tenant mode and JWT/OIDC auth for the REST API

### Backends

| Backend | Extra | Retrieval |
|---------|-------|-----------|
| SQLite (default) | *(none)* | FTS5 BM25 + optional sqlite-vec KNN |
| SQLite sharding | *(none)* | Per-scope shard files, fan-out merge |
| ChromaDB | `[chromadb]` | Vector embeddings + Python BM25 |
| Redis | `[redis]` | Python BM25 (sorted-set index) |
| Redis VSS | `[redis-vss]` | RediSearch HNSW KNN + TAG prefilters |
| PostgreSQL/pgvector | `[postgres]` | tsvector FTS + pgvector HNSW KNN |
| Qdrant | `[qdrant]` | Native HNSW cosine + payload filters |
| Elasticsearch / OpenSearch | `[elasticsearch]` / `[opensearch]` | Native kNN + multi_match |

Scale backends are tested against fake/in-memory clients, not live
clusters yet — beta until live-cluster verification lands.

Dev infrastructure: `docker-compose.dev.yml` spins up Redis + Postgres with one command.

### Interfaces

| Interface | Entry point | Extra |
|-----------|------------|-------|
| CLI | `agent-memory` | *(none)* |
| MCP server | `agent-memory-mcp` / `uvx agent-memory-sdk` | *(bundled)* |
| FastAPI REST server | `agent-memory-api` | `[api]` |
| Streamlit dashboard | `agent-memory-dashboard` | `[dashboard]` |

### Framework adapters

| Adapter | Class | Extra |
|---------|-------|-------|
| LangChain | `AgentMemoryLangChain(BaseMemory)` | `[langchain]` |
| LlamaIndex | `AgentMemoryLlamaIndex(BaseMemory)` | `[llamaindex]` |

### Advanced features
- **Memory graph** — similarity + tag-overlap edges, BFS path-finding, connected-component clustering, PageRank importance scores
- **Confidence learning** — event-driven deltas + half-life temporal decay, batch updates
- **Multi-agent support** — SHARED / NAMESPACED / ISOLATED isolation, broadcast, transfer ownership
- **Benchmark harness** — Recall@k, MRR, content-recall, action-accuracy, P95 latency; LongMemEval + LoCoMo dataset format

### Quality
- Test suite across Python 3.10–3.13 (ruff · enforced mypy · pytest); decision-safety suite at 244 planned ops with negative controls
- CI matrix: core + semantic + Redis + API + Postgres + LangChain + feature jobs
- Release pipeline gates on full test matrix before PyPI publish
- Branch protection: all CI status checks required, 1 PR review, conversation resolution
- Auto-reviewer: `@theprodsde` requested on every PR via `.github/CODEOWNERS`

---

## 🔜 Up next

| Feature | Why |
|---------|-----|
| Validate claimed use cases in realistic scenarios (#78) | Proof the README claims hold, failures filed and fixed |
| Day-to-day usage guide (#79) | Use it perfectly: TTL, provenance, VERIFY/NONE handling |
| Measure time/token savings (#80) | Numbers before any savings claim |
| Live-cluster backend verification | Scale backends are fake-tested only today |
| Dashboard graph explorer tab | Graph visualisation inside the Streamlit dashboard |
| Memory compression | Auto-summarise old sessions to reduce store size |

---

## 💬 Have input on priorities?

Open a [Discussion](https://github.com/TheProdSDE/agent-memory-sdk/discussions) or add a comment on the relevant [GitHub Project card](https://github.com/users/theprodsde/projects/2).
