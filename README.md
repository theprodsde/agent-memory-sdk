# Agent Memory

[![CI](https://github.com/TheProdSDE/agent-memory-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/TheProdSDE/agent-memory-sdk/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI version](https://img.shields.io/pypi/v/agent-memory-sdk.svg)](https://pypi.org/project/agent-memory-sdk/)
[![MCP Registry](https://badge.mcpx.dev?type=server&name=io.github.theprodsde%2Fagent-memory)](https://registry.modelcontextprotocol.io/servers/io.github.theprodsde/agent-memory)

**Persistent semantic memory for AI agents with intelligent decision-making.**

## What this offers

One call before your LLM call — `memory.resolve(query)` — decides whether
a remembered answer may be reused, and explains why:

| You get | What it means |
|---|---|
| **REPLAY / RESTORE / VERIFY / NONE decision** | Replay a stored answer with no LLM call, restore it as context, verify a possibly-stale fact first, or inject nothing — never silent injection |
| **Explainable scores** | `decision.explain()` shows semantic, recency, confidence and usage components for every decision |
| **Stale-fact protection** | TTL, half-life decay, validity intervals, supersession and temporal authority — old values are refused or flagged, not served blindly |
| **Lightweight, offline-first install** | `pip install agent-memory-sdk` — SQLite/FTS5 default, no chromadb/tokenizers, no model download, no API keys (measured clean-venv: 132 MB / 32 packages, down from 521 MB / 96) |
| **Opt-in extras** | `[semantic]` local embeddings, `[chromadb]`, `[redis]`, `[postgres]`, `[dashboard]`, `[tracing]` — pay only for what you use |
| **Frozen core API** | 24 core exports under a stability/deprecation policy; experimental surfaces labelled as such — [docs/stability.md](docs/stability.md), contracts in [docs/core-contracts.md](docs/core-contracts.md) |
| **Interfaces** | Python API (sync + async), CLI, MCP server, REST API, Streamlit dashboard, LangChain/LlamaIndex adapters |
| **Tenancy & provenance** | Namespaces, tenant isolation, who wrote what and when; untrusted writes quarantined until promoted |

**Benchmark headline (honest):** on full LongMemEval_S (500, lexical,
answer-aware knowledge-update n=72) the decision layer served the correct
value **94.4%** vs naive top-5 RAG injection **95.8%**, with wrong/stale
value also in context **5.6% vs 91.7%** and **71% fewer context tokens**
(810 vs 2,817). Claim: near-naive correctness, far less contamination,
far fewer tokens — **not** correct more often than RAG. Weakness
published: negative-control NONE ~36%, decision p99 latency 195 ms vs
69 ms naive retrieval (throttled VM, n=10,024/arm). Reproduce in one
command: `python benchmarks/longmemeval/run_benchmark.py --with-perf`.
Full tables, plots and caveats: [docs/benchmarks.md](docs/benchmarks.md) ·
[benchmark report](benchmarks/longmemeval/REPORT.md).

![Agent Memory CLI demo: exact query REPLAYs, paraphrase RESTOREs as context, shared-word trap correctly returns NONE](docs/assets/demo.gif)

## See it decide

![Animated decision demo: REPLAY 0.90, RESTORE 0.81, VERIFY 0.90, NONE 0.00 from a real lexical-mode SQLite run](docs/assets/decision-demo.svg)

Real run (lexical mode, SQLite, 2026-12-27): exact repeat **REPLAY 0.90**
(no LLM call) · paraphrase **RESTORE 0.81** (inject as context) · flagged
rate-limit fact **VERIFY 0.90** (never silently serve a stale fact) ·
unrelated question **NONE 0.00** (inject nothing). Script, narration and
verified outputs: [docs/demo.md](docs/demo.md). Dashboard UI screenshots are
in the [Dashboard](#dashboard) section below.

> **🚀 Created by:** [TheProdSDE](https://github.com/TheProdSDE)

---

## The problem

Most AI memory systems retrieve and inject past context into every prompt.
This leads to wasted tokens, inconsistent responses, and agents that blindly
replay stale or wrong answers.

Agent Memory adds a **decision layer**:

```mermaid
flowchart TD
    A[User Query] --> B[Resolve Memory]
    B --> C[Decision Engine]
    C -->|High confidence match| D["Replay - return stored answer"]
    C -->|Moderate match| E["Restore - inject as context"]
    C -->|Needs validation| F["Verify - validate before reuse"]
    C -->|No match| G["None - answer from scratch"]

    style D fill:#0d47a1,color:#fff
    style E fill:#e65100,color:#fff
    style F fill:#1b5e20,color:#fff
    style G fill:#b71c1c,color:#fff
```

Every `resolve()` returns an **explicit action** with a scored, explainable rationale —
not just a retrieved chunk.
Adversarial eval: **34/36 (94%)** on trap queries — the 2 misses return VERIFY (cautious), never a wrong REPLAY — see [benchmarks](docs/benchmarks.md).

---

## Where this is used — and where it isn't

Agent Memory sits between your agent and its past: before every LLM call it
decides whether a remembered answer may be **replayed** as-is, **restored**
as context, must be **verified** first, or should be **ignored** (`NONE`) —
with scores you can inspect. It is for agents whose answers repeat, whose
facts go stale, or whose memory writes can't all be trusted.

**Fits well**

| Setting | What the decision layer buys you |
|---|---|
| Support / FAQ agents | Repeat questions replay without an LLM call; a policy change routes old answers to VERIFY instead of silently serving them |
| Coding agents | Project conventions restored fresh each session instead of re-derived; a convention from a different repo/owner doesn't leak in |
| On-call / incident agents | A remembered fix is reused only if it still matches; drifted environment → refused with reasons, not re-applied blindly |
| Multi-agent systems | Shared memory with namespaces, tenant isolation, and provenance: external/untrusted writes are quarantined until promoted |
| Regulated or audited workflows | Every reuse is traceable to a stored entry, its validity interval, who wrote it, and why it scored as it did |
| Cost-sensitive pipelines | REPLAY skips the model call entirely; NONE stops irrelevant memory inflating every prompt |

**Use something else when**

- You need document RAG over a corpus of files → a vector database; this
  stores query→answer *experiences*, not a document index.
- You need a temporal knowledge graph of entities and relationships →
  Graphiti/Zep model that natively; here validity intervals and supersede
  edges cover "which fact was true when", not graph traversal.
- You want the LLM to manage its own memory autonomously → Letta's model;
  here decisions are deterministic and scored, no LLM in the loop.
- Your agent never sees similar queries twice, or answers must always be
  freshly generated → memory adds latency and risk for no saving.
- You need it as your source-of-truth database → it is agent knowledge with
  TTL/decay/confidence, deliberately not a system of record.

**Honest limits today**

- Extraction is heuristic, not LLM-grade: `from_conversation()` will miss
  nuance a model-backed extractor (e.g. Mem0) catches.
- Actor identity is declared, not authenticated: temporal-authority rules
  check *who a write claims to be*; pair with your own auth (JWT/OIDC
  support is included for the REST API).
- Backend scale paths (pgvector, Qdrant, Redis VSS, Elasticsearch/OpenSearch,
  SQLite sharding) are tested against fakes/in-memory clients, not yet
  against live clusters — treat them as beta.
- Retrieval numbers published here are a LongMemEval retrieval proxy, not
  end-to-end answer accuracy; that stage is on the roadmap, not claimed.

---

## Context rot — what this solves (and what it can't)

**Context rot** is the measured degradation of LLM accuracy as the context window fills —
long before the token limit. Stale chunks, irrelevant retrievals, and unbounded conversation
history don't just waste tokens; they actively degrade answers ("lost in the middle",
instruction drift, distractor sensitivity).

Context rot has two causes. Agent Memory addresses the first; nothing outside the model
itself can address the second.

**1. What goes into the context — controllable, and this SDK's job:**

| Rot source | Mechanism in Agent Memory |
|-----------|---------------------------|
| Irrelevant memory injected into every prompt | Decision layer — **NONE** refuses to inject when nothing truly matches (34/36 on adversarial trap queries; the 2 misses fail safe to VERIFY) |
| Unbounded in-session history | **`PagedMemory`** — fixed in-context buffer; old turns page out to recall storage and return per-query (MemGPT-style tiers) |
| Instruction drift in long coding sessions | **RESTORE** re-injects the relevant convention fresh, near the end of context, exactly when a query needs it |
| Stale facts silently reused | **VERIFY** + custom verifier callbacks + TTL expiry + half-life temporal decay |
| Reminders that never adapt | `mark_correct()` / `mark_wrong()` — confidence learning promotes memories that keep helping, demotes corrected ones |
| Knowledge lost when the session ends | `from_conversation()` distills durable facts from conversation turns into the store |

**2. How the model attends over tokens already in its context — not controllable from outside.**
Attention degradation over long context is a property of the model. No memory layer changes
that. What Agent Memory does is keep the context small and relevant enough that the model
rarely enters the degraded regime in the first place.

**The honest claim:** Agent Memory prevents **context pollution** — the dominant
controllable cause of context rot in agentic systems. It doesn't change model attention
behavior, and it only helps if your agent routes context through `resolve()` /
`PagedMemory` instead of concatenating history by hand.

---

## How it compares

Today you need **three tools wired together** to get what `resolve()` does in one call:
a semantic cache (GPTCache) for replay, a memory layer (Mem0 / Zep) for context, and
custom staleness logic for verification. No existing tool decides — at read time —
*whether and how* a memory should be used.

Cells about other projects are capability checks against their own source or
docs (mem0 checked on 2026-09-27), not measured behaviour; `❔` means we have not
tested it rather than that it is absent. Corrections welcome — see
[docs/comparison.md](docs/comparison.md) for sourcing and the
[benchmark RFC](docs/competitive-benchmark-rfc.md) for the review process.

| Capability | Mem0 | Zep / Graphiti | Letta (MemGPT) | GPTCache | **Agent Memory** |
|---|---|---|---|---|---|
| Read-time decision (replay / inject / verify / skip) | ❌ always injects | ❌ always injects | ⚠️ LLM self-manages | ⚠️ replay only | ✅ REPLAY / RESTORE / VERIFY / NONE |
| Explainable per-decision scores | ❌ | ❌ | ❌ | ❌ | ✅ `decision.explain()` |
| Semantic answer cache (skip the LLM call) | ❌ | ❌ | ❌ | ✅ | ✅ |
| Staleness protection at read time | ⚠️ write-side updates + `expiration_date` | ✅ temporal graph | ❌ | ⚠️ eviction only | ✅ VERIFY + TTL + confidence decay |
| Adversarial trap-query eval published | ❔ none found | ❔ none found | ❔ none found | ❔ none found | ✅ 34/36 (94%) |
| LLM / API calls per memory op | 1+ | 1+ | 1+ | 0 | **0** |
| Local after model assets are installed/cached, zero API keys | ⚠️ self-hostable; needs an LLM for extraction | ⚠️ needs server + LLM | ⚠️ LLM per op | ✅ | ✅ SQLite + local ONNX |
| Paged context tiers (MemGPT-style) | ❌ | ❌ | ✅ | ❌ | ✅ `memory.paged()` |

If you only need retrieval, Mem0/Graphiti are more mature. The reason to
pick this is the read-time decision — replay/restore/verify/none — and a
benchmark suite that tries to break it (stale state, unauthorised writes,
injection replay, selective abstention), with negative results published.

Because hosted or model-backed configurations can add an LLM or embedding API
round-trip per memory operation, their latency includes provider, model, and
network costs. Exact latency depends on each project's configuration; this
repository does not publish a universal 100ms–2s floor. Agent Memory resolves
in-process in SQLite-only mode; measured latency depends on corpus shape and
cache state (see [performance](#performance) and [stress-testing details](docs/stress-testing.md)).

On *retrieval*, we publish a cleaned-release retrieval-proxy measurement below.
On *end-to-end accuracy* (LLM answering + judge, where Mem0 and Zep publish),
we don't quote numbers we haven't measured yet — that stage is
[next on the roadmap](benchmarks/longmemeval/REPORT.md#roadmap).
→ Full feature matrix and trade-offs (including where they're better): **[docs/comparison.md](docs/comparison.md)**

### Benchmarked on LongMemEval (ICLR 2025)

LongMemEval is a benchmark for conversational-history retrieval. These results
measure Agent Memory's RESTORE/retrieval tier, not REPLAY, VERIFY, TTL, or
end-to-end answer correctness. Each question runs against a separate SQLite
store containing that question's haystack; aggregate ingestion totals are not
the size of one queried store. All ingestion uses **zero LLM calls and $0 in API
charges**:

- **LongMemEval_S** (500 independent ~48-session haystacks; 124K turn-pair
  entries across all runs): **98.1% session Recall@5** with local ONNX
  embeddings, 96.0% lexical-only, 10.04ms lexical / 19.56ms semantic p50
  retrieval. The report includes p90/p95/p99 and run-resource measurements.

- **LongMemEval_M** (500 independent ~500-session haystacks; ~2,500 turn-pair
  entries per queried store): **87.0% session Recall@5** with lexical retrieval,
  12.05ms p50. This uses the official cleaned re-release and turn-pair indexing;
  it is not directly comparable with the paper's original-release session-index
  baselines.

![LongMemEval_S retrieval by question type](docs/assets/longmemeval_recall.png)

![LongMemEval_M result and published baseline context](docs/assets/longmemeval_vs_baselines.png)

Full methodology, per-type tables, scope notes (what this benchmark does and
doesn't test), and negative results are in the
**[benchmark report](benchmarks/longmemeval/REPORT.md)**. Reproduce the semantic
`_S` result with `uv run python benchmarks/longmemeval/run_retrieval.py --semantic`.

### Decision layer vs naive RAG injection (answer-aware)

Same store, same retrieval, same top-5 budget; naive injects all five,
the decision layer serves only what `resolve()` approves. Full 500
LongMemEval_S, lexical, dated ingestion, knowledge-update questions
(n=72), intent-aware scoring (current / previous / comparative):

| Metric | Decision layer | Naive top-5 injection |
|---|---:|---:|
| Correct value served | **94.4%** | 95.8% |
| Wrong (stale/other) value also in context | **5.6%** | 91.7% |
| Current / previous / comparative correct | 94.9% / 87.5% / 100% | — |
| Mean context tokens (answerable) | **810 (−71%)** | 2,817 |

Honest reading: near-naive correctness with far less stale-value
contamination and 71% fewer tokens — **not** "correct more often than
RAG". Cost: abstention on unrelated questions is weaker than the
pre-calibration build (negative-control NONE ~36%), and decision
latency tail is higher than plain retrieval (below). Served context
is measured, not generated answers; no LLM judge.

One command reproduces it (pinned MIT dataset, SHA-256 verified,
never vendored):

```bash
python benchmarks/longmemeval/run_benchmark.py              # lexical full 500
python benchmarks/longmemeval/run_benchmark.py --with-perf  # + tail latency
```

Methodology, plots, schema: [benchmarks/longmemeval/README-benchmark.md](benchmarks/longmemeval/README-benchmark.md).

### Real software, not a prototype

Every claim below is reproducible from this repo:

- **34/36 (94%)** on adversarial decision-quality eval, and the 2 misses fail safe (VERIFY, never wrong REPLAY) — `agent-memory eval` ([methodology](docs/benchmarks.md))
- **LongMemEval retrieval proxy: 98.1% Recall@5 (_S, semantic) · 87.0% (_M, lexical)** — 500 independent haystacks; not an end-to-end or paper-baseline head-to-head, [full report](benchmarks/longmemeval/REPORT.md)
- **Reproducible stress harness** for synthetically seeded workloads up to 1,000,000 entries; archive the JSON output before publishing a performance claim ([methodology](docs/stress-testing.md))
- **Stress-test benchmark charts:** latency percentiles, seed throughput, resource use, action mix, and cache/decision rates for lexical FTS5 runs at 10K, 100K, and 1M entries, with workload and archived result JSON documented in [stress-testing](docs/stress-testing.md)
- **53 test modules** — decision quality, concurrency, backends, MCP server, adapters, benchmark contracts — run in [CI](https://github.com/TheProdSDE/agent-memory-sdk/actions) on every push
- Published on [PyPI](https://pypi.org/project/agent-memory-sdk/) and the official [MCP Registry](https://registry.modelcontextprotocol.io/servers/io.github.theprodsde/agent-memory)
- Ships with a REST API, Streamlit dashboard, CLI, LangChain/LlamaIndex adapters, and async counterparts for memory read/write and decision operations

---

## Features at a glance

| Feature | What it does |
|---------|-------------|
| **Decision engine** | Every `resolve()` returns REPLAY / RESTORE / VERIFY / NONE — never silent injection |
| **Explainability** | `decision.explain()` shows per-component scores: semantic, recency, confidence, usage |
| **Hybrid retrieval** | BM25 FTS5 + optional vector KNN + RRF fusion — fast and accurate |
| **Backends** | SQLite (default, zero-setup) · SQLite sharding · ChromaDB · Redis · Redis VSS · PostgreSQL/pgvector · Qdrant · Elasticsearch · OpenSearch (scale paths beta, see limits above) |
| **Framework adapters** | Drop-in `BaseMemory` for LangChain and LlamaIndex |
| **MCP server** | Works with Cursor, Claude Code, VS Code via Model Context Protocol |
| **REST API** | FastAPI server with 9 endpoints + Swagger UI |
| **Dashboard** | Streamlit UI — stats, memory browser, live resolve sandbox |
| **Multi-agent** | SHARED / NAMESPACED / ISOLATED memory across multiple agents |
| **Confidence learning** | Event-driven confidence updates + half-life temporal decay |
| **Memory graph** | Relationship edges, path-finding, clusters, PageRank importance |
| **Paged context** | MemGPT-style tiers: in-context buffer → recall → archival; bounded working set per query |
| **Conversation distillation** | `from_conversation()` auto-extracts facts, preferences, and entities from turns |
| **Async API** | `aremember`, `aresolve`, `alist`, … — memory read/write and decision operations have async counterparts |
| **TTL & states** | Automatic expiry, archiving, near-duplicate consolidation |

→ Full feature reference: **[docs/features.md](docs/features.md)**

---

## Performance

Latency, CPU, and memory use depend on the corpus, query distribution, cache
state, embedding mode, machine, and operating system. The bundled harness uses
a repeatable synthetic workload; it does not establish a production SLA.

The current lexical FTS5 benchmark results and charts are archived with their source JSON
in [the stress-test methodology](docs/stress-testing.md). See that document for
commands, workload scope, and guidance on interpreting results.

Decision-layer tail latency (lexical, warm-uncached, n=10,024/arm,
throttled shared VM — rerun on target hardware before quoting):

| Arm | p50 | p99 | p99.9 | p99.99 |
|---|---:|---:|---:|---:|
| `resolve()` decision | 57.9 ms | 195.0 ms | 247.7 ms | 282.7 ms* |
| Naive retrieval only | 30.4 ms | 69.3 ms | 96.9 ms | 183.2 ms |

\* At n=10,024, p99.99 has ~1 exceedance — a near-max estimate, flagged
unreliable in the output; p99/p99.9 are meaningful. The decision layer
costs roughly +126 ms at p99 over plain retrieval on this VM; that is
the price of the contamination/token numbers above, stated plainly.

---

## Quick Start

```bash
pip install agent-memory-sdk
```

The default install is lightweight (no chromadb/tokenizers) and the
quickstart below runs fully offline: `enable_embeddings="auto"` never
downloads a model — it only uses one already in your local cache, and
otherwise stays lexical. Semantic search is opt-in:
`pip install "agent-memory-sdk[semantic]"` plus `enable_embeddings=True`
(which downloads the embedding model from HuggingFace on first use and
logs that it is doing so). The ChromaDB backend is likewise an extra:
`pip install "agent-memory-sdk[chromadb]"`.

```python
from agent_memory import Memory, MemoryAction

memory = Memory(persist_dir=".agent_memory")

# Store once after a good answer
memory.remember(
    "How do I reset my password?",
    "Go to Settings → Security → Reset Password.",
    type="conversation", tags=["auth"],
)

# Decide before every LLM call
query = "How do I reset my password?"
decision = memory.resolve(query)

if decision.action == MemoryAction.REPLAY:
    answer = decision.response          # exact match — no LLM call needed

elif decision.action == MemoryAction.RESTORE:
    context = memory.format_restore_context(decision)
    answer = call_llm(query, system_extra=context)  # your LLM call

# VERIFY or NONE — validate or answer fresh
```

→ Full integration pattern and API reference: **[docs/usage.md](docs/usage.md)**

---

## Local Setup

### Option 1 — SQLite (zero dependencies, recommended to start)

```bash
pip install agent-memory-sdk

# Store something
agent-memory remember "How do I reset my password?" \
  "Go to Settings → Security → Reset Password." \
  --type conversation --tags auth,faq

# Ask the exact question back → REPLAY (no LLM call needed)
agent-memory resolve "How do I reset my password?"
# ✅ REPLAY   confidence: 0.88
# response: Go to Settings → Security → Reset Password.

# Ask a paraphrase → RESTORE (inject as context, don't answer verbatim)
agent-memory resolve "I forgot my password"
# 📋 RESTORE  confidence: 0.77
# [1] score=0.77  How do I reset my password? → Go to Settings → …

# See what's stored
agent-memory stats
```

### Option 2 — Redis or Postgres backend

```bash
# Spin up the services
docker compose -f docker-compose.dev.yml up -d

# Install the backend extra
pip install "agent-memory-sdk[redis]"      # or [postgres]

# Use it
agent-memory --backend redis remember "API limit" "1000 req/min" --type fact
agent-memory --backend redis resolve "What is the rate limit?"
```

### Option 3 — Streamlit dashboard (visual exploration)

```bash
pip install "agent-memory-sdk[dashboard]"

# Seed demo data (optional)
python scripts/seed_demo.py --data-dir .agent_memory

# Open the dashboard
AGENT_MEMORY_DIR=.agent_memory agent-memory-dashboard
# → http://localhost:8501
```

### Option 4 — Development / from source

```bash
git clone https://github.com/TheProdSDE/agent-memory-sdk.git
cd agent-memory-sdk
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test          # run all tests
make check         # lint + type check
```

---

## Dashboard

An interactive Streamlit dashboard for exploring memories, testing the resolve sandbox, and monitoring stats.

![Agent Memory dashboard slideshow: stats, memory table, replay/verify/none resolve results](docs/assets/dashboard_demo.gif)

| Stats — KPIs + charts | Memories — searchable table |
|---|---|
| ![Stats tab: 31 total, donut chart by state, bar chart by type](docs/assets/01_stats.png) | ![Memories tab: 29 rows with type, scope, confidence, access count](docs/assets/02_memories.png) |

| Resolve → REPLAY | Resolve → VERIFY |
|---|---|
| ![REPLAY badge, confidence 0.88, full response shown](docs/assets/03_resolve_replay.png) | ![VERIFY badge, context entry with fact response](docs/assets/04_resolve_verify.png) |

```bash
pip install "agent-memory-sdk[dashboard]"
AGENT_MEMORY_DIR=.agent_memory agent-memory-dashboard   # → http://localhost:8501

# Seed demo data (optional — run only when you want it)
python scripts/seed_demo.py --data-dir .agent_memory
```

---

## MCP Server

Agent Memory is published on the [MCP Registry](https://registry.modelcontextprotocol.io/servers/io.github.theprodsde/agent-memory) — install it in any MCP-compatible client with zero manual setup.

### Add to your MCP client

**Cursor** — add to `.cursor/mcp.json` in your project, or `~/.cursor/mcp.json` globally:

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "uvx",
      "args": ["agent-memory-sdk"]
    }
  }
}
```

**Claude Desktop** — add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "uvx",
      "args": ["agent-memory-sdk"]
    }
  }
}
```

**Claude Code** — add to `.claude/settings.json` in your project:

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "uvx",
      "args": ["agent-memory-sdk"]
    }
  }
}
```

`uvx` installs the package on first run — no `pip install` needed.

### Custom storage location

```json
{
  "mcpServers": {
    "agent-memory": {
      "command": "uvx",
      "args": ["agent-memory-sdk"],
      "env": {
        "AGENT_MEMORY_DIR": "/path/to/your/memory",
        "AGENT_MEMORY_COLLECTION": "my_project"
      }
    }
  }
}
```

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_MEMORY_DIR` | `~/.agent_memory` | Directory for the persistent SQLite store |
| `AGENT_MEMORY_COLLECTION` | `agent_memories` | Collection name (one DB per collection) |

### Tools exposed

| Tool | What it does |
|------|-------------|
| `resolve_memory` | Retrieve memory and get an explicit decision: **replay** / **restore** / **verify** / **none** — with confidence score and reasoning |
| `remember_memory` | Store a query/response pair with optional tags, type, scope, confidence, TTL |
| `list_memories` | Paginated list of stored memories with scope and archive filters |
| `get_memory_by_id` | Fetch a single memory entry by ID |
| `forget_memory` | Permanently delete a memory |
| `archive_memory` | Archive a memory (excluded from retrieval, not deleted) |
| `consolidate_memories` | Merge near-duplicate memories into summary entries |

→ Full MCP setup guide and Docker config: **[docs/mcp.md](docs/mcp.md)**

---

## Integrations

`agent-memory-sdk` is the core — every integration delegates to `Memory`.

| Integration | Install extra | Example |
|-------------|--------------|---------|
| **Core SDK** (SQLite) | *(none)* | [basic_usage.py](examples/basic_usage.py) |
| **LangChain** `BaseMemory` | `[langchain]` | [langchain_integration.py](examples/langchain_integration.py) |
| **LlamaIndex** `BaseMemory` | `[llamaindex]` | [llamaindex_integration.py](examples/llamaindex_integration.py) |
| **Redis** backend | `[redis]` | [redis_backend.py](examples/redis_backend.py) |
| **PostgreSQL** backend | `[postgres]` | [postgres_backend.py](examples/postgres_backend.py) |
| **Multi-agent** isolation | *(none)* | [multi_agent.py](examples/multi_agent.py) |
| **FastAPI** REST server | `[api]` | [rest_api.py](examples/rest_api.py) |
| **Confidence + Graph** | *(none)* | [confidence_and_graph.py](examples/confidence_and_graph.py) |
| **Benchmark harness** | *(none)* | [benchmark_harness.py](examples/benchmark_harness.py) |

→ Setup instructions and code snippets for each: **[examples/README.md](examples/README.md)**

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.10+ |
| **Storage** | SQLite · ChromaDB · Redis · PostgreSQL |
| **Retrieval** | BM25 FTS5 + Vector KNN + RRF fusion |
| **Interfaces** | MCP · FastAPI · Streamlit · CLI |
| **Adapters** | LangChain `BaseMemory` · LlamaIndex `BaseMemory` |
| **Search DSA** | Bloom filter (NONE fast-path) · Dynamic IDF stop words · RRF fusion |
| **Testing** | pytest (53 test modules) · ruff · mypy |
| **CI/CD** | GitHub Actions — test matrix 3.10–3.13 → release gate → PyPI |

No API keys required — everything runs locally.

---

## Documentation

| Doc | Contents |
|-----|----------|
| [docs/where-to-use.md](docs/where-to-use.md) | Where to use it, where not to, honest limits |
| [docs/usage.md](docs/usage.md) | Integration pattern, API reference, MemoryEntry / MemoryDecision fields |
| [docs/core-contracts.md](docs/core-contracts.md) | Frozen core contracts: correct use of Memory, decisions, scoped views, custom stores |
| [docs/stability.md](docs/stability.md) | API stability tiers (frozen core / supported / experimental) and deprecation policy |
| [docs/features.md](docs/features.md) | Decision actions, hybrid retrieval, types, scopes, TTL, graph, multi-agent |
| [docs/mcp.md](docs/mcp.md) | MCP server setup for Cursor, Claude Code, VS Code; Docker config |
| [docs/cli.md](docs/cli.md) | CLI commands, REST API server, dashboard launch, eval dataset format |
| [docs/roadmap.md](docs/roadmap.md) | All shipped features, what's next, GitHub Project board |
| [docs/release.md](docs/release.md) | CI-automated release process, versioning, rollback |
| [docs/architecture.md](docs/architecture.md) | Retrieval pipeline, scoring policy, system design |
| [docs/comparison.md](docs/comparison.md) | Feature matrix vs Redis, mem0, Zep, LangMem, LlamaIndex, MemGPT |
| [docs/stress-testing.md](docs/stress-testing.md) | 10K / 100K / 1M latency benchmarks with methodology |
| [docs/benchmarks.md](docs/benchmarks.md) | Eval results and reproduce commands |
| [docs/observability.md](docs/observability.md) | Redacted logging, optional OpenTelemetry tracing, metrics guidance |
| [docs/why-decision-layer.md](docs/why-decision-layer.md) | The failure mode this project exists to fix |
| [examples/README.md](examples/README.md) | Index of all runnable examples |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup, test commands, PR checklist |

---

## Status & Roadmap

Latest published release: **0.2.0** on PyPI. **0.3.0 is prepared in
CHANGELOG but not yet tagged or published** — decision calibration +
past-intent serving, the answer-aware LongMemEval benchmark package
(94.4% correct / 5.6% wrong / −71% tokens vs naive injection, above),
tail-latency percentiles, and PR format enforcement. Also unreleased on
`main`: slim offline-first install, frozen core API + contracts,
redacted logging / optional tracing, the support replay pilot, and
eval/paired-benchmark hardening (see CHANGELOG `[Unreleased]`).
Installing from PyPI today does not include that unreleased work.
Next up is proof, not features: validating the claimed
use cases (#78), a day-to-day usage guide (#79), and measured time/token
savings on real workloads (#80).
Track what's next on the **[GitHub Project →](https://github.com/users/theprodsde/projects/2)**

→ **[docs/roadmap.md](docs/roadmap.md)**

## Release

Tag-triggered, fully CI-gated: `git tag v0.x.y && git push origin v0.x.y`

→ **[docs/release.md](docs/release.md)**

---

## Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for dev setup, test commands, and the PR checklist.

---

## Citation

If you use Agent Memory SDK or its benchmark suite
in your research, articles, or projects, please
cite this repository using GitHub's
**Cite this repository** button.

For reproducible benchmark comparisons, reference
the exact SDK version, benchmark dataset version,
configuration, and Git commit.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).

---

## Support

- **Issues:** [GitHub Issues](https://github.com/TheProdSDE/agent-memory-sdk/issues)
- **Discussions:** [GitHub Discussions](https://github.com/TheProdSDE/agent-memory-sdk/discussions)
- **Email:** theprodsde@gmail.com

---

> **Agent Memory helps agents decide: Replay → Restore → Verify → Ignore**
>
> Built with ❤️ by [TheProdSDE](https://github.com/TheProdSDE)

mcp-name: io.github.theprodsde/agent-memory
