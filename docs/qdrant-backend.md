# Qdrant backend (#18)

`QdrantMemoryStore` (`agent_memory/qdrant_store.py`) is a `MemoryStore`
implementation backed by [Qdrant](https://qdrant.tech) with native HNSW
vector search. It has full interface parity with the SQLite/Postgres/Redis
stores: CRUD, scope/type/archived filtering, expiry and supersession
(validity-interval) filtering, keyword search, stats and cleanup (the last
two via the `MemoryStore` defaults over `list_all`).

## Install and use

```bash
pip install agent-memory-sdk[qdrant,semantic]   # semantic = default embedder
```

```python
from agent_memory import Memory

memory = Memory(backend="qdrant", url="http://localhost:6333")
# Qdrant Cloud: Memory(backend="qdrant", url="https://…cloud.qdrant.io", api_key="…")
# Local mode:   Memory(backend="qdrant", location=":memory:")  # or a directory
# Custom embedder / pre-built client:
# Memory(backend="qdrant", embedder=my_embedder, collection_name="agent_memories")
```

## Design decisions

- **One collection, one unnamed cosine vector** per entry, embedded from
  `query + content` (same text the Postgres pgvector path embeds). HNSW
  `m` / `ef_construct` are constructor parameters applied at collection
  creation; `search_ef` maps to Qdrant's `hnsw_ef` search parameter.
- **The full `MemoryEntry` lives in the point payload** (same field set the
  Redis store serialises, including validity interval, supersede edge and
  provenance/authority fields). `scope`, `type` and `archived` get payload
  indexes and are filtered server-side.
- **Expiry/supersession are filtered in Python**, not in the payload
  filter: they depend on wall-clock time, so a stored flag would go stale.
  `search()` therefore over-fetches `top_k * 3` points before filtering
  (the same trade-off as Postgres keyword search); if more than two thirds
  of the nearest neighbours are expired/superseded, results can under-fill.
- **Point ids are UUIDv5 of the entry id.** Qdrant point ids must be
  unsigned ints or UUIDs, while entry ids are arbitrary strings; the
  original id round-trips through the payload.
- **`keyword_search` is Python-side BM25** over the filtered set, exactly
  like the Chroma/Redis stores — Qdrant has no BM25. It is the documented
  keyword path, never a fallback for a failed vector search.
- **`list_all` scrolls the filtered set and sorts by `updated_at` in
  Python** (Redis-store parity), because Qdrant scroll order is
  unspecified. Correct, but O(matching entries).

## Failure behaviour (no silent fallback)

Construction raises, rather than degrading, when:

- `qdrant-client` is not installed (`ImportError` with the install hint);
- no embedder is available — neither `embedder=` nor the `semantic`
  extra (`ImportError`). A vector store without vectors must not pretend
  to search;
- the collection already exists with a different vector dimension or a
  non-cosine distance (`ValueError`). The collection is never silently
  recreated, which would drop its data.

An embedder that changes output dimension after construction raises
`ValueError` on the next store/search. Cosine scores are clamped to
`[0, 1]` for the decision layer.

## Testing

`tests/test_qdrant_store.py` runs against qdrant-client's in-memory mode
with a deterministic fake embedder — no server needed; the module skips
when `qdrant-client` is absent. Server-mode behaviour (payload-index
performance, cloud auth) is not covered by CI and should be smoke-tested
against a real Qdrant before release.
