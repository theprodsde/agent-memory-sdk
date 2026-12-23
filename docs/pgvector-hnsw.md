# pgvector HNSW index (#19)

The Postgres backend already had optional pgvector KNN search; this change
replaces its IVFFlat index with HNSW, makes the index parameters tunable,
and removes three silent-failure modes around it.

## Why HNSW over IVFFlat here

- IVFFlat needs training data: an index built on an empty/small table (the
  normal case at SDK startup) has poor recall until rebuilt, and `lists`
  must grow with the corpus. HNSW builds incrementally with good recall
  from the first rows — the right default for a memory store that starts
  empty and grows one entry at a time.
- HNSW query latency/recall is tunable per query (`hnsw.ef_search`)
  without rebuilding; IVFFlat's `probes` equivalent is coarser.
- Cost: HNSW builds slower and uses more memory. `vector_index="ivfflat"`
  (with `ivfflat_lists`) remains available for very large corpora where
  that trade-off wins.

## Configuration

```python
PostgresMemoryStore(
    dsn=..., embedder=..., enable_embeddings=True,
    vector_index="hnsw",        # default; or "ivfflat"
    hnsw_m=16,                  # graph degree, pgvector range 2-100
    hnsw_ef_construction=64,    # build-time candidate list, 4-1000
    hnsw_ef_search=40,          # query-time candidate list, 1-1000
    ivfflat_lists=10,           # only for vector_index="ivfflat"
)
```

Out-of-range values raise `ValueError` at construction, before any
database work. `hnsw_ef_search` is applied per vector query via
`set_config('hnsw.ef_search', …, is_local=true)` — the parameterisable
form of `SET LOCAL` — so it scopes to the query's transaction and never
leaks into pooled sessions.

## Migration behaviour

- An existing index under the managed name (`idx_<table>_embedding`) with
  the other access method is dropped and rebuilt as the configured type,
  with a warning log naming the old definition. On a large table this
  rebuild takes time and holds a lock; plan the first startup after
  upgrading accordingly (or pre-build the HNSW index concurrently under
  the same name — a matching definition is kept untouched).
- An existing `embedding` column whose dimension disagrees with the
  embedder raises `ValueError`. Previously `ADD COLUMN IF NOT EXISTS`
  kept the wrong-dimension column and every vector insert failed later,
  far from the cause. The column is never altered automatically: that
  would drop existing vectors.
- `enable_embeddings="auto"` (the default) still degrades to keyword-only
  when pgvector or an embedder is missing — that is its documented
  contract — but now logs a warning with the install hint instead of
  degrading silently. `enable_embeddings=True` raises, as before;
  `semantic_search_enabled` reports the resolved state either way.
- Bug fix: `search()` now passes `include_superseded` through its keyword
  fallback (it was dropped, so superseded entries could surface or vanish
  depending on whether vectors were enabled).
- `Memory(backend="postgres", embedder=…, enable_embeddings=…)` now
  forwards those knobs to the store; they were silently ignored before.

## Not in scope / caveats

- Rows written while embeddings were disabled keep `embedding = NULL` and
  are invisible to vector search (they still match keyword search). No
  automatic backfill: re-`store()` entries to embed them. A backfill
  helper is a reasonable follow-up issue.
- Changing `hnsw_m`/`hnsw_ef_construction` after the index exists does not
  rebuild it (matching access method = kept). Drop the index manually to
  apply new build parameters.
- Tests (`tests/test_pgvector_hnsw.py`) run against a fake connection and
  assert the emitted SQL; they do not prove live-server behaviour. The
  live suite (`tests/test_postgres_store.py`) should be run against a
  pgvector-enabled Postgres before release.
