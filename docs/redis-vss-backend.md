# Redis VSS backend (#20)

`RedisVSSMemoryStore` (`agent_memory/redis_vss_store.py`) adds native
RediSearch vector search (VSS) on top of the existing Redis store. The
plain `redis` backend's `search()` is Python BM25 over every entry — fine
for small corpora, O(n) per query. This backend makes `search()` a native
HNSW KNN query while keeping every other behaviour identical.

## Install and use

```bash
pip install agent-memory-sdk[redis-vss,semantic]   # semantic = default embedder
```

The **server** must provide the RediSearch module: Redis Stack, Redis
Cloud with Search, or Redis 8+ (which bundles it). Plain Redis will fail
loudly at construction (see below) — use `backend="redis"` there.

```python
from agent_memory import Memory

memory = Memory(backend="redis-vss", host="localhost", port=6379)
# or url="redis://…", key_prefix="agent_memory", embedder=my_embedder
```

## Design decisions

- **Subclass, not fork.** `RedisVSSMemoryStore(RedisMemoryStore)` reuses
  the JSON entry keys, id sorted-set and scope sets unchanged, so
  `list_all`/`count`/`stats`/`keyword_search` (BM25) behave exactly as in
  the plain Redis backend, and an existing Redis dataset can be adopted
  by re-`store()`-ing entries to populate vectors.
- **One hash per entry** at `{prefix}:vss:{id}`: `embedding` (float32
  little-endian bytes), `scope` and `archived` TAG fields, `entry_id`.
  The index (`{prefix}_idx`) is `FT.CREATE … ON HASH PREFIX 1
  {prefix}:vss: SCHEMA embedding VECTOR HNSW … TYPE FLOAT32 DIM n
  DISTANCE_METRIC COSINE M … EF_CONSTRUCTION … EF_RUNTIME …, scope TAG,
  archived TAG`.
- **Prefilter in the query, post-filter in Python.** Scope/archived are
  TAG prefilters inside the KNN query (`(@scope:{user|global}
  -@archived:{1})=>[KNN k @embedding $vec AS score]`, DIALECT 2).
  Expiry/supersession depend on wall-clock time, so they are filtered in
  Python after fetching `top_k * 3` candidates (same over-fetch trade-off
  as the other vector backends).
- **Scores**: Redis returns cosine *distance*; similarity is
  `clamp(1 - distance, 0, 1)` for the decision layer.
- **Write order**: embed (and dimension-check) first, then the parent
  JSON write, then the vector hash — a bad embedder cannot leave a
  half-written entry. If the hash write itself fails, the JSON entry
  exists without a vector: keyword search still finds it, vector search
  does not, and re-`store()`-ing repairs it. The failure propagates; it
  is never swallowed.

## Failure behaviour (no silent fallback)

- Missing embedder → `ImportError` at construction.
- `FT.CREATE` failure (e.g. no RediSearch module) →
  `BackendConnectionError` naming the requirement and the plain-`redis`
  alternative. There is deliberately **no** fallback to BM25 in
  `search()` — that silent degradation is what this backend replaces.
- Existing index with a different vector dimension → `ValueError`
  (verified via `FT.INFO`); the index is never dropped automatically.
- `FT.SEARCH` failure → `RetrievalError`.

## Caveats

- `touch()` uses the default get+update path, which re-embeds. Acceptable
  at current scale; a hash-field-only update is a possible optimisation.
- Entries written by the plain `redis` backend have no vector hash and
  are invisible to VSS `search()` until re-stored (keyword search still
  sees them).
- Tests (`tests/test_redis_vss_store.py`) use a fake client implementing
  FT.CREATE/FT.INFO/FT.SEARCH with real cosine scoring — no live Redis.
  Smoke-test against Redis Stack before release; in particular confirm
  the FT.SEARCH reply shape with `decode_responses=True` on your
  redis-py version.
