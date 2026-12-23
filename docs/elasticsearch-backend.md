# Elasticsearch / OpenSearch backend (#21)

`ElasticsearchMemoryStore` (`agent_memory/elasticsearch_store.py`, with
`OpenSearchMemoryStore` as the OpenSearch-flavoured alias) is one
`MemoryStore` implementation for both engines. It is the only backend
where **both** search paths are native: kNN vector search for `search()`
and `multi_match` full-text for `keyword_search()`.

## Install and use

```bash
pip install agent-memory-sdk[elasticsearch,semantic]   # or [opensearch,semantic]
```

```python
from agent_memory import Memory

memory = Memory(backend="elasticsearch", hosts="http://localhost:9200")
memory = Memory(backend="opensearch", hosts="https://localhost:9200",
                http_auth=("admin", "…"), use_ssl=True, verify_certs=False)
# Pre-built client (cloud ids, API keys, TLS): pass client=… and the
# flavor is auto-detected from the client type.
```

## Design decisions

- **One index, full entry in `_source`.** `query`/`content`/`response` are
  `text`; `scope`/`type`/`state`/`tags`/provenance fields are `keyword`;
  `archived` is `boolean`; dates are `date`. Caller `metadata` is
  `object, enabled: false` — stored and returned, never indexed, so
  arbitrary keys cannot cause mapping explosion.
- **Embedding field per flavor**: Elasticsearch `dense_vector`
  (`dims`, `index: true`, `similarity: cosine`); OpenSearch `knn_vector`
  (`dimension`, Lucene HNSW, `cosinesimil`, `index.knn: true` setting).
  The Lucene engine is chosen deliberately so both engines report cosine
  `_score` as `(1 + cos) / 2`; the store converts back with
  `similarity = clamp(2·score − 1, 0, 1)`. If you pre-create the index
  with a different OpenSearch engine (nmslib/faiss), scores will be
  mis-scaled — don't.
- **Filters**: scope/archived/type are term/terms filter clauses inside
  the kNN filter (ES) / knn query filter (OpenSearch) and the keyword
  bool query. Expiry/supersession are wall-clock dependent and filtered
  in Python after over-fetching `top_k * 3`, as in the other vector
  backends.
- **Keyword scores** are normalised like the Postgres tsvector path:
  relative rank × `(0.5 + 0.5 · query coverage)`, so a weak overlap cannot
  present as a perfect match to the decision layer.
- **`refresh="wait_for"` by default** on writes, for read-your-writes
  parity with the other stores. Pass `refresh=None` for bulk throughput
  (near-real-time visibility instead).
- **`list_all` pages with `search_after`** (`updated_at` desc, `id`
  tiebreaker) until the requested window is filled or the index is
  exhausted — no 10,000-hit truncation, so `stats()` and
  `cleanup_expired()` see every entry. The dimension guard also
  resolves aliases: `get_mapping` responses keyed by concrete index
  name are checked, not just the configured name.

## Failure behaviour (no silent fallback)

Construction raises when: no embedder is available (`ImportError`), the
client library for the chosen flavor is missing (`ImportError` with the
install hint), `ping()` fails or returns false
(`BackendConnectionError`), the flavor is invalid (`ValueError`), or an
existing index's embedding dimension disagrees with the embedder
(`ValueError` — the index is never deleted/recreated automatically).
`get()` returns `None` only on a genuine 404; other errors propagate.

## Caveats

- Elasticsearch 8 client only (`elasticsearch>=8,<9`); OpenSearch
  `opensearch-py>=2,<4`. ES 9 / serverless dialects are untested.
- Tests (`tests/test_elasticsearch_store.py`) use a fake client speaking
  both API styles with real cosine scoring; no live cluster. Smoke-test
  against a real cluster before release — especially kNN filter syntax on
  your exact engine version and `indices.exists` return handling.
