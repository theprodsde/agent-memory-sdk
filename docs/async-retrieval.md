# Async concurrent BM25 + vector retrieval (#23)

## Problem

Hybrid retrieval runs the keyword (BM25/FTS5) channel and the vector
channel sequentially, and `Memory.aresolve()` merely offloads that whole
sequential pipeline to a thread with `asyncio.to_thread`. Latency is
`keyword + vector`, and the event loop gains nothing from the two channels
being independent queries against independent indexes.

## Design

`MemoryRetriever.aretrieve()` runs both channels **concurrently** and
feeds the same fusion/policy pipeline as `retrieve()`:

- The retrieval pipeline (cache check, eligibility, filter escalation,
  fusion, policy scoring, diversification) exists **once**, as a generator
  (`_retrieve_steps`) that yields a fetch limit and receives
  `(vector_hits, keyword_hits)` back. `retrieve()` drives it with
  sequential store calls; `aretrieve()` drives it with
  `asyncio.gather(asyncio.to_thread(keyword_search), asyncio.to_thread(search))`.
  Sync and async results therefore cannot drift — including the
  filter-escalation second fetch, which is also concurrent.
- When the store has no semantic search, `search() == keyword_search()`,
  so only one channel runs (no duplicate work), exactly as sync.
- `DecisionEngine.adecide()` and `Memory.aresolve()` use `aretrieve()`;
  the decision stage itself is CPU-light and runs inline.
  `MemoryRetriever.aretrieve_best()` mirrors `retrieve_best()`.
- The result cache is shared between sync and async callers and is now
  lock-guarded, since concurrent `aretrieve()` calls (and mixed
  sync/async use) can race the underlying `OrderedDict`.

## Failure semantics (quarantine, not collapse)

- If one channel fails and the other succeeds, the failed channel is
  quarantined: a warning is logged and the surviving channel's hits stand
  in for both — the same degraded shape as a store without embeddings,
  where both lists are the keyword list. Scoring semantics stay intact.
- If both channels fail (or the single channel, without embeddings), the
  call raises `RetrievalError`, as before. The sync path applies the same
  rule, so sync/async behaviour matches under failure too.
- Cancellation: cancelling `aretrieve()` stops waiting, but the worker
  threads running store queries cannot be killed and run to completion in
  the background. Their results are discarded; no cache entry is written
  by a cancelled call.

## Caveats

- Concurrency is thread-based because store backends are synchronous
  (SQLite/Chroma). This overlaps I/O and index work; it does not make a
  single channel faster. Stores must be thread-safe for concurrent
  read queries — `SqliteMemoryStore` uses per-thread connections and
  ChromaDB is documented thread-safe for queries. A custom store that is
  not thread-safe should not be used with `aretrieve()` while semantic
  search is enabled.
- Both channels read at slightly different instants; a write landing
  between them can appear in one list and not the other. Fusion already
  tolerates asymmetric lists (that is its purpose), and the sync path had
  the same property with a wider window.
