# Streaming resolve

`memory.stream_resolve(query)` yields progress events as a resolve moves
through its stages, ending with the same `MemoryDecision` that
`memory.resolve(query)` would have returned. It exists for LLM
applications that want to start preparing context (or show progress)
before the decision is final, without weakening the decision layer's
safety rules.

```python
for event in memory.stream_resolve("Which seat do I prefer?"):
    if event.kind == "candidates":
        # Provisional: scored candidates, NOT yet endorsed. Do not inject
        # these into a prompt; the final decision may still abstain.
        show_progress(len(event.candidates))
    elif event.kind == "decision":
        decision = event.decision  # identical to resolve()
```

Async equivalent (events are produced on a worker thread, so the event
loop is never blocked by retrieval):

```python
async for event in memory.astream_resolve("Which seat do I prefer?"):
    ...
```

Scoped views and multi-agent views expose the same pair
(`view.stream_resolve(...)`, `agent.stream_resolve(...)`) with their
isolation filter applied exactly as in `resolve()`.

## Design

### Why stage events, not per-candidate events

Issue #27 asked for `RetrievalResult` objects "as they are scored".
In this codebase retrieval is a single synchronous stage: the store
returns ranked hits, fusion and policy scoring run over the whole pool,
and only then is a ranked candidate list meaningful. There is no
incremental per-candidate scoring to tap without re-architecting the
retriever, and a candidate's rank/score is not stable until fusion
completes. So the stream emits **stage events**:

1. `candidates` — retrieval finished. `event.candidates` holds the
   scored, ranked candidates that survived every eligibility filter
   (validity interval, TTL, provenance quarantine, the caller's `where`
   filter) **and entity binding**. `event.provisional` is `True`.
2. `decision` — final. `event.decision` is the `MemoryDecision`,
   `event.provisional` is `False`, and `event.candidates` mirrors
   `decision.context`.

Exactly one `candidates` event then exactly one `decision` event are
yielded, in that order — including for an empty store (empty candidate
list, then a `NONE` decision). If retrieval itself fails, the
`DecisionError` that `resolve()` would raise propagates from the first
`next()` and no events are yielded.

### Decision safety contract

Streaming must not become a way around abstention:

- **The final decision is identical to `resolve()`** on the same input
  and store state — same action, confidence, response, context, and
  reasons. Both paths run the same retrieve → entity-binding → policy
  code; `decide()` is literally the non-streaming composition of the
  stages `decide_stream()` yields between. This is pinned by tests,
  including entity-mismatch abstention and provenance-quarantined
  memories.
- **Provisional candidates are not endorsed.** They have passed
  eligibility and entity binding, but the policy thresholds
  (replay/restore/verify/none) have not run yet: the final decision may
  still be `NONE`. Injecting provisional candidates into a prompt
  reintroduces exactly the stale/wrong-entity answers the decision
  layer exists to prevent. The `provisional` flag is on every event so
  this cannot happen by accident.
- **Entity-mismatched candidates never appear**, not even
  provisionally: entity binding runs before the `candidates` event.
  (The final `NONE` decision still carries the raw candidates in
  `decision.context` for diagnostics, exactly as `resolve()` does
  today — that is diagnostic data, not model-visible context.)
- **Early termination is side-effect free.** Breaking out of the loop
  after the `candidates` event never computes the decision, so no
  access is recorded and no `REPLAY` touch happens. In the async
  variant the producer thread finishes the in-flight resolve in the
  background (bounded to one resolve) and its events are discarded.

### Decisions flagged for review

These defaults were chosen in implementation and are open to change:

1. **Event wrapper type** (`ResolveStreamEvent` with `kind`,
   `candidates`, `decision`, `provisional`, `stage`) instead of yielding
   bare `RetrievalResult`s, because a bare candidate cannot carry the
   provisional/final distinction the safety contract needs.
2. **Two stages only.** Finer stages (keyword hits, then vector hits,
   then fusion) would require splitting the retriever and would expose
   pre-fusion rankings that are not comparable across channels.
3. **No REST/SSE or MCP streaming surface yet.** The SDK iterator is
   the primitive; an SSE endpoint can be layered on it later.
4. `astream_resolve` accepts `where=` for parity with `stream_resolve`,
   even though the older `aresolve` does not.

## API

```python
memory.stream_resolve(
    query,  # remaining args are keyword-only
    mode="auto",          # same modes as resolve()
    top_k=3,
    scope=None,           # scope tiers, as in resolve()
    enable_verify=True,
    where=None,           # visibility filter, applied before scoring
    as_of=None,           # point-in-time read, as in resolve()
)  # -> Iterator[ResolveStreamEvent]

memory.astream_resolve(query)  # -> AsyncIterator[ResolveStreamEvent]
```

`ResolveStreamEvent` fields:

| Field         | `candidates` event              | `decision` event                  |
|---------------|---------------------------------|-----------------------------------|
| `kind`        | `ResolveEventKind.CANDIDATES`   | `ResolveEventKind.DECISION`       |
| `stage`       | `"candidates"`                  | `"decision"`                      |
| `provisional` | `True`                          | `False`                           |
| `candidates`  | eligible, entity-bound results  | mirrors `decision.context`        |
| `decision`    | `None`                          | the final `MemoryDecision`        |
