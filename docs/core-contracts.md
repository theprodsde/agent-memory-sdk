# Core contracts: using the components correctly

The frozen core (see [stability.md](stability.md) for what is frozen and
what is experimental) is small on purpose: one entry point, three models,
four enums, one default store, and an exception family. This page is the
contract for each piece — what you may rely on, and the usage mistakes the
API is shaped to prevent. Examples use the default SQLite backend; nothing
here needs an API key or a network call.

## The two-call pattern

Nothing is saved automatically. Resolve **before** the model call, remember
**after** a good answer:

```python
from agent_memory import Memory, MemoryAction

memory = Memory(persist_dir=".agent_memory")  # backend="sqlite" by default

decision = memory.resolve(user_query)
if decision.action == MemoryAction.REPLAY:
    answer = decision.response                 # no model call
elif decision.action == MemoryAction.RESTORE:
    answer = call_llm(user_query, context=memory.format_restore_context(decision))
elif decision.action == MemoryAction.VERIFY:
    answer = revalidate_or_regenerate(decision)  # check before reusing
else:  # MemoryAction.NONE
    answer = call_llm(user_query)

memory.remember(user_query, answer)
```

`MemoryManager` is the same class under its longer name; use whichever
reads better, do not subclass one expecting the other to differ.

## Constructing `Memory`

```python
Memory(
    persist_dir=".agent_memory",   # where the default SQLite store lives
    collection_name="agent_memories",
    backend="sqlite",              # the frozen default; others are experimental
    policy=None,                   # DecisionPolicy; default DefaultPolicy()
    replay_threshold=..., restore_threshold=..., verify_threshold=...,
    decision_config=None,          # DecisionConfig tuning
    ingestion_config=None,         # IngestionConfig tuning
    auto_supersede=False,          # opt-in ingestion-time supersession
    store=None,                    # a pre-built MemoryStore (see below)
    embedder=None, enable_embeddings="auto",
    graph_weight=0.0,              # experimental graph scoring; 0 = off
    clock=None,                    # injectable time source (tests/replays)
)
```

Contract points:

- An unknown `backend` raises `ConfigurationError` immediately; it never
  silently falls back to SQLite. A known backend whose extra is not
  installed (e.g. `backend="chromadb"` without
  `agent-memory-sdk[chromadb]`) also raises `ConfigurationError` naming
  the exact install command.
- Offline contract: `enable_embeddings="auto"` (the default) never
  downloads a model and never needs the network on first run; it uses an
  embedding model only if one is already cached locally, otherwise the
  store is lexical-only. `enable_embeddings=False` forces lexical.
  `enable_embeddings=True` is the explicit opt-in that may download the
  model from HuggingFace (logged clearly), and a download failure raises
  `ConfigurationError` naming the offline opt-out.
- Threshold and config *defaults* are tuning and may change in a minor
  release with changelogged benchmark evidence (see stability.md). If your
  product depends on exact cut-offs, pass them explicitly.
- Pass `store=` to use your own backend, or `backend=` for a built-in one —
  not both; an explicit `store` wins and `backend` is then ignored, which
  is a confusing way to configure a deployment.
- Backend-specific kwargs (`Memory(backend="redis", ...)`) belong to the
  experimental backend tier. The default SQLite path takes no extra kwargs.
- Create one `Memory` per process per store. Separate processes may share
  the same `persist_dir` (that is how the CLI and MCP server see the same
  memories), but a single instance is not promised thread-safe: give each
  thread its own instance, or use the `a*` async variants from one event
  loop.

## Writing: `remember()`

```python
entry = memory.remember(
    query, response,               # both required strings
    type="conversation",           # MemoryType or its string value
    scope="user",                  # MemoryScope or its string value
    content=None,                  # defaults to response
    tags=None, metadata=None,      # list[str] / dict, stored as given
    confidence=1.0,                # 0.0–1.0, validated
    requires_verification=False,
    ttl=None,                      # e.g. "1h"; expiry is judged on read/cleanup
    valid_from=None,               # back-date validity (imports, replay)
    supersedes=None,               # id or ids this value replaces
    source=None, supersede_reason=None,
    actor=None, resource=None,     # temporal-authority fields (supported tier)
)
```

- Returns the stored `MemoryEntry`, including its generated `id`. Keep the
  id if you will later `get`, `archive`, `forget`, or supersede it.
- `type`/`scope` accept the enum or its exact string value; anything else
  raises `ValueError`. `confidence` outside `[0.0, 1.0]` fails validation.
  A refused write stores nothing — writes do not half-apply.
- `supersedes=` is how a fact changes: the named entries' validity
  intervals close at the new entry's `valid_from` and the chain stays
  readable via `history(id)` and `resolve(..., as_of=...)`. Naming an
  unknown id, or one owned by a different tenant identity, raises
  `ValueError` before anything is stored. `memory.supersede(id, q, r)` is
  the same call with the id first. Prefer this over `forget()` + re-remember
  when the old value was once true: history is evidence, deletion is not.
- `source=` records provenance. Non-authoritative sources are quarantined
  by construction (`requires_verification` is forced on) and may not
  supersede declared state; they become current state only through an
  explicit promotion step. Do not mark third-party text as first-party to
  skip quarantine — that is the failure this design exists to prevent.
- `metadata` is yours, with two reservations: scoped views stamp tenant
  identity keys into it (below), and the SDK records authority/quarantine
  markers there. Do not write those keys yourself.

## Deciding: `resolve()`

```python
decision = memory.resolve(
    query,
    mode="auto",          # "auto" | "replay" | "restore" | "verify"
    top_k=3,
    scope=None,           # list of MemoryScope/str tiers to consider
    enable_verify=True,
    where=None,           # predicate: which entries may be considered at all
    as_of=None,           # answer from state valid at that moment
)
```

`resolve()` returns a `MemoryDecision` for every query, including an empty
store (`NONE`, with the reason distinguishing "nothing stored yet" from
"stored, but nothing matched"). Branch on `decision.action` first, then
read the fields that action guarantees:

| Action | Meaning | Fields to use |
|---|---|---|
| `REPLAY` | A prior answer may be reused verbatim | `decision.response`, `decision.memory` |
| `RESTORE` | Relevant memory exists; answer with it as context | `decision.context`, `format_restore_context(decision)` |
| `VERIFY` | A candidate exists but must be revalidated before reuse | `decision.memory`, `format_verify_context(decision)` |
| `NONE` | No memory should influence this answer | none — answer fresh |

- `decision.context` is **model-visible only**: candidates selected for
  injection. `decision.diagnostic_context` holds near misses, pruned
  stale values, and abstention evidence for debugging — never inject it
  into a prompt, or abstentions and superseded values leak back in.
- `decision.response` and `decision.memory` may be `None` (always on
  `NONE`); check the action instead of dereferencing blindly.
- `decision.confidence` is a 0.0–1.0 decision score, not a probability and
  not comparable across SDK versions. `decision.reasons` / `reason` /
  `scores` and `decision.explain()` are diagnostics for humans and logs;
  do not parse them as API.
- `scope` filters by tier (`session`/`user`/`project`/…), **not** by
  tenant. In a multi-user store, tier filtering alone leaks across users:
  use `memory.scoped(user_id=...)` views (below) or pass a `where`
  predicate that enforces the caller's identity. The predicate runs before
  scoring, so excluded entries cannot influence the decision at all.
- `as_of=` reads the past epoch: superseded values answer for their own
  validity interval and later updates do not leak backwards. Expired and
  archived entries still do not serve.

The `a*` variants (`aresolve`, `aremember`, …) mirror the sync methods'
arguments and results; pick one style per call site rather than mixing.

## Reading and maintaining

- `get(id)` → `MemoryEntry | None` (`None` for an unknown id, not an
  exception). `list(limit=100, offset=0, scope=..., type=...)` excludes
  archived and superseded entries unless you pass `include_archived=True` /
  `include_superseded=True`.
- `forget(id)` → `bool` (`False` if there was nothing to delete).
  `forget_where(...)` bulk-deletes entries matching **all** given criteria
  and returns the count; it refuses an unfiltered wipe unless you pass
  `all=True` explicitly.
- `archive(id)` → the archived entry or `None`; archived entries stop
  serving but remain listed on request. `cleanup(delete=False)` marks
  expired entries expired (or deletes them with `delete=True`) and returns
  `{"expired": n, "deleted": m}`.
- `stats()` returns aggregate counts including `total`, `by_state`,
  `by_type`, and `total_access_count`. Treat additional keys as
  backend-specific detail, not contract.
- `history(id)` returns the full supersede chain containing `id`, oldest
  first, and `[]` for an unknown id. A chain with a deleted neighbour ends
  at the break instead of raising.

## Scoped views: `MemoryView`

```python
alice = memory.scoped(user_id="alice")
alice.remember("Which seat?", "Window")
decision = alice.resolve("seat preference?")   # sees alice + shared only
memory.scoped(shared=True).remember("Refund window?", "30 days")
```

- A view stamps tenant identity on writes and filters reads during
  retrieval; writes through one user's view are not visible to another's.
- `scoped()` requires `user_id=`, `shared=True`, or
  `include_unscoped=True`; a bare `scoped()` raises `ValueError` rather
  than guessing. `session_id=` requires a `user_id=`.
- Entries written without a view are unscoped: invisible to user views
  unless the view opts in with `include_unscoped=True`. Decide this
  deliberately during migration — silently including unscoped rows in a
  tenant view is a cross-tenant leak.

## Models

`MemoryEntry` is the stored record: `id`, `query`, `response`, `content`,
`type`, `scope`, `metadata`, `tags`, `confidence`, `created_at`,
`updated_at`, `access_count`, `last_accessed_at`, `archived`,
`requires_verification`, `expires_at`, `state`, and the validity/provenance
fields `valid_from`, `valid_until`, `supersedes`, `superseded_by`,
`source`, `supersede_reason`, `actor`, `resource`. Datetimes are
timezone-aware UTC (naive values are read as UTC). An inverted validity
interval (`valid_until` before `valid_from`) is rejected at construction.
`state` is derived from archived/expiry/supersession — set it through
`archive()` / `cleanup()` / `supersede()`, not by editing the field.

`RetrievalResult` wraps a candidate: `entry`, `semantic_score`,
`keyword_score`, `final_score`, `rank`. Scores are ranking signals inside
one decision, not calibrated probabilities; do not threshold on them
directly — that is the decision layer's job.

## Custom stores: `MemoryStore`

```python
from agent_memory import Memory
from agent_memory.store import MemoryStore

class MyStore(MemoryStore):
    def store(self, entry): ...        # -> MemoryEntry
    def get(self, memory_id): ...      # -> MemoryEntry | None
    def update(self, entry): ...       # -> MemoryEntry
    def delete(self, memory_id): ...   # -> bool
    def list_all(self, limit=100, offset=0, *, scopes=None,
                 include_archived=False, include_expired=False,
                 memory_type=None, include_superseded=False): ...
    def search(self, query, top_k=5, *, scopes=None, include_archived=False,
               include_expired=False, include_superseded=False):
        ...                            # -> list[tuple[MemoryEntry, float]]
    def keyword_search(self, query, top_k=5, *, scopes=None,
                       include_archived=False, include_expired=False,
                       include_superseded=False):
        ...                            # -> list[tuple[MemoryEntry, float]]
    @property
    def count(self): ...                # -> int

memory = Memory(store=MyStore())
```

- The eight abstract methods above are the frozen interface; `touch`,
  `stats`, and `cleanup_expired` have default implementations you may
  override for speed. Adding a new abstract method would be a breaking
  change and follows the major-release rule.
- Honour the `include_*` flags exactly: archived, expired, and superseded
  entries must not leak into default `list_all`/`search` results, or the
  decision layer will serve state it promised to retire.
- Raise the SDK exception family (`MemoryStoreError`, `MemoryWriteError`,
  `BackendConnectionError`, …) for backend failures so callers can catch
  `AgentMemoryError` once. Do not swallow a failed write and return the
  entry as if stored.
- `SqliteMemoryStore(persist_dir=..., collection_name=..., embedder=...,
  enable_embeddings="auto")` is the reference implementation and the
  default. With the optional `semantic` extra installed its `search()`
  uses vector similarity; without it, search falls back to the lexical
  index — same API, different recall. Do not assume embeddings are active
  in a bare install.

## Policies and tuning injection

`DecisionPolicy` is the scoring/action-selection seam: implement
`score(entry, semantic, keyword)` and
`select_action(results, *, replay_threshold, restore_threshold,
verify_threshold)` to replace ranking policy without forking retrieval.
`DefaultPolicy` is the shipped implementation. `DecisionConfig` and
`IngestionConfig` carry the decision/ingestion thresholds as named,
documented fields — override them by constructing
`DecisionConfig(field=value)` and passing it to `Memory`, rather than
monkey-patching constants. Field names follow the deprecation process;
default values are tuning (see stability.md).

## Errors

Catch `AgentMemoryError` for the SDK family, or a subclass for one failure
mode: `ConfigurationError` (bad constructor arguments),
`BackendConnectionError` (backend unreachable at construction),
`MemoryStoreError` / `MemoryWriteError` / `MemoryNotFoundError` (storage),
`RetrievalError` (search), `DecisionError` (decision engine),
`ExtractionError` (entity/memory extraction). Caller mistakes that are not
backend failures raise the ordinary Python errors: `ValueError` for an
unknown supersede target, cross-tenant supersede, or invalid scoped view,
and pydantic validation errors for out-of-range model fields. Unknown ids
on read paths return `None` / `False` / `[]` as documented above instead
of raising — absence is a normal state in a memory store, not a failure.
