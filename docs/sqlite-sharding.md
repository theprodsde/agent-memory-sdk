# Scope-based SQLite sharding (#22)

## Problem

`SqliteMemoryStore` keeps every scope (`session`, `user`, `project`,
`workspace`, `team`, `global`) in one SQLite file. SQLite allows one writer
per database even in WAL mode, so a hot `session` scope serialises writes
against durable `user`/`project` scopes, and one file must carry the FTS5
index, Bloom filter, and page cache for the whole corpus. Scope is already
the SDK's primary partition key on every read (`scopes=[...]`), so it is the
natural shard key.

## Design

`ShardedSqliteMemoryStore` (in `agent_memory/sharded_sqlite_store.py`)
implements the same `MemoryStore` interface by composing one
`SqliteMemoryStore` per `MemoryScope` — composition, not a fork of the
SQLite code, so FTS5/Bloom/vector behaviour per shard is identical to the
single-file store.

- **Layout.** Shard files live under `persist_dir` as
  `{collection_name}__{scope}.db` (e.g. `agent_memories__user.db`).
  `collection_name` is validated to a filename-safe token so it cannot
  escape `persist_dir`.
- **Writes route by `entry.scope`.** If the same `id` already exists in a
  different shard (scope changed on update), the stale copy is deleted
  after the new write lands, so an id lives in exactly one shard.
- **Point reads** (`get`/`delete`/`touch`) probe shards; there is no
  separate id→shard index to keep consistent. Six probes worst case, each
  an indexed primary-key lookup.
- **Fan-out reads** (`list_all`, `search`, `keyword_search`) only touch
  the shards named by `scopes` (all shards when `scopes` is `None`).
  Each shard is asked for `limit + offset` (list) or `top_k` (search)
  rows; results are merged in Python: list by `updated_at` desc with
  `limit`/`offset` applied after the merge, search by score desc with
  duplicate ids collapsed to their best score.
- **Aggregates** (`count`, `stats`, `cleanup_expired`) sum/merge per-shard
  results. `stats()` also reports a `by_scope` breakdown.
- **Partial failure.** A fan-out read quarantines a failing shard: it logs
  a warning and serves the remaining shards. Only if *every* targeted
  shard fails does the call raise. Writes never silently succeed — a
  failed shard write propagates.
- **Migration.** `migrate_from(source)` copies every entry (including
  archived/expired/superseded) from any `MemoryStore` into the shards via
  upsert, so it is idempotent and safe to re-run. It returns the number
  of entries copied. The source is left untouched.

## Usage

```python
from agent_memory import Memory, ShardedSqliteMemoryStore

memory = Memory(backend="sqlite-sharded", persist_dir=".agent_memory")

# or directly, and migrate an existing single-file store:
store = ShardedSqliteMemoryStore(persist_dir=".agent_memory")
store.migrate_from(old_sqlite_store)
```

## Non-goals / caveats

- Cross-shard search scores are merged as returned by each shard. FTS5
  BM25 ranks are corpus-relative, so scores from a small shard and a large
  shard are not perfectly calibrated against each other; each shard's
  scores are already coverage-scaled to `[0, 1]`, which keeps the merge
  sane but not exact. Scope-filtered searches (the common case) are exact.
- No cross-shard transactions: a scope-changing update is write-then-delete,
  so a crash between the two can leave a duplicate id in two shards.
  `get` returns the first copy found; re-running the update (or deleting
  the id) converges. This matches the SDK's quarantine-over-blocking
  principle — the correct path proceeds, duplicates are detectable.
- Sharding is by scope only. Per-tenant isolation remains `TenantRegistry`
  (#25); the two compose (a tenant store can itself be sharded).
- `semantic_search_enabled` is true when any shard has embeddings enabled;
  shards without them answer `search()` lexically, as the single-file
  store does.
