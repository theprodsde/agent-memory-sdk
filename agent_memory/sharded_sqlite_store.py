"""Scope-based SQLite sharding (#22).

One :class:`~agent_memory.sqlite_store.SqliteMemoryStore` per
:class:`~agent_memory.models.MemoryScope`, composed behind the same
:class:`~agent_memory.store.MemoryStore` interface. See
``docs/sqlite-sharding.md`` for the design, failure semantics, and caveats.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from agent_memory.embeddings import Embedder
from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryEntry, MemoryScope, MemoryType
from agent_memory.sqlite_store import SqliteMemoryStore
from agent_memory.store import MemoryStore

log = get_logger(__name__)

# The collection name becomes part of every shard filename; keep it a plain
# filename token so it can never traverse out of persist_dir.
_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_T = TypeVar("_T")


class ShardedSqliteMemoryStore(MemoryStore):
    """SQLite storage sharded by scope: one database file per scope.

    Writes route to the shard for ``entry.scope``; reads fan out to the
    shards named by ``scopes`` (all of them when omitted) and merge.
    A failing shard is quarantined on fan-out reads — logged, skipped,
    remaining shards served — and only an all-shards failure raises.
    """

    def __init__(
        self,
        persist_dir: str | Path = ".agent_memory",
        collection_name: str = "agent_memories",
        embedder: Embedder | None = None,
        enable_embeddings: bool | str = "auto",
    ) -> None:
        if not _COLLECTION_NAME_RE.match(collection_name):
            raise ValueError(
                f"collection_name must match {_COLLECTION_NAME_RE.pattern!r}, "
                f"got {collection_name!r}"
            )
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._shards: dict[MemoryScope, SqliteMemoryStore] = {
            scope: SqliteMemoryStore(
                persist_dir=self.persist_dir,
                collection_name=f"{collection_name}__{scope.value}",
                embedder=embedder,
                enable_embeddings=enable_embeddings,
            )
            for scope in MemoryScope
        }
        # Serialises scope-changing updates so two concurrent moves of the
        # same id cannot interleave write/delete and strand a copy.
        self._move_lock = threading.Lock()
        log.info(
            "Sharded SQLite store ready  dir=%s  collection=%s  shards=%d",
            self.persist_dir, collection_name, len(self._shards),
        )

    # ------------------------------------------------------------------
    # Introspection / lifecycle
    # ------------------------------------------------------------------

    def shard_for(self, scope: MemoryScope) -> SqliteMemoryStore:
        """The underlying single-file store for *scope*."""
        return self._shards[scope]

    @property
    def semantic_search_enabled(self) -> bool:
        """True when any shard answers search() with real embeddings."""
        return any(s.semantic_search_enabled for s in self._shards.values())

    def close(self) -> None:
        for shard in self._shards.values():
            shard.close()

    def rebuild_indexes(self) -> None:
        for shard in self._shards.values():
            shard.rebuild_indexes()

    # ------------------------------------------------------------------
    # Routing helpers
    # ------------------------------------------------------------------

    def _target_scopes(
        self, scopes: list[MemoryScope] | None
    ) -> list[MemoryScope]:
        if not scopes:
            return list(MemoryScope)
        # Preserve caller order, drop duplicates.
        return list(dict.fromkeys(scopes))

    def _fan_out(
        self,
        scopes: list[MemoryScope] | None,
        operation: Callable[[SqliteMemoryStore], _T],
        *,
        what: str,
    ) -> list[_T]:
        """Run *operation* per targeted shard, quarantining failures.

        A shard that raises is logged and skipped so one bad file cannot
        take down reads for every scope; if every targeted shard fails,
        the last error propagates instead of a silently empty result.
        """
        results: list[_T] = []
        last_error: Exception | None = None
        for scope in self._target_scopes(scopes):
            try:
                results.append(operation(self._shards[scope]))
            except Exception as exc:  # quarantine this shard, serve the rest
                last_error = exc
                log.warning(
                    "sharded %s: shard %s failed, serving remaining shards: %s",
                    what, scope.value, exc,
                )
        if not results and last_error is not None:
            raise last_error
        return results

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        return sum(shard.count for shard in self._shards.values())

    def store(self, entry: MemoryEntry) -> MemoryEntry:
        with self._move_lock:
            stored = self._shards[entry.scope].store(entry)
            # Scope changed on update: remove the stale copy so the id
            # lives in exactly one shard. Write-then-delete means a crash
            # can duplicate, never lose, the entry (see design doc).
            for scope, shard in self._shards.items():
                if scope is not entry.scope and shard.get(entry.id) is not None:
                    log.debug(
                        "store  id=%s moved %s -> %s",
                        entry.id[:8], scope.value, entry.scope.value,
                    )
                    shard.delete(entry.id)
            return stored

    def update(self, entry: MemoryEntry) -> MemoryEntry:
        return self.store(entry)

    def get(self, memory_id: str) -> MemoryEntry | None:
        for shard in self._shards.values():
            entry = shard.get(memory_id)
            if entry is not None:
                return entry
        return None

    def delete(self, memory_id: str) -> bool:
        # Delete from every shard: also converges any duplicate left by a
        # crashed scope move.
        return any([shard.delete(memory_id) for shard in self._shards.values()])

    def touch(self, memory_id: str) -> bool:
        for shard in self._shards.values():
            if shard.touch(memory_id):
                return True
        return False

    # ------------------------------------------------------------------
    # Listing and search (fan-out + merge)
    # ------------------------------------------------------------------

    def list_all(
        self,
        limit: int = 100,
        offset: int = 0,
        *,
        scopes: list[MemoryScope] | None = None,
        include_archived: bool = False,
        include_expired: bool = False,
        memory_type: MemoryType | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryEntry]:
        # Each shard must return enough rows that the global page is
        # correct after merging: worst case every row on the page comes
        # from a single shard.
        per_shard = self._fan_out(
            scopes,
            lambda shard: shard.list_all(
                limit=limit + offset,
                offset=0,
                include_archived=include_archived,
                include_expired=include_expired,
                memory_type=memory_type,
                include_superseded=include_superseded,
            ),
            what="list_all",
        )
        merged = [entry for entries in per_shard for entry in entries]
        merged.sort(key=lambda e: e.updated_at, reverse=True)
        return merged[offset : offset + limit]

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        scopes: list[MemoryScope] | None = None,
        include_archived: bool = False,
        include_expired: bool = False,
        include_superseded: bool = False,
    ) -> list[tuple[MemoryEntry, float]]:
        return self._merged_search(
            lambda shard: shard.search(
                query,
                top_k=top_k,
                include_archived=include_archived,
                include_expired=include_expired,
                include_superseded=include_superseded,
            ),
            scopes=scopes,
            top_k=top_k,
            what="search",
        )

    def keyword_search(
        self,
        query: str,
        top_k: int = 5,
        *,
        scopes: list[MemoryScope] | None = None,
        include_archived: bool = False,
        include_expired: bool = False,
        include_superseded: bool = False,
    ) -> list[tuple[MemoryEntry, float]]:
        return self._merged_search(
            lambda shard: shard.keyword_search(
                query,
                top_k=top_k,
                include_archived=include_archived,
                include_expired=include_expired,
                include_superseded=include_superseded,
            ),
            scopes=scopes,
            top_k=top_k,
            what="keyword_search",
        )

    def _merged_search(
        self,
        operation: Callable[[SqliteMemoryStore], list[tuple[MemoryEntry, float]]],
        *,
        scopes: list[MemoryScope] | None,
        top_k: int,
        what: str,
    ) -> list[tuple[MemoryEntry, float]]:
        per_shard = self._fan_out(scopes, operation, what=what)
        best: dict[str, tuple[MemoryEntry, float]] = {}
        for hits in per_shard:
            for entry, score in hits:
                current = best.get(entry.id)
                if current is None or score > current[1]:
                    best[entry.id] = (entry, score)
        merged = sorted(best.values(), key=lambda pair: pair[1], reverse=True)
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        by_state: Counter[str] = Counter()
        by_type: Counter[str] = Counter()
        by_scope: dict[str, int] = {}
        total = 0
        total_access = 0
        for scope, shard in self._shards.items():
            shard_stats = shard.stats()
            if shard_stats["total"]:
                by_scope[scope.value] = shard_stats["total"]
            total += shard_stats["total"]
            total_access += shard_stats["total_access_count"]
            by_state.update(shard_stats["by_state"])
            by_type.update(shard_stats["by_type"])
        return {
            "total": total,
            "by_state": dict(by_state),
            "by_type": dict(by_type),
            "by_scope": by_scope,
            "total_access_count": total_access,
        }

    def cleanup_expired(self, *, delete: bool = False) -> dict[str, int]:
        expired = 0
        deleted = 0
        for shard in self._shards.values():
            result = shard.cleanup_expired(delete=delete)
            expired += result["expired"]
            deleted += result["deleted"]
        return {"expired": expired, "deleted": deleted}

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def migrate_from(self, source: MemoryStore, *, batch_size: int = 1_000) -> int:
        """Copy every entry from *source* into its scope shard.

        Includes archived, expired, and superseded entries. Upserts by id,
        so re-running is idempotent; the source is never modified.
        Returns the number of entries copied.
        """
        copied = 0
        offset = 0
        while True:
            batch = source.list_all(
                limit=batch_size,
                offset=offset,
                include_archived=True,
                include_expired=True,
                include_superseded=True,
            )
            if not batch:
                break
            for entry in batch:
                self.store(entry)
                copied += 1
            offset += len(batch)
            if len(batch) < batch_size:
                break
        log.info("migrate_from copied %d entries into sharded store", copied)
        return copied
