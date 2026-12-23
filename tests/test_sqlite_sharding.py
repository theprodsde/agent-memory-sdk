"""Scope-based SQLite sharding (#22)."""

from __future__ import annotations

import pytest

from agent_memory import Memory, ShardedSqliteMemoryStore
from agent_memory.models import MemoryEntry, MemoryScope, MemoryType
from agent_memory.sqlite_store import SqliteMemoryStore


def _entry(query: str, scope: MemoryScope, **kwargs: object) -> MemoryEntry:
    return MemoryEntry(
        query=query,
        response=f"answer: {query}",
        content=f"content about {query}",
        type=MemoryType.FACT,
        scope=scope,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.fixture()
def store(tmp_path) -> ShardedSqliteMemoryStore:
    return ShardedSqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )


def test_one_file_per_scope(store: ShardedSqliteMemoryStore, tmp_path) -> None:
    for scope in MemoryScope:
        assert (tmp_path / f"mem__{scope.value}.db").exists()


def test_invalid_collection_name_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        ShardedSqliteMemoryStore(
            persist_dir=tmp_path, collection_name="../escape", enable_embeddings=False
        )


def test_write_routes_by_scope_and_get_finds_it(store: ShardedSqliteMemoryStore) -> None:
    entry = _entry("deploy window", MemoryScope.PROJECT)
    store.store(entry)
    fetched = store.get(entry.id)
    assert fetched is not None
    assert fetched.scope is MemoryScope.PROJECT
    assert store.count == 1
    assert store.shard_for(MemoryScope.PROJECT).count == 1
    assert store.shard_for(MemoryScope.USER).count == 0


def test_scope_change_moves_entry_between_shards(store: ShardedSqliteMemoryStore) -> None:
    entry = _entry("favourite editor", MemoryScope.SESSION)
    store.store(entry)
    entry.scope = MemoryScope.USER
    store.update(entry)
    assert store.count == 1
    assert store.shard_for(MemoryScope.SESSION).count == 0
    assert store.shard_for(MemoryScope.USER).count == 1
    fetched = store.get(entry.id)
    assert fetched is not None and fetched.scope is MemoryScope.USER


def test_delete_and_touch_across_shards(store: ShardedSqliteMemoryStore) -> None:
    entry = _entry("on-call rotation", MemoryScope.TEAM)
    store.store(entry)
    assert store.touch(entry.id) is True
    fetched = store.get(entry.id)
    assert fetched is not None and fetched.access_count == 1
    assert store.delete(entry.id) is True
    assert store.get(entry.id) is None
    assert store.delete(entry.id) is False
    assert store.touch(entry.id) is False


def test_list_all_merges_and_paginates_after_merge(store: ShardedSqliteMemoryStore) -> None:
    for i in range(3):
        store.store(_entry(f"user fact {i}", MemoryScope.USER))
        store.store(_entry(f"project fact {i}", MemoryScope.PROJECT))
    page1 = store.list_all(limit=4, offset=0)
    page2 = store.list_all(limit=4, offset=4)
    assert len(page1) == 4 and len(page2) == 2
    ids = [e.id for e in page1 + page2]
    assert len(set(ids)) == 6
    updated = [e.updated_at for e in page1 + page2]
    assert updated == sorted(updated, reverse=True)


def test_list_all_scope_filter_only_touches_those_shards(
    store: ShardedSqliteMemoryStore,
) -> None:
    store.store(_entry("user fact", MemoryScope.USER))
    store.store(_entry("global fact", MemoryScope.GLOBAL))
    only_user = store.list_all(scopes=[MemoryScope.USER])
    assert [e.scope for e in only_user] == [MemoryScope.USER]


def test_keyword_search_fans_out_and_merges(store: ShardedSqliteMemoryStore) -> None:
    store.store(_entry("kubernetes rollback procedure", MemoryScope.PROJECT))
    store.store(_entry("kubernetes cluster owner", MemoryScope.TEAM))
    store.store(_entry("lunch preferences", MemoryScope.USER))
    hits = store.keyword_search("kubernetes", top_k=5)
    assert {e.scope for e, _ in hits} == {MemoryScope.PROJECT, MemoryScope.TEAM}
    scoped = store.keyword_search("kubernetes", top_k=5, scopes=[MemoryScope.TEAM])
    assert [e.scope for e, _ in scoped] == [MemoryScope.TEAM]


def test_search_without_embeddings_is_lexical(store: ShardedSqliteMemoryStore) -> None:
    store.store(_entry("database backup schedule", MemoryScope.WORKSPACE))
    hits = store.search("database backup", top_k=3)
    assert hits and hits[0][0].scope is MemoryScope.WORKSPACE
    assert store.semantic_search_enabled is False


def test_stats_merges_with_by_scope(store: ShardedSqliteMemoryStore) -> None:
    store.store(_entry("a fact", MemoryScope.USER))
    store.store(_entry("b fact", MemoryScope.USER))
    store.store(_entry("c fact", MemoryScope.GLOBAL))
    stats = store.stats()
    assert stats["total"] == 3
    assert stats["by_scope"] == {"user": 2, "global": 1}
    assert stats["by_state"]["active"] == 3


def test_cleanup_expired_sums_shards(store: ShardedSqliteMemoryStore) -> None:
    from datetime import datetime, timedelta, timezone

    past = datetime.now(timezone.utc) - timedelta(hours=1)
    store.store(_entry("stale session", MemoryScope.SESSION, expires_at=past))
    store.store(_entry("stale user", MemoryScope.USER, expires_at=past))
    store.store(_entry("fresh user", MemoryScope.USER))
    result = store.cleanup_expired(delete=True)
    assert result["deleted"] == 2
    assert store.count == 1


def test_failing_shard_quarantined_on_fanout(store: ShardedSqliteMemoryStore, monkeypatch) -> None:
    store.store(_entry("kubernetes notes", MemoryScope.PROJECT))
    store.store(_entry("kubernetes owner", MemoryScope.TEAM))

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("shard unavailable")

    monkeypatch.setattr(store.shard_for(MemoryScope.TEAM), "keyword_search", boom)
    hits = store.keyword_search("kubernetes", top_k=5)
    assert [e.scope for e, _ in hits] == [MemoryScope.PROJECT]


def test_all_shards_failing_raises(store: ShardedSqliteMemoryStore, monkeypatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("shard unavailable")

    for scope in MemoryScope:
        monkeypatch.setattr(store.shard_for(scope), "keyword_search", boom)
    with pytest.raises(RuntimeError):
        store.keyword_search("anything", top_k=5)


def test_migrate_from_single_file_store(tmp_path) -> None:
    source = SqliteMemoryStore(
        persist_dir=tmp_path / "old", collection_name="mem", enable_embeddings=False
    )
    source.store(_entry("user preference", MemoryScope.USER))
    source.store(_entry("project convention", MemoryScope.PROJECT))
    archived = _entry("old decision", MemoryScope.TEAM, archived=True)
    source.store(archived)

    target = ShardedSqliteMemoryStore(
        persist_dir=tmp_path / "new", collection_name="mem", enable_embeddings=False
    )
    copied = target.migrate_from(source)
    assert copied == 3
    assert target.count == 3
    assert target.get(archived.id) is not None
    # Idempotent: re-running does not duplicate.
    assert target.migrate_from(source) == 3
    assert target.count == 3
    # Source untouched.
    assert source.count == 3


def test_memory_backend_sqlite_sharded(tmp_path) -> None:
    memory = Memory(
        backend="sqlite-sharded", persist_dir=tmp_path, enable_embeddings=False
    )
    memory.remember("What is the deploy day?", "Tuesday", scope=MemoryScope.PROJECT)
    decision = memory.resolve("What is the deploy day?")
    assert decision.response == "Tuesday"
    assert isinstance(memory.store, ShardedSqliteMemoryStore)


def test_persistence_across_reopen(tmp_path) -> None:
    first = ShardedSqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )
    entry = _entry("durable fact", MemoryScope.USER)
    first.store(entry)
    first.close()
    second = ShardedSqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )
    fetched = second.get(entry.id)
    assert fetched is not None and fetched.query == "durable fact"
