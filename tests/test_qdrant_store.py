"""Tests for the Qdrant memory store backend (#18).

Uses qdrant-client's in-memory mode, so no Qdrant server is required.
Skips the whole module when qdrant-client is not installed.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pytest

try:
    import qdrant_client  # noqa: F401

    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

pytestmark = pytest.mark.skipif(not QDRANT_AVAILABLE, reason="qdrant-client not installed")

DIM = 16


def fake_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words embedder: shared words => higher cosine."""
    vectors = []
    for text in texts:
        vec = [0.0] * DIM
        for token in text.lower().split():
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[digest % DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def make_store(**kwargs):
    from qdrant_client import QdrantClient

    from agent_memory.qdrant_store import QdrantMemoryStore

    kwargs.setdefault("client", QdrantClient(":memory:"))
    kwargs.setdefault("embedder", fake_embedder)
    return QdrantMemoryStore(**kwargs)


def test_store_and_get_roundtrip():
    from agent_memory.models import MemoryEntry, MemoryScope, MemoryType

    store = make_store()
    entry = MemoryEntry(
        query="hello qdrant",
        response="it works",
        type=MemoryType.FACT,
        scope=MemoryScope.PROJECT,
        tags=["a", "b"],
        metadata={"k": 1},
        source="user",
        actor="alice",
        resource="profile",
    )
    store.store(entry)
    fetched = store.get(entry.id)
    assert fetched is not None
    assert fetched.query == "hello qdrant"
    assert fetched.type == MemoryType.FACT
    assert fetched.scope == MemoryScope.PROJECT
    assert fetched.tags == ["a", "b"]
    assert fetched.metadata == {"k": 1}
    assert fetched.source == "user"
    assert fetched.actor == "alice"
    assert fetched.resource == "profile"


def test_custom_string_id_roundtrip():
    from agent_memory.models import MemoryEntry

    store = make_store()
    entry = MemoryEntry(id="my-custom-id", query="q", response="r")
    store.store(entry)
    fetched = store.get("my-custom-id")
    assert fetched is not None and fetched.id == "my-custom-id"
    assert store.delete("my-custom-id") is True
    assert store.get("my-custom-id") is None


def test_count_update_delete():
    from agent_memory.models import MemoryEntry

    store = make_store()
    assert store.count == 0
    entry = MemoryEntry(query="original", response="old")
    store.store(entry)
    assert store.count == 1
    entry.response = "new"
    store.update(entry)
    assert store.count == 1
    assert store.get(entry.id).response == "new"
    assert store.delete(entry.id) is True
    assert store.delete(entry.id) is False
    assert store.get("missing") is None


def test_search_ranks_semantic_match_first_and_filters_scope():
    from agent_memory.models import MemoryEntry, MemoryScope

    store = make_store()
    store.store(MemoryEntry(query="python async programming", response="use asyncio"))
    store.store(MemoryEntry(query="baking bread flour yeast", response="oven"))
    store.store(
        MemoryEntry(query="python async frameworks", response="fastapi", scope=MemoryScope.GLOBAL)
    )

    results = store.search("python async programming", top_k=5)
    assert results
    assert results[0][0].query == "python async programming"
    assert 0.0 < results[0][1] <= 1.0

    scoped = store.search("python async", top_k=5, scopes=[MemoryScope.GLOBAL])
    assert scoped
    assert all(e.scope == MemoryScope.GLOBAL for e, _ in scoped)


def test_archived_expired_superseded_excluded_by_default():
    from agent_memory.models import MemoryEntry

    store = make_store()
    past = datetime(2000, 1, 1, tzinfo=timezone.utc)
    store.store(MemoryEntry(query="archived topic", response="r", archived=True))
    store.store(MemoryEntry(query="expired topic", response="r", expires_at=past))
    store.store(
        MemoryEntry(
            query="superseded topic",
            response="r",
            valid_from=past,
            valid_until=past + timedelta(days=1),
            superseded_by="newer",
        )
    )
    store.store(MemoryEntry(query="current topic", response="r"))

    assert [e.query for e in store.list_all()] == ["current topic"]
    assert len(store.list_all(include_archived=True, include_expired=True,
                               include_superseded=True)) == 4
    hits = store.search("topic", top_k=10)
    assert [e.query for e, _ in hits] == ["current topic"]


def test_keyword_search_and_empty_store():
    from agent_memory.models import MemoryEntry

    store = make_store()
    assert store.keyword_search("anything") == []
    assert store.search("anything") == []
    store.store(MemoryEntry(query="machine learning algorithms", response="gradient descent"))
    store.store(MemoryEntry(query="cooking pasta recipes", response="boil water"))
    results = store.keyword_search("machine learning", top_k=5)
    assert results and "machine" in results[0][0].query


def test_list_all_type_filter_and_pagination():
    from agent_memory.models import MemoryEntry, MemoryType

    store = make_store()
    for i in range(5):
        store.store(MemoryEntry(query=f"fact {i}", response="r", type=MemoryType.FACT))
    store.store(MemoryEntry(query="code", response="r", type=MemoryType.CODE))
    assert len(store.list_all(memory_type=MemoryType.FACT)) == 5
    page = store.list_all(limit=2, offset=2)
    assert len(page) == 2


def test_stats_and_cleanup():
    from agent_memory.models import MemoryEntry, MemoryType

    store = make_store()
    store.store(MemoryEntry(query="q1", response="r1", type=MemoryType.FACT))
    past = datetime(2000, 1, 1, tzinfo=timezone.utc)
    store.store(MemoryEntry(query="old", response="r", expires_at=past))
    stats = store.stats()
    assert stats["total"] == 2
    assert stats["by_type"]["fact"] == 1
    result = store.cleanup_expired(delete=True)
    assert result["deleted"] == 1
    assert store.count == 1


def test_missing_embedder_fails_loudly(monkeypatch):
    from qdrant_client import QdrantClient

    import agent_memory.qdrant_store as qdrant_store

    monkeypatch.setattr(qdrant_store, "get_default_embedder", lambda: None)
    with pytest.raises(ImportError, match="semantic"):
        qdrant_store.QdrantMemoryStore(client=QdrantClient(":memory:"))


def test_dimension_mismatch_on_existing_collection_fails_loudly():
    from qdrant_client import QdrantClient

    from agent_memory.qdrant_store import QdrantMemoryStore

    client = QdrantClient(":memory:")
    QdrantMemoryStore(client=client, embedder=fake_embedder)

    def other_embedder(texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]

    with pytest.raises(ValueError, match="dimension"):
        QdrantMemoryStore(client=client, embedder=other_embedder)


def test_wrong_dimension_vector_from_embedder_fails_loudly():
    from agent_memory.models import MemoryEntry

    calls = {"n": 0}

    def flaky_embedder(texts: list[str]) -> list[list[float]]:
        calls["n"] += 1
        dim = DIM if calls["n"] == 1 else 4  # probe ok, store-time wrong
        return [[0.1] * dim for _ in texts]

    store = make_store(embedder=flaky_embedder)
    with pytest.raises(ValueError, match="dimension"):
        store.store(MemoryEntry(query="q", response="r"))


def test_manager_backend_wiring():
    from qdrant_client import QdrantClient

    from agent_memory import Memory

    memory = Memory(
        backend="qdrant",
        client=QdrantClient(":memory:"),
        embedder=fake_embedder,
    )
    memory.remember("the deploy key rotates monthly", "rotate it monthly")
    decision = memory.resolve("the deploy key rotates monthly")
    assert decision.memory is not None
