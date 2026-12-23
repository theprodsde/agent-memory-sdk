"""Async concurrent BM25 + vector retrieval (#23)."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from agent_memory import Memory
from agent_memory.exceptions import RetrievalError
from agent_memory.models import MemoryEntry, MemoryScope, MemoryType
from agent_memory.retriever import MemoryRetriever
from agent_memory.sqlite_store import SqliteMemoryStore
from agent_memory.store import MemoryStore


def _entry(query: str, **kwargs: object) -> MemoryEntry:
    return MemoryEntry(
        query=query,
        response=f"answer: {query}",
        content=f"content about {query}",
        type=MemoryType.FACT,
        scope=MemoryScope.USER,
        **kwargs,  # type: ignore[arg-type]
    )


class _SemanticStore(MemoryStore):
    """In-memory store with semantic search and instrumented channels."""

    semantic_search_enabled = True

    def __init__(self, entries: list[MemoryEntry]) -> None:
        self._entries = entries
        self.barrier: threading.Barrier | None = None
        self.fail_keyword = False
        self.fail_vector = False
        self.keyword_calls = 0
        self.vector_calls = 0

    def _channel(self, name: str) -> list[tuple[MemoryEntry, float]]:
        if name == "keyword":
            self.keyword_calls += 1
            if self.fail_keyword:
                raise RuntimeError("keyword channel down")
        else:
            self.vector_calls += 1
            if self.fail_vector:
                raise RuntimeError("vector channel down")
        if self.barrier is not None:
            # Both channels must be in flight together to pass; a
            # sequential implementation times out here.
            self.barrier.wait(timeout=5)
        return [(e, 0.9) for e in self._entries]

    def keyword_search(self, query, top_k=5, **kwargs):  # type: ignore[no-untyped-def]
        return self._channel("keyword")[:top_k]

    def search(self, query, top_k=5, **kwargs):  # type: ignore[no-untyped-def]
        return self._channel("vector")[:top_k]

    def store(self, entry):  # type: ignore[no-untyped-def]
        self._entries.append(entry)
        return entry

    def get(self, memory_id):  # type: ignore[no-untyped-def]
        return next((e for e in self._entries if e.id == memory_id), None)

    def update(self, entry):  # type: ignore[no-untyped-def]
        return entry

    def delete(self, memory_id):  # type: ignore[no-untyped-def]
        return False

    def list_all(self, limit=100, offset=0, **kwargs):  # type: ignore[no-untyped-def]
        return self._entries[offset : offset + limit]

    @property
    def count(self) -> int:
        return len(self._entries)


async def test_aretrieve_runs_channels_concurrently() -> None:
    store = _SemanticStore([_entry("kubernetes rollback")])
    store.barrier = threading.Barrier(2)
    retriever = MemoryRetriever(store)
    results = await retriever.aretrieve("kubernetes rollback", top_k=3)
    assert [r.entry.query for r in results] == ["kubernetes rollback"]
    assert store.keyword_calls == 1 and store.vector_calls == 1


async def test_aretrieve_matches_sync_results(tmp_path) -> None:
    store = SqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )
    store.store(_entry("database backup schedule"))
    store.store(_entry("database restore drill"))
    sync_results = MemoryRetriever(store).retrieve("database backup", top_k=2)
    async_results = await MemoryRetriever(store).aretrieve("database backup", top_k=2)
    assert [r.entry.id for r in async_results] == [r.entry.id for r in sync_results]
    # Scores match up to recency decay between the two calls.
    assert [r.final_score for r in async_results] == pytest.approx(
        [r.final_score for r in sync_results], abs=1e-6
    )


async def test_aretrieve_without_semantic_runs_one_channel(tmp_path) -> None:
    store = SqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )
    store.store(_entry("deploy window is tuesday"))
    retriever = MemoryRetriever(store)
    results = await retriever.aretrieve("deploy window", top_k=3)
    assert results and results[0].entry.query == "deploy window is tuesday"
    best = await retriever.aretrieve_best("deploy window")
    assert best is not None and best.entry.id == results[0].entry.id


async def test_one_channel_failure_is_quarantined() -> None:
    for fail in ("keyword", "vector"):
        store = _SemanticStore([_entry("kubernetes rollback")])
        setattr(store, f"fail_{fail}", True)
        results = await MemoryRetriever(store).aretrieve("kubernetes", top_k=3)
        assert [r.entry.query for r in results] == ["kubernetes rollback"], fail


def test_sync_one_channel_failure_is_quarantined_too() -> None:
    store = _SemanticStore([_entry("kubernetes rollback")])
    store.fail_vector = True
    results = MemoryRetriever(store).retrieve("kubernetes", top_k=3)
    assert [r.entry.query for r in results] == ["kubernetes rollback"]


async def test_both_channels_failing_raises() -> None:
    store = _SemanticStore([_entry("kubernetes rollback")])
    store.fail_keyword = True
    store.fail_vector = True
    with pytest.raises(RetrievalError):
        await MemoryRetriever(store).aretrieve("kubernetes", top_k=3)


async def test_aretrieve_is_faster_than_sequential_channels() -> None:
    class SlowStore(_SemanticStore):
        def _channel(self, name: str):  # type: ignore[no-untyped-def]
            time.sleep(0.3)
            return super()._channel(name)

    store = SlowStore([_entry("kubernetes rollback")])
    started = time.perf_counter()
    await MemoryRetriever(store).aretrieve("kubernetes", top_k=3)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.55  # sequential would be >= 0.6


async def test_concurrent_aretrieve_calls_share_cache_safely(tmp_path) -> None:
    store = SqliteMemoryStore(
        persist_dir=tmp_path, collection_name="mem", enable_embeddings=False
    )
    store.store(_entry("on-call rotation weekly"))
    retriever = MemoryRetriever(store)
    batches = await asyncio.gather(
        *[retriever.aretrieve("on-call rotation", top_k=2) for _ in range(10)]
    )
    assert all(len(b) == 1 for b in batches)


async def test_memory_aresolve_uses_async_retrieval(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path, enable_embeddings=False)
    await memory.aremember("What is the deploy day?", "Tuesday")
    decision = await memory.aresolve("What is the deploy day?")
    assert decision.response == "Tuesday"
    # where= parity with resolve()
    filtered = await memory.aresolve(
        "What is the deploy day?", where=lambda e: False
    )
    assert filtered.response is None
