"""Tests for the Redis VSS (RediSearch vector) memory store (#20).

No live Redis: FakeRedisVSS implements the hash/sorted-set/set commands the
store uses plus FT.CREATE / FT.INFO / FT.SEARCH with real cosine scoring
over the stored float32 vectors, so ranking and filtering are exercised
end to end. Live Redis Stack behaviour is not covered here.
"""
from __future__ import annotations

import hashlib
import math
import re
import struct
from datetime import datetime, timedelta, timezone

import pytest

DIM = 16


def fake_embedder(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vec = [0.0] * DIM
        for token in text.lower().split():
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[digest % DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class FakePipeline:
    def __init__(self, client: FakeRedisVSS) -> None:
        self._client = client
        self._ops: list = []

    def __getattr__(self, name: str):
        def queue(*args):
            self._ops.append((name, args))
            return self

        return queue

    def execute(self):
        return [getattr(self._client, name)(*args) for name, args in self._ops]


class FakeRedisVSS:
    """Minimal in-memory Redis + RediSearch stand-in."""

    def __init__(self, *, search_module: bool = True, existing_dim: int | None = None) -> None:
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, object]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.sets: dict[str, set[str]] = {}
        self.search_module = search_module
        self.index_dim = existing_dim
        self.ft_create_args: tuple | None = None
        self.fail_search = False

    # -- plain Redis commands used by RedisMemoryStore ----------------------
    def ping(self) -> bool:
        return True

    def pipeline(self) -> FakePipeline:
        return FakePipeline(self)

    def set(self, key: str, value: str) -> bool:
        self.strings[key] = value
        return True

    def get(self, key: str):
        return self.strings.get(key)

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            for store in (self.strings, self.hashes):
                if key in store:
                    del store[key]
                    removed += 1
        return removed

    def zadd(self, key: str, mapping: dict) -> int:
        self.zsets.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zrem(self, key: str, member: str) -> int:
        return int(self.zsets.get(key, {}).pop(member, None) is not None)

    def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, {}))

    def zrange(self, key: str, start: int, stop: int) -> list[str]:
        return list(self.zsets.get(key, {}))

    def sadd(self, key: str, member: str) -> int:
        self.sets.setdefault(key, set()).add(member)
        return 1

    def srem(self, key: str, member: str) -> int:
        self.sets.get(key, set()).discard(member)
        return 1

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    def hset(self, key: str, mapping: dict) -> int:
        self.hashes.setdefault(key, {}).update(mapping)
        return len(mapping)

    # -- RediSearch commands --------------------------------------------------
    def execute_command(self, *args):
        command = str(args[0]).upper()
        if not self.search_module:
            raise Exception(f"unknown command '{command.lower()}'")
        if command == "FT.CREATE":
            if self.index_dim is not None:
                raise Exception("Index already exists")
            self.ft_create_args = args
            flat = [str(a) for a in args]
            self.index_dim = int(flat[flat.index("DIM") + 1])
            return "OK"
        if command == "FT.INFO":
            return [
                "index_name", args[1],
                "attributes", [[
                    "identifier", "embedding", "attribute", "embedding",
                    "type", "VECTOR", "algorithm", "HNSW",
                    "data_type", "FLOAT32", "dim", self.index_dim,
                    "distance_metric", "COSINE",
                ]],
            ]
        if command == "FT.SEARCH":
            if self.fail_search:
                raise Exception("SEARCH_TIMEOUT")
            return self._ft_search(args)
        raise Exception(f"unknown command '{command.lower()}'")

    def _ft_search(self, args) -> list:
        query = str(args[2])
        params = list(args)
        vec_bytes = params[params.index("vec") + 1]
        query_vec = list(struct.unpack(f"<{DIM}f", vec_bytes))
        k = int(re.search(r"KNN (\d+)", query).group(1))
        scope_match = re.search(r"@scope:\{([^}]*)\}", query)
        scopes = scope_match.group(1).split("|") if scope_match else None
        exclude_archived = "-@archived:{1}" in query

        scored = []
        for key, fields in self.hashes.items():
            if scopes and fields.get("scope") not in scopes:
                continue
            if exclude_archived and fields.get("archived") == "1":
                continue
            vec = list(struct.unpack(f"<{DIM}f", fields["embedding"]))  # type: ignore[arg-type]
            dot = sum(a * b for a, b in zip(query_vec, vec))
            norm = math.sqrt(sum(a * a for a in query_vec)) * math.sqrt(
                sum(b * b for b in vec)
            )
            distance = 1.0 - (dot / norm if norm else 0.0)
            scored.append((distance, key, fields))
        scored.sort(key=lambda item: item[0])
        reply: list = [len(scored)]
        for distance, key, fields in scored[:k]:
            reply.append(key)
            reply.append(["entry_id", fields["entry_id"], "score", str(distance)])
        return reply


def make_store(client: FakeRedisVSS | None = None, **kwargs):
    from agent_memory.redis_vss_store import RedisVSSMemoryStore

    kwargs.setdefault("redis_client", client or FakeRedisVSS())
    kwargs.setdefault("embedder", fake_embedder)
    return RedisVSSMemoryStore(**kwargs)


def test_index_created_with_hnsw_cosine_schema():
    client = FakeRedisVSS()
    make_store(client)
    args = [str(a) for a in client.ft_create_args]
    assert "ON" in args and "HASH" in args
    assert "agent_memory:vss:" in args  # PREFIX
    assert "VECTOR" in args and "HNSW" in args
    assert args[args.index("DIM") + 1] == str(DIM)
    assert args[args.index("DISTANCE_METRIC") + 1] == "COSINE"
    assert args[args.index("TYPE") + 1] == "FLOAT32"


def test_store_search_roundtrip_and_ranking():
    from agent_memory.models import MemoryEntry, MemoryScope

    store = make_store()
    store.store(MemoryEntry(query="python async programming", response="asyncio"))
    store.store(MemoryEntry(query="baking bread flour yeast", response="oven"))
    store.store(
        MemoryEntry(query="python async frameworks", response="fastapi",
                    scope=MemoryScope.GLOBAL)
    )
    assert store.count == 3

    results = store.search("python async programming", top_k=5)
    assert results[0][0].query == "python async programming"
    assert 0.0 < results[0][1] <= 1.0

    scoped = store.search("python async", top_k=5, scopes=[MemoryScope.GLOBAL])
    assert scoped and all(e.scope == MemoryScope.GLOBAL for e, _ in scoped)


def test_archived_expired_superseded_excluded():
    from agent_memory.models import MemoryEntry

    store = make_store()
    past = datetime(2000, 1, 1, tzinfo=timezone.utc)
    store.store(MemoryEntry(query="archived topic", response="r", archived=True))
    store.store(MemoryEntry(query="expired topic", response="r", expires_at=past))
    store.store(MemoryEntry(
        query="superseded topic", response="r", valid_from=past,
        valid_until=past + timedelta(days=1), superseded_by="newer",
    ))
    store.store(MemoryEntry(query="current topic", response="r"))

    hits = store.search("topic", top_k=10)
    assert [e.query for e, _ in hits] == ["current topic"]
    hits_all = store.search(
        "topic", top_k=10, include_archived=True,
        include_expired=True, include_superseded=True,
    )
    assert len(hits_all) == 4


def test_delete_removes_vector_hash():
    from agent_memory.models import MemoryEntry

    client = FakeRedisVSS()
    store = make_store(client)
    entry = MemoryEntry(query="delete me", response="gone")
    store.store(entry)
    assert len(client.hashes) == 1
    assert store.delete(entry.id) is True
    assert client.hashes == {}
    assert store.search("delete me") == []
    assert store.delete(entry.id) is False


def test_keyword_search_inherited_bm25():
    from agent_memory.models import MemoryEntry

    store = make_store()
    store.store(MemoryEntry(query="machine learning algorithms", response="gradient"))
    store.store(MemoryEntry(query="cooking pasta", response="boil"))
    results = store.keyword_search("machine learning")
    assert results and "machine" in results[0][0].query


def test_missing_search_module_fails_loudly():
    from agent_memory.exceptions import BackendConnectionError

    with pytest.raises(BackendConnectionError, match="RediSearch|FT.CREATE"):
        make_store(FakeRedisVSS(search_module=False))


def test_existing_index_dimension_mismatch_fails_loudly():
    with pytest.raises(ValueError, match="dimension"):
        make_store(FakeRedisVSS(existing_dim=384))


def test_existing_index_same_dimension_is_reused():
    store = make_store(FakeRedisVSS(existing_dim=DIM))
    assert store.count == 0


def test_missing_embedder_fails_loudly(monkeypatch):
    import agent_memory.redis_vss_store as vss

    monkeypatch.setattr(vss, "get_default_embedder", lambda: None)
    with pytest.raises(ImportError, match="semantic"):
        vss.RedisVSSMemoryStore(redis_client=FakeRedisVSS())


def test_search_failure_is_loud_not_bm25_fallback():
    from agent_memory.exceptions import RetrievalError
    from agent_memory.models import MemoryEntry

    client = FakeRedisVSS()
    store = make_store(client)
    store.store(MemoryEntry(query="python async", response="asyncio"))
    client.fail_search = True
    with pytest.raises(RetrievalError):
        store.search("python async")


def test_manager_backend_wiring():
    from agent_memory import Memory

    memory = Memory(
        backend="redis-vss",
        redis_client=FakeRedisVSS(),
        embedder=fake_embedder,
    )
    memory.remember("the deploy key rotates monthly", "rotate it monthly")
    decision = memory.resolve("the deploy key rotates monthly")
    assert decision.memory is not None
