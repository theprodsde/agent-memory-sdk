"""Tests for the Elasticsearch/OpenSearch memory store (#21).

No live cluster: FakeSearchClient implements the subset of both client
APIs the store uses (ES kwargs style and OpenSearch body style), stores
documents in memory, and scores kNN with real cosine similarity mapped to
each engine's ``_score`` convention ((1+cos)/2). Live-cluster behaviour is
not covered here.
"""
from __future__ import annotations

import hashlib
import math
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


class FakeNotFound(Exception):
    status_code = 404


class FakeIndices:
    def __init__(self, client: FakeSearchClient) -> None:
        self._client = client

    def exists(self, index: str) -> bool:
        return self._client.index_exists

    def create(self, index: str, **kwargs) -> dict:
        self._client.created_with = kwargs
        self._client.index_exists = True
        return {"acknowledged": True}

    def get_mapping(self, index: str) -> dict:
        return {self._client.mapping_index_name or index: {"mappings": {"properties": {
            "embedding": self._client.existing_embedding_mapping,
        }}}}


class FakeSearchClient:
    def __init__(
        self,
        *,
        ping_ok: bool = True,
        existing_embedding_mapping: dict | None = None,
        mapping_index_name: str | None = None,
    ) -> None:
        self.docs: dict[str, dict] = {}
        self.ping_ok = ping_ok
        self.index_exists = existing_embedding_mapping is not None
        self.existing_embedding_mapping = existing_embedding_mapping or {}
        self.created_with: dict | None = None
        self.mapping_index_name = mapping_index_name
        self.indices = FakeIndices(self)

    def ping(self) -> bool:
        return self.ping_ok

    def index(self, index: str, id: str, document: dict | None = None,
              body: dict | None = None, **kwargs) -> dict:
        self.docs[id] = document if document is not None else body
        return {"result": "created"}

    def get(self, index: str, id: str) -> dict:
        if id not in self.docs:
            raise FakeNotFound(id)
        return {"_id": id, "_source": self.docs[id]}

    def delete(self, index: str, id: str, **kwargs) -> dict:
        if id not in self.docs:
            raise FakeNotFound(id)
        del self.docs[id]
        return {"result": "deleted"}

    def count(self, index: str) -> dict:
        return {"count": len(self.docs)}

    def search(self, index: str, **kwargs) -> dict:
        body = kwargs.get("body") or {}
        query = kwargs.get("query", body.get("query"))
        knn = kwargs.get("knn", body.get("knn"))
        size = kwargs.get("size", body.get("size", 10))
        sort = kwargs.get("sort", body.get("sort"))
        search_after = kwargs.get("search_after", body.get("search_after"))
        hits = []
        for doc_id, doc in self.docs.items():
            if knn is not None:  # Elasticsearch top-level knn clause
                if not self._passes_filter(doc, knn.get("filter")):
                    continue
                score = (1.0 + self._cosine(knn["query_vector"], doc["embedding"])) / 2.0
            elif query and "knn" in query:  # OpenSearch knn query
                spec = query["knn"]["embedding"]
                if not self._passes_filter(doc, spec.get("filter")):
                    continue
                score = (1.0 + self._cosine(spec["vector"], doc["embedding"])) / 2.0
            elif query and "bool" in query:
                bool_q = query["bool"]
                if not self._passes_filter(doc, {"bool": {"filter": bool_q.get("filter", [])}}):
                    continue
                must = bool_q.get("must", [])
                if must and "multi_match" in must[0]:
                    terms = set(must[0]["multi_match"]["query"].lower().split())
                    text = f"{doc['query']} {doc['content']}".lower()
                    score = float(sum(1 for t in terms if t in text))
                    if score == 0:
                        continue
                else:
                    score = 1.0
            else:
                score = 1.0
            hits.append({"_id": doc_id, "_score": score, "_source": doc})
        if sort:
            hits.sort(key=lambda h: (h["_source"]["updated_at"], h["_id"]), reverse=True)
            for h in hits:
                h["sort"] = [h["_source"]["updated_at"], h["_id"]]
            if search_after is not None:
                hits = [h for h in hits if tuple(h["sort"]) < tuple(search_after)]
        else:
            hits.sort(key=lambda h: h["_score"], reverse=True)
        return {"hits": {"total": {"value": len(hits)}, "hits": hits[:size]}}

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / norm if norm else 0.0

    @staticmethod
    def _passes_filter(doc: dict, filter_clause: dict | None) -> bool:
        if not filter_clause:
            return True
        clauses = filter_clause.get("bool", {}).get("filter", [])
        for clause in clauses:
            if "term" in clause:
                (field, value), = clause["term"].items()
                if doc.get(field) != value:
                    return False
            if "terms" in clause:
                (field, values), = clause["terms"].items()
                if doc.get(field) not in values:
                    return False
        return True


def make_store(flavor: str = "elasticsearch", client: FakeSearchClient | None = None, **kwargs):
    from agent_memory.elasticsearch_store import ElasticsearchMemoryStore

    kwargs.setdefault("client", client or FakeSearchClient())
    kwargs.setdefault("embedder", fake_embedder)
    kwargs.setdefault("flavor", flavor)
    return ElasticsearchMemoryStore(**kwargs)


@pytest.mark.parametrize("flavor", ["elasticsearch", "opensearch"])
def test_mapping_created_per_flavor(flavor: str):
    client = FakeSearchClient()
    make_store(flavor, client)
    created = str(client.created_with)
    if flavor == "elasticsearch":
        assert "dense_vector" in created
        assert f"'dims': {DIM}" in created
        assert "cosine" in created
    else:
        assert "knn_vector" in created
        assert f"'dimension': {DIM}" in created
        assert "cosinesimil" in created
        assert "hnsw" in created


@pytest.mark.parametrize("flavor", ["elasticsearch", "opensearch"])
def test_crud_and_vector_search(flavor: str):
    from agent_memory.models import MemoryEntry, MemoryScope

    store = make_store(flavor)
    entry = MemoryEntry(query="python async programming", response="asyncio",
                        tags=["py"], metadata={"k": 1}, source="user")
    store.store(entry)
    store.store(MemoryEntry(query="baking bread flour yeast", response="oven"))
    store.store(MemoryEntry(query="python async frameworks", response="fastapi",
                            scope=MemoryScope.GLOBAL))
    assert store.count == 3

    fetched = store.get(entry.id)
    assert fetched is not None
    assert fetched.tags == ["py"] and fetched.metadata == {"k": 1}
    assert fetched.source == "user"

    results = store.search("python async programming", top_k=5)
    assert results[0][0].query == "python async programming"
    assert 0.0 < results[0][1] <= 1.0

    scoped = store.search("python async", top_k=5, scopes=[MemoryScope.GLOBAL])
    assert scoped and all(e.scope == MemoryScope.GLOBAL for e, _ in scoped)

    assert store.delete(entry.id) is True
    assert store.get(entry.id) is None
    assert store.delete(entry.id) is False


@pytest.mark.parametrize("flavor", ["elasticsearch", "opensearch"])
def test_keyword_search_native(flavor: str):
    from agent_memory.models import MemoryEntry

    store = make_store(flavor)
    store.store(MemoryEntry(query="machine learning algorithms", response="gradient"))
    store.store(MemoryEntry(query="cooking pasta recipes", response="boil"))
    results = store.keyword_search("machine learning")
    assert results and "machine" in results[0][0].query
    assert store.keyword_search("zzzqqq") == []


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

    assert [e.query for e in store.list_all()] == ["current topic"]
    hits = store.search("topic", top_k=10)
    assert [e.query for e, _ in hits] == ["current topic"]
    hits_all = store.search("topic", top_k=10, include_archived=True,
                            include_expired=True, include_superseded=True)
    assert len(hits_all) == 4


def test_dimension_mismatch_on_existing_index_fails_loudly():
    client = FakeSearchClient(
        existing_embedding_mapping={"type": "dense_vector", "dims": 384}
    )
    with pytest.raises(ValueError, match="dimension"):
        make_store("elasticsearch", client)


def test_ping_failure_fails_loudly():
    from agent_memory.exceptions import BackendConnectionError

    with pytest.raises(BackendConnectionError):
        make_store(client=FakeSearchClient(ping_ok=False))


def test_missing_embedder_fails_loudly(monkeypatch):
    import agent_memory.elasticsearch_store as es_store

    monkeypatch.setattr(es_store, "get_default_embedder", lambda: None)
    with pytest.raises(ImportError, match="semantic"):
        es_store.ElasticsearchMemoryStore(client=FakeSearchClient())


def test_invalid_flavor_fails_loudly():
    with pytest.raises(ValueError, match="flavor"):
        make_store(flavor="solr")


def test_manager_backend_wiring():
    from agent_memory import Memory

    memory = Memory(
        backend="elasticsearch",
        client=FakeSearchClient(),
        flavor="elasticsearch",
        embedder=fake_embedder,
    )
    memory.remember("the deploy key rotates monthly", "rotate it monthly")
    decision = memory.resolve("the deploy key rotates monthly")
    assert decision.memory is not None


def test_dimension_mismatch_via_alias_fails_loudly():
    # get_mapping(alias) is keyed by the concrete index name, not the alias.
    client = FakeSearchClient(
        existing_embedding_mapping={"type": "dense_vector", "dims": 384},
        mapping_index_name="memories-000002",
    )
    with pytest.raises(ValueError, match="dimension"):
        make_store("elasticsearch", client, index_name="memories")


def test_list_all_pages_beyond_page_size_stats_and_cleanup(monkeypatch):
    from agent_memory.elasticsearch_store import ElasticsearchMemoryStore
    from agent_memory.models import MemoryEntry

    monkeypatch.setattr(ElasticsearchMemoryStore, "_LIST_PAGE_SIZE", 2)
    store = make_store()
    past = datetime(2000, 1, 1, tzinfo=timezone.utc)
    oldest = MemoryEntry(query="oldest expired", response="r", expires_at=past)
    oldest.updated_at = past
    store.store(oldest)
    for i in range(4):
        entry = MemoryEntry(query=f"topic {i}", response="r")
        entry.updated_at = past + timedelta(days=i + 1)
        store.store(entry)

    assert len(store.list_all(limit=100, include_expired=True)) == 5
    assert store.stats()["total"] == 5
    result = store.cleanup_expired(delete=True)
    assert result["deleted"] == 1
    assert store.get(oldest.id) is None
    assert store.stats()["total"] == 4
