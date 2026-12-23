"""Elasticsearch / OpenSearch memory store (#21).

Requires one of:
    pip install agent-memory-sdk[elasticsearch]
    pip install agent-memory-sdk[opensearch]
plus an embedder (``agent-memory-sdk[semantic]`` or ``embedder=``).

Design: docs/elasticsearch-backend.md. One index, the full ``MemoryEntry``
in ``_source``, a ``dense_vector`` (Elasticsearch) / ``knn_vector``
(OpenSearch, Lucene HNSW) embedding field, native kNN for ``search()`` and
native ``multi_match`` for ``keyword_search()`` — unlike the other vector
backends, keyword search here is server-side too. The two engines share
this class; ``flavor`` selects mapping and query dialect.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from agent_memory.embeddings import embedding_dimension, get_default_embedder
from agent_memory.exceptions import BackendConnectionError
from agent_memory.models import MemoryEntry, MemoryScope, MemoryState, MemoryType
from agent_memory.store import MemoryStore, query_coverage

log = logging.getLogger(__name__)

_FLAVORS = ("elasticsearch", "opensearch")


class ElasticsearchMemoryStore(MemoryStore):
    # Page size for list_all search_after paging (below max_result_window).
    _LIST_PAGE_SIZE = 1000

    """Elasticsearch/OpenSearch-backed store with native kNN + full-text.

    Parameters
    ----------
    hosts:
        Host URL(s) passed to the client constructor (ignored with
        ``client=``). Defaults to ``http://localhost:9200``.
    index_name:
        Index to create/reuse. An existing index's embedding dimension is
        verified; a mismatch raises instead of silently reindexing.
    embedder:
        Callable mapping texts to vectors; defaults to the ``semantic``
        extra. Construction raises if neither is available.
    client:
        Pre-built ``elasticsearch.Elasticsearch`` or
        ``opensearchpy.OpenSearch`` client (auth/TLS configured by caller).
    flavor:
        ``"elasticsearch"``, ``"opensearch"``, or ``"auto"`` (detect from
        the injected client's module; Elasticsearch when creating a client
        and no flavor is given).
    refresh:
        Refresh policy for writes. ``"wait_for"`` (default) gives
        read-your-writes parity with the other stores; pass ``None`` for
        throughput at the cost of near-real-time visibility.
    num_candidates:
        Elasticsearch kNN candidate pool per shard (default
        ``max(fetch_k * 2, 100)``).
    **client_kwargs:
        Passed to the client constructor (``api_key``, ``basic_auth``, …).
    """

    def __init__(
        self,
        hosts: str | list[str] | None = None,
        index_name: str = "agent_memories",
        embedder: Any | None = None,
        client: Any | None = None,
        flavor: str = "auto",
        refresh: str | None = "wait_for",
        num_candidates: int | None = None,
        **client_kwargs: Any,
    ) -> None:
        if flavor not in (*_FLAVORS, "auto"):
            raise ValueError(
                f"flavor must be 'elasticsearch', 'opensearch' or 'auto', got {flavor!r}"
            )
        resolved = embedder or get_default_embedder()
        if resolved is None:
            raise ImportError(
                "Elasticsearch/OpenSearch backend requires an embedding model. "
                "Pass embedder= or install with: pip install agent-memory-sdk[semantic]"
            )
        self._embedder = resolved
        self._vec_dim = embedding_dimension(resolved)
        self._index = index_name
        self._refresh = refresh
        self._num_candidates = num_candidates

        if client is not None:
            self._client = client
            self._flavor = flavor if flavor != "auto" else _detect_flavor(client)
        else:
            self._flavor = flavor if flavor != "auto" else "elasticsearch"
            self._client = self._build_client(hosts, client_kwargs)

        try:
            reachable = self._client.ping()
        except Exception as exc:
            raise BackendConnectionError(self._flavor, f"ping failed: {exc}") from exc
        if not reachable:
            raise BackendConnectionError(
                self._flavor, "ping returned False; cluster unreachable or auth rejected"
            )
        self._ensure_index()

    # -- setup ------------------------------------------------------------------

    def _build_client(self, hosts: str | list[str] | None, kwargs: dict[str, Any]) -> Any:
        hosts = hosts or "http://localhost:9200"
        if self._flavor == "elasticsearch":
            try:
                from elasticsearch import Elasticsearch
            except ImportError:
                raise ImportError(
                    "Elasticsearch backend requires the elasticsearch package. "
                    "Install with: pip install agent-memory-sdk[elasticsearch]"
                ) from None
            return Elasticsearch(hosts, **kwargs)
        try:
            from opensearchpy import OpenSearch
        except ImportError:
            raise ImportError(
                "OpenSearch backend requires the opensearch-py package. "
                "Install with: pip install agent-memory-sdk[opensearch]"
            ) from None
        return OpenSearch(hosts, **kwargs)

    def _mapping(self) -> dict[str, Any]:
        if self._flavor == "elasticsearch":
            embedding: dict[str, Any] = {
                "type": "dense_vector",
                "dims": self._vec_dim,
                "index": True,
                "similarity": "cosine",
            }
        else:
            embedding = {
                "type": "knn_vector",
                "dimension": self._vec_dim,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "lucene",
                    "parameters": {"ef_construction": 100, "m": 16},
                },
            }
        properties: dict[str, Any] = {
            "embedding": embedding,
            "query": {"type": "text"},
            "content": {"type": "text"},
            "response": {"type": "text"},
            "tags": {"type": "keyword"},
            "type": {"type": "keyword"},
            "scope": {"type": "keyword"},
            "state": {"type": "keyword"},
            "archived": {"type": "boolean"},
            "requires_verification": {"type": "boolean"},
            "confidence": {"type": "float"},
            "access_count": {"type": "long"},
            # Arbitrary caller metadata: stored in _source, not indexed
            # (dynamic mapping of arbitrary keys is a mapping-explosion risk).
            "metadata": {"type": "object", "enabled": False},
            "supersedes": {"type": "keyword"},
            "superseded_by": {"type": "keyword"},
            "source": {"type": "keyword"},
            "supersede_reason": {"type": "keyword"},
            "actor": {"type": "keyword"},
            "resource": {"type": "keyword"},
        }
        for field in (
            "created_at", "updated_at", "last_accessed_at",
            "expires_at", "valid_from", "valid_until",
        ):
            properties[field] = {"type": "date"}
        return {"properties": properties}

    def _ensure_index(self) -> None:
        if self._client.indices.exists(index=self._index):
            mapping = self._client.indices.get_mapping(index=self._index)
            # Response is {concrete_index: {"mappings": {...}}}; when
            # index_name is an alias the key is the concrete index name,
            # not the alias, so check every concrete mapping returned.
            # Tolerate the bare {"mappings": ...} shape too.
            if "mappings" in mapping:
                nodes = [mapping]
            else:
                nodes = list(mapping.values())
            for node in nodes:
                embedding = (
                    node.get("mappings", {}).get("properties", {}).get("embedding", {})
                )
                existing_dim = embedding.get("dims", embedding.get("dimension"))
                if existing_dim is not None and int(existing_dim) != self._vec_dim:
                    raise ValueError(
                        f"Index {self._index!r} has embedding dimension {existing_dim}, "
                        f"embedder produces dimension {self._vec_dim}. Use a different "
                        "index_name or the original embedder; refusing to delete and "
                        "recreate the index."
                    )
            return
        if self._flavor == "elasticsearch":
            self._client.indices.create(index=self._index, mappings=self._mapping())
        else:
            self._client.indices.create(
                index=self._index,
                body={
                    "settings": {"index": {"knn": True}},
                    "mappings": self._mapping(),
                },
            )
        log.info(
            "Created %s index %s (dim=%d)", self._flavor, self._index, self._vec_dim
        )

    # -- helpers ------------------------------------------------------------------

    def _embed(self, text: str) -> list[float]:
        vector = [float(v) for v in self._embedder([text])[0]]
        if len(vector) != self._vec_dim:
            raise ValueError(
                f"Embedder returned dimension {len(vector)}, "
                f"index dimension is {self._vec_dim}"
            )
        return vector

    @staticmethod
    def _filter_clauses(
        *,
        scopes: list[MemoryScope] | None,
        include_archived: bool,
        memory_type: MemoryType | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[dict[str, Any]] = []
        if not include_archived:
            clauses.append({"term": {"archived": False}})
        if scopes:
            clauses.append({"terms": {"scope": [s.value for s in scopes]}})
        if memory_type is not None:
            clauses.append({"term": {"type": memory_type.value}})
        return clauses

    @staticmethod
    def _visible(entry: MemoryEntry, *, include_expired: bool, include_superseded: bool) -> bool:
        if entry.is_expired and not include_expired:
            return False
        if not entry.is_current and not include_superseded:
            return False
        return True

    def _search_raw(self, **kwargs: Any) -> list[dict[str, Any]]:
        if self._flavor == "elasticsearch":
            response = self._client.search(index=self._index, **kwargs)
        else:
            response = self._client.search(index=self._index, body=kwargs)
        return list(response["hits"]["hits"])

    # -- MemoryStore interface ----------------------------------------------------

    @property
    def count(self) -> int:
        return int(self._client.count(index=self._index)["count"])

    def store(self, entry: MemoryEntry) -> MemoryEntry:
        entry.refresh_state()
        document = self._entry_to_document(entry)
        document["embedding"] = self._embed(f"{entry.query}\n{entry.content}")
        write_kwargs: dict[str, Any] = {}
        if self._refresh is not None:
            write_kwargs["refresh"] = self._refresh
        if self._flavor == "elasticsearch":
            self._client.index(
                index=self._index, id=entry.id, document=document, **write_kwargs
            )
        else:
            self._client.index(
                index=self._index, id=entry.id, body=document, **write_kwargs
            )
        return entry

    def get(self, memory_id: str) -> MemoryEntry | None:
        try:
            response = self._client.get(index=self._index, id=memory_id)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404 or type(exc).__name__ == "NotFoundError":
                return None
            raise
        return self._document_to_entry(response["_source"])

    def update(self, entry: MemoryEntry) -> MemoryEntry:
        return self.store(entry)

    def delete(self, memory_id: str) -> bool:
        if self.get(memory_id) is None:
            return False
        write_kwargs: dict[str, Any] = {}
        if self._refresh is not None:
            write_kwargs["refresh"] = self._refresh
        self._client.delete(index=self._index, id=memory_id, **write_kwargs)
        return True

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
        clauses = self._filter_clauses(
            scopes=scopes, include_archived=include_archived, memory_type=memory_type
        )
        query: dict[str, Any] = (
            {"bool": {"filter": clauses}} if clauses else {"match_all": {}}
        )
        # Page with search_after (updated_at desc, id tiebreaker) so
        # there is no 10,000-hit truncation: stats()/cleanup_expired()
        # call list_all(limit=1_000_000) and must see every entry,
        # including the least recently updated expired ones. Expiry/
        # supersession filtering is Python-side (wall-clock dependent),
        # so keep paging until offset+limit visible entries collected
        # or the index is exhausted.
        entries: list[MemoryEntry] = []
        search_after: list[Any] | None = None
        while len(entries) < offset + limit:
            kwargs: dict[str, Any] = {
                "query": query,
                "size": self._LIST_PAGE_SIZE,
                "sort": [
                    {"updated_at": {"order": "desc"}},
                    {"id": {"order": "desc"}},
                ],
            }
            if search_after is not None:
                kwargs["search_after"] = search_after
            hits = self._search_raw(**kwargs)
            if not hits:
                break
            for hit in hits:
                entry = self._document_to_entry(hit["_source"])
                if self._visible(
                    entry,
                    include_expired=include_expired,
                    include_superseded=include_superseded,
                ):
                    entries.append(entry)
            if len(hits) < self._LIST_PAGE_SIZE:
                break
            search_after = list(hits[-1]["sort"])
        entries.sort(key=lambda e: e.updated_at, reverse=True)
        return entries[offset : offset + limit]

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
        if top_k <= 0 or self.count == 0:
            return []
        fetch_k = top_k * 3  # over-fetch for Python-side expiry filtering
        clauses = self._filter_clauses(scopes=scopes, include_archived=include_archived)
        vector = self._embed(query)
        if self._flavor == "elasticsearch":
            knn: dict[str, Any] = {
                "field": "embedding",
                "query_vector": vector,
                "k": fetch_k,
                "num_candidates": self._num_candidates or max(fetch_k * 2, 100),
            }
            if clauses:
                knn["filter"] = {"bool": {"filter": clauses}}
            hits = self._search_raw(knn=knn, size=fetch_k)
        else:
            knn_spec: dict[str, Any] = {"vector": vector, "k": fetch_k}
            if clauses:
                knn_spec["filter"] = {"bool": {"filter": clauses}}
            hits = self._search_raw(
                query={"knn": {"embedding": knn_spec}}, size=fetch_k
            )

        results: list[tuple[MemoryEntry, float]] = []
        for hit in hits:
            entry = self._document_to_entry(hit["_source"])
            if not self._visible(
                entry,
                include_expired=include_expired,
                include_superseded=include_superseded,
            ):
                continue
            # Both engines report cosine _score as (1 + cos) / 2 with the
            # mapping this store creates (ES dense_vector cosine; OpenSearch
            # Lucene cosinesimil). Convert back to cosine similarity.
            similarity = max(0.0, min(1.0, 2.0 * float(hit["_score"]) - 1.0))
            results.append((entry, similarity))
            if len(results) >= top_k:
                break
        return results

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
        if not query.strip():
            return []
        clauses = self._filter_clauses(scopes=scopes, include_archived=include_archived)
        bool_query: dict[str, Any] = {
            "must": [{
                "multi_match": {
                    "query": query,
                    "fields": ["query^2", "content", "tags"],
                }
            }],
        }
        if clauses:
            bool_query["filter"] = clauses
        hits = self._search_raw(query={"bool": bool_query}, size=top_k * 3)
        if not hits:
            return []
        max_score = max(float(hit["_score"]) for hit in hits) or 1.0
        results: list[tuple[MemoryEntry, float]] = []
        for hit in hits:
            entry = self._document_to_entry(hit["_source"])
            if not self._visible(
                entry,
                include_expired=include_expired,
                include_superseded=include_superseded,
            ):
                continue
            # Normalise like the Postgres tsvector path: relative rank
            # scaled by query-term coverage, so weak overlaps stay low.
            coverage = query_coverage(query, f"{entry.query}\n{entry.content}")
            score = (float(hit["_score"]) / max_score) * (0.5 + 0.5 * coverage)
            if score > 0:
                results.append((entry, score))
        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_k]

    # -- serialisation -------------------------------------------------------------

    @staticmethod
    def _entry_to_document(entry: MemoryEntry) -> dict[str, Any]:
        return {
            "id": entry.id,
            "query": entry.query,
            "response": entry.response,
            "content": entry.content,
            "type": entry.type.value,
            "scope": entry.scope.value,
            "metadata": entry.metadata,
            "tags": entry.tags,
            "confidence": entry.confidence,
            "requires_verification": entry.requires_verification,
            "archived": entry.archived,
            "state": entry.state.value,
            "access_count": entry.access_count,
            "created_at": entry.created_at.isoformat(),
            "updated_at": entry.updated_at.isoformat(),
            "last_accessed_at": (
                entry.last_accessed_at.isoformat() if entry.last_accessed_at else None
            ),
            "expires_at": entry.expires_at.isoformat() if entry.expires_at else None,
            "valid_from": entry.valid_from.isoformat() if entry.valid_from else None,
            "valid_until": entry.valid_until.isoformat() if entry.valid_until else None,
            "supersedes": entry.supersedes,
            "superseded_by": entry.superseded_by,
            "source": entry.source,
            "supersede_reason": entry.supersede_reason,
            "actor": entry.actor,
            "resource": entry.resource,
        }

    @staticmethod
    def _document_to_entry(document: dict[str, Any]) -> MemoryEntry:
        def _dt(key: str) -> datetime | None:
            raw = document.get(key)
            return datetime.fromisoformat(raw) if raw else None

        entry = MemoryEntry(
            id=document["id"],
            query=document["query"],
            response=document["response"],
            content=document.get("content", document["response"]),
            type=MemoryType(document.get("type", "conversation")),
            scope=MemoryScope(document.get("scope", "user")),
            metadata=document.get("metadata", {}),
            tags=document.get("tags", []),
            confidence=float(document.get("confidence", 1.0)),
            requires_verification=bool(document.get("requires_verification", False)),
            archived=bool(document.get("archived", False)),
            state=MemoryState(document.get("state", "active")),
            access_count=int(document.get("access_count", 0)),
            created_at=datetime.fromisoformat(document["created_at"]),
            updated_at=datetime.fromisoformat(document["updated_at"]),
            last_accessed_at=_dt("last_accessed_at"),
            expires_at=_dt("expires_at"),
            valid_from=_dt("valid_from"),
            valid_until=_dt("valid_until"),
            supersedes=document.get("supersedes"),
            superseded_by=document.get("superseded_by"),
            source=document.get("source"),
            supersede_reason=document.get("supersede_reason"),
            actor=document.get("actor"),
            resource=document.get("resource"),
        )
        entry.refresh_state()
        return entry


class OpenSearchMemoryStore(ElasticsearchMemoryStore):
    """OpenSearch-flavoured alias: same store, ``flavor="opensearch"``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("flavor", "opensearch")
        super().__init__(*args, **kwargs)


def _detect_flavor(client: Any) -> str:
    module = type(client).__module__
    if module.startswith("opensearchpy"):
        return "opensearch"
    return "elasticsearch"
