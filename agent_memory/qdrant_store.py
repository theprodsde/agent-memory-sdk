"""Qdrant-backed memory store (#18).

Requires: pip install agent-memory-sdk[qdrant]
plus an embedder: pip install agent-memory-sdk[semantic] (or pass ``embedder=``).

Design: docs/qdrant-backend.md. In short: one Qdrant collection, cosine
HNSW vectors, the full ``MemoryEntry`` serialised into the point payload,
scope/archived/type as payload filters, expiry/supersession filtered in
Python (they depend on wall-clock time, so they cannot be baked into a
stored payload flag). There is deliberately no silent fallback: a missing
client library, a missing embedder, or an existing collection whose vector
dimension disagrees with the embedder all raise at construction time.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any

from agent_memory.embeddings import embedding_dimension, get_default_embedder
from agent_memory.models import MemoryEntry, MemoryScope, MemoryState, MemoryType
from agent_memory.store import MemoryStore, bm25_scores

log = logging.getLogger(__name__)

# Qdrant point ids must be unsigned ints or UUIDs; entry ids are arbitrary
# strings, so the point id is a deterministic UUIDv5 of the entry id and
# the original id travels in the payload.
_POINT_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def _point_id(memory_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, memory_id))


class QdrantMemoryStore(MemoryStore):
    """Qdrant-backed persistent memory store with native vector search.

    Parameters
    ----------
    url:
        Qdrant server URL (e.g. ``http://localhost:6333`` or a Qdrant Cloud
        endpoint). Ignored when ``client`` is given.
    api_key:
        API key for Qdrant Cloud / secured deployments.
    location:
        Local-mode location passed to ``QdrantClient`` (``":memory:"`` or a
        directory path). Ignored when ``client`` or ``url`` is given.
    collection_name:
        Collection to create/reuse. An existing collection is validated
        against the embedder dimension and cosine distance; a mismatch
        raises instead of silently recreating (which would drop data).
    embedder:
        Callable mapping texts to vectors. Defaults to the ``semantic``
        extra's embedder; construction raises if neither is available —
        a vector store without vectors must not pretend to search.
    client:
        Pre-built ``qdrant_client.QdrantClient`` (tests, custom transport).
    hnsw_m / hnsw_ef_construct:
        HNSW graph parameters used when the collection is created.
    search_ef:
        Optional ``hnsw_ef`` search parameter (recall/latency trade-off).
    """

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        location: str | None = None,
        collection_name: str = "agent_memories",
        embedder: Any | None = None,
        client: Any | None = None,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
        search_ef: int | None = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError:
            raise ImportError(
                "Qdrant backend requires qdrant-client. "
                "Install with: pip install agent-memory-sdk[qdrant]"
            ) from None
        self._models = models

        resolved = embedder or get_default_embedder()
        if resolved is None:
            raise ImportError(
                "Qdrant backend requires an embedding model. Pass embedder= or "
                "install with: pip install agent-memory-sdk[semantic]"
            )
        self._embedder = resolved
        self._vec_dim = embedding_dimension(resolved)
        self._collection = collection_name
        self._search_ef = search_ef

        if client is not None:
            self._client = client
        elif url:
            self._client = QdrantClient(url=url, api_key=api_key)
        elif location:
            self._client = QdrantClient(location=location)
        else:
            self._client = QdrantClient(url="http://localhost:6333", api_key=api_key)

        self._ensure_collection(hnsw_m=hnsw_m, hnsw_ef_construct=hnsw_ef_construct)

    # -- collection setup ---------------------------------------------------

    def _ensure_collection(self, *, hnsw_m: int, hnsw_ef_construct: int) -> None:
        models = self._models
        if self._client.collection_exists(self._collection):
            info = self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            # Named-vector collections report a dict; this store owns a
            # single unnamed vector, anything else is a config error.
            size = getattr(vectors, "size", None)
            distance = getattr(vectors, "distance", None)
            if size != self._vec_dim:
                raise ValueError(
                    f"Qdrant collection {self._collection!r} has vector dimension "
                    f"{size!r}, embedder produces dimension {self._vec_dim}. "
                    "Use a different collection_name or the original embedder; "
                    "refusing to recreate the collection and drop its data."
                )
            if distance != models.Distance.COSINE:
                raise ValueError(
                    f"Qdrant collection {self._collection!r} uses distance "
                    f"{distance!r}, this store requires cosine similarity."
                )
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._vec_dim,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=hnsw_ef_construct),
            ),
        )
        # Payload indexes make scope/archived/type filters index-backed
        # instead of full scans on a real server.
        for field, schema in (
            ("scope", models.PayloadSchemaType.KEYWORD),
            ("type", models.PayloadSchemaType.KEYWORD),
            ("archived", models.PayloadSchemaType.BOOL),
        ):
            self._client.create_payload_index(
                collection_name=self._collection,
                field_name=field,
                field_schema=schema,
            )
        log.info(
            "Created Qdrant collection %s (dim=%d, hnsw_m=%d, ef_construct=%d)",
            self._collection, self._vec_dim, hnsw_m, hnsw_ef_construct,
        )

    # -- helpers --------------------------------------------------------------

    def _embed(self, text: str) -> list[float]:
        vector = [float(v) for v in self._embedder([text])[0]]
        if len(vector) != self._vec_dim:
            raise ValueError(
                f"Embedder returned dimension {len(vector)}, "
                f"collection dimension is {self._vec_dim}"
            )
        return vector

    def _filter(
        self,
        *,
        scopes: list[MemoryScope] | None,
        include_archived: bool,
        memory_type: MemoryType | None = None,
    ) -> Any | None:
        models = self._models
        must: list[Any] = []
        if not include_archived:
            must.append(
                models.FieldCondition(key="archived", match=models.MatchValue(value=False))
            )
        if scopes:
            must.append(
                models.FieldCondition(
                    key="scope",
                    match=models.MatchAny(any=[s.value for s in scopes]),
                )
            )
        if memory_type is not None:
            must.append(
                models.FieldCondition(
                    key="type", match=models.MatchValue(value=memory_type.value)
                )
            )
        return models.Filter(must=must) if must else None

    @staticmethod
    def _visible(
        entry: MemoryEntry, *, include_expired: bool, include_superseded: bool
    ) -> bool:
        # Expiry/supersession are wall-clock dependent, so they are checked
        # here rather than encoded in the payload filter.
        if entry.is_expired and not include_expired:
            return False
        if not entry.is_current and not include_superseded:
            return False
        return True

    # -- MemoryStore interface ------------------------------------------------

    @property
    def count(self) -> int:
        return int(self._client.count(self._collection, exact=True).count)

    def store(self, entry: MemoryEntry) -> MemoryEntry:
        entry.refresh_state()
        vector = self._embed(f"{entry.query}\n{entry.content}")
        self._client.upsert(
            collection_name=self._collection,
            points=[
                self._models.PointStruct(
                    id=_point_id(entry.id),
                    vector=vector,
                    payload=self._entry_to_payload(entry),
                )
            ],
            wait=True,
        )
        return entry

    def get(self, memory_id: str) -> MemoryEntry | None:
        records = self._client.retrieve(
            collection_name=self._collection,
            ids=[_point_id(memory_id)],
            with_payload=True,
        )
        if not records:
            return None
        return self._payload_to_entry(records[0].payload or {})

    def update(self, entry: MemoryEntry) -> MemoryEntry:
        return self.store(entry)

    def delete(self, memory_id: str) -> bool:
        if self.get(memory_id) is None:
            return False
        self._client.delete(
            collection_name=self._collection,
            points_selector=self._models.PointIdsList(points=[_point_id(memory_id)]),
            wait=True,
        )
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
        # Scroll the whole filtered set, then sort/slice in Python (parity
        # with the Redis store): Qdrant scroll order is unspecified, and
        # expiry/supersession filtering is wall-clock dependent.
        scroll_filter = self._filter(
            scopes=scopes, include_archived=include_archived, memory_type=memory_type
        )
        entries: list[MemoryEntry] = []
        next_offset: Any = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=scroll_filter,
                limit=256,
                offset=next_offset,
                with_payload=True,
            )
            for record in records:
                entry = self._payload_to_entry(record.payload or {})
                if self._visible(
                    entry,
                    include_expired=include_expired,
                    include_superseded=include_superseded,
                ):
                    entries.append(entry)
            if next_offset is None:
                break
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
        # Over-fetch: expired/superseded hits are dropped in Python, so a
        # bare top_k could under-fill (same trade-off as Postgres keyword
        # search). Documented in docs/qdrant-backend.md.
        params = None
        if self._search_ef is not None:
            params = self._models.SearchParams(hnsw_ef=self._search_ef)
        response = self._client.query_points(
            collection_name=self._collection,
            query=self._embed(query),
            query_filter=self._filter(scopes=scopes, include_archived=include_archived),
            limit=top_k * 3,
            with_payload=True,
            search_params=params,
        )
        results: list[tuple[MemoryEntry, float]] = []
        for point in response.points:
            entry = self._payload_to_entry(point.payload or {})
            if not self._visible(
                entry,
                include_expired=include_expired,
                include_superseded=include_superseded,
            ):
                continue
            # Cosine similarity can be negative; scores are clamped to the
            # [0, 1] range the decision layer expects.
            results.append((entry, max(0.0, min(1.0, float(point.score)))))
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
        # Qdrant has no BM25; keyword search is Python-side BM25 over the
        # filtered set, exactly like the Chroma/Redis stores. This is the
        # documented keyword path, not a fallback for vector search.
        entries = self.list_all(
            limit=10_000,
            scopes=scopes,
            include_archived=include_archived,
            include_expired=include_expired,
            include_superseded=include_superseded,
        )
        if not entries:
            return []
        documents = [f"{e.query}\n{e.content}\n{' '.join(e.tags)}" for e in entries]
        return bm25_scores(query, entries, documents, top_k)

    # -- serialisation ---------------------------------------------------------

    @staticmethod
    def _entry_to_payload(entry: MemoryEntry) -> dict[str, Any]:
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
    def _payload_to_entry(payload: dict[str, Any]) -> MemoryEntry:
        def _dt(key: str) -> datetime | None:
            raw = payload.get(key)
            return datetime.fromisoformat(raw) if raw else None

        entry = MemoryEntry(
            id=payload["id"],
            query=payload["query"],
            response=payload["response"],
            content=payload.get("content", payload["response"]),
            type=MemoryType(payload.get("type", "conversation")),
            scope=MemoryScope(payload.get("scope", "user")),
            metadata=payload.get("metadata", {}),
            tags=payload.get("tags", []),
            confidence=float(payload.get("confidence", 1.0)),
            requires_verification=bool(payload.get("requires_verification", False)),
            archived=bool(payload.get("archived", False)),
            state=MemoryState(payload.get("state", "active")),
            access_count=int(payload.get("access_count", 0)),
            created_at=datetime.fromisoformat(payload["created_at"]),
            updated_at=datetime.fromisoformat(payload["updated_at"]),
            last_accessed_at=_dt("last_accessed_at"),
            expires_at=_dt("expires_at"),
            valid_from=_dt("valid_from"),
            valid_until=_dt("valid_until"),
            supersedes=payload.get("supersedes"),
            superseded_by=payload.get("superseded_by"),
            source=payload.get("source"),
            supersede_reason=payload.get("supersede_reason"),
            actor=payload.get("actor"),
            resource=payload.get("resource"),
        )
        entry.refresh_state()
        return entry
