"""Redis VSS (RediSearch vector search) memory store (#20).

Requires: pip install agent-memory-sdk[redis-vss] and a Redis with the
RediSearch module (Redis Stack / Redis 8+), plus an embedder
(``agent-memory-sdk[semantic]`` or ``embedder=``).

Design: docs/redis-vss-backend.md. This subclasses ``RedisMemoryStore`` —
the JSON entry / id index / scope sets are unchanged — and adds one hash
per entry under ``{prefix}:vss:{id}`` holding the float32 embedding plus
``scope``/``archived`` TAG fields, indexed by an HNSW vector index.
``search()`` is a native KNN query; it never falls back to the parent
class's Python BM25 (that remains the explicit ``keyword_search`` path).
"""

from __future__ import annotations

import logging
import struct
from typing import Any

from agent_memory.embeddings import embedding_dimension, get_default_embedder
from agent_memory.exceptions import BackendConnectionError, RetrievalError
from agent_memory.models import MemoryEntry, MemoryScope
from agent_memory.redis_store import RedisMemoryStore

log = logging.getLogger(__name__)


class RedisVSSMemoryStore(RedisMemoryStore):
    """Redis-backed store with native RediSearch KNN vector search.

    Parameters mirror ``RedisMemoryStore`` plus:

    embedder:
        Callable mapping texts to vectors. Defaults to the ``semantic``
        extra's embedder; construction raises if neither is available.
    index_name:
        RediSearch index name (default ``"{key_prefix}_idx"``). An
        existing index is reused after verifying its vector dimension.
    hnsw_m / hnsw_ef_construction / hnsw_ef_runtime:
        HNSW parameters set at index creation (Redis defaults:
        16 / 200 / 10).
    """

    def __init__(
        self,
        *args: Any,
        embedder: Any | None = None,
        index_name: str | None = None,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        hnsw_ef_runtime: int = 10,
        **kwargs: Any,
    ) -> None:
        resolved = embedder or get_default_embedder()
        if resolved is None:
            raise ImportError(
                "Redis VSS backend requires an embedding model. Pass embedder= "
                "or install with: pip install agent-memory-sdk[semantic]"
            )
        self._embedder = resolved
        self._vec_dim = embedding_dimension(resolved)

        super().__init__(*args, **kwargs)
        self._index = index_name or f"{self._prefix}_idx"
        self._ensure_index(
            hnsw_m=hnsw_m,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef_runtime=hnsw_ef_runtime,
        )

    # -- index setup ----------------------------------------------------------

    def _vss_key(self, memory_id: str) -> str:
        return f"{self._prefix}:vss:{memory_id}"

    def _ensure_index(
        self, *, hnsw_m: int, hnsw_ef_construction: int, hnsw_ef_runtime: int
    ) -> None:
        try:
            self._client.execute_command(
                "FT.CREATE", self._index,
                "ON", "HASH",
                "PREFIX", "1", f"{self._prefix}:vss:",
                "SCHEMA",
                "embedding", "VECTOR", "HNSW", "12",
                "TYPE", "FLOAT32",
                "DIM", str(self._vec_dim),
                "DISTANCE_METRIC", "COSINE",
                "M", str(hnsw_m),
                "EF_CONSTRUCTION", str(hnsw_ef_construction),
                "EF_RUNTIME", str(hnsw_ef_runtime),
                "scope", "TAG",
                "archived", "TAG",
            )
        except Exception as exc:
            if "already exists" in str(exc).lower():
                self._verify_index_dimension()
                return
            # Most likely: plain Redis without the RediSearch module.
            # Fail loudly — silently degrading to BM25 is exactly the
            # behaviour this backend exists to replace.
            raise BackendConnectionError(
                "redis-vss",
                f"FT.CREATE failed ({exc}). Redis VSS requires the "
                "RediSearch module (Redis Stack or Redis 8+); for plain "
                "Redis use backend='redis' (keyword search only).",
            ) from exc
        log.info(
            "Created RediSearch index %s (dim=%d, hnsw_m=%d, ef_construction=%d)",
            self._index, self._vec_dim, hnsw_m, hnsw_ef_construction,
        )

    def _verify_index_dimension(self) -> None:
        info = self._client.execute_command("FT.INFO", self._index)
        existing_dim = _extract_index_dim(info)
        if existing_dim is not None and existing_dim != self._vec_dim:
            raise ValueError(
                f"RediSearch index {self._index!r} has vector dimension "
                f"{existing_dim}, embedder produces dimension {self._vec_dim}. "
                "Use a different index_name/key_prefix or the original "
                "embedder; refusing to drop the existing index."
            )

    # -- helpers ----------------------------------------------------------------

    def _embed_bytes(self, text: str) -> bytes:
        vector = [float(v) for v in self._embedder([text])[0]]
        if len(vector) != self._vec_dim:
            raise ValueError(
                f"Embedder returned dimension {len(vector)}, "
                f"index dimension is {self._vec_dim}"
            )
        return struct.pack(f"<{len(vector)}f", *vector)

    # -- MemoryStore interface ----------------------------------------------------

    def store(self, entry: MemoryEntry) -> MemoryEntry:
        # Embed first: a dimension error must not leave a half-written
        # entry (JSON present, vector missing) behind.
        embedding = self._embed_bytes(f"{entry.query}\n{entry.content}")
        super().store(entry)
        self._client.hset(
            self._vss_key(entry.id),
            mapping={
                "embedding": embedding,
                "scope": entry.scope.value,
                "archived": "1" if entry.archived else "0",
                "entry_id": entry.id,
            },
        )
        return entry

    def delete(self, memory_id: str) -> bool:
        deleted = super().delete(memory_id)
        if deleted:
            self._client.delete(self._vss_key(memory_id))
        return deleted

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

        filters: list[str] = []
        if scopes:
            # Scope values are enum members, so no TAG escaping is needed.
            filters.append("@scope:{" + "|".join(s.value for s in scopes) + "}")
        if not include_archived:
            filters.append("-@archived:{1}")
        prefilter = " ".join(filters) if filters else "*"
        # Over-fetch: expired/superseded hits are dropped in Python
        # (wall-clock dependent, cannot be TAG filters).
        fetch_k = top_k * 3
        knn_query = (
            f"({prefilter})=>[KNN {fetch_k} @embedding $vec AS score]"
        )
        try:
            reply = self._client.execute_command(
                "FT.SEARCH", self._index, knn_query,
                "PARAMS", "2", "vec", self._embed_bytes(query),
                "SORTBY", "score", "ASC",
                "RETURN", "2", "entry_id", "score",
                "LIMIT", "0", str(fetch_k),
                "DIALECT", "2",
            )
        except Exception as exc:
            raise RetrievalError(
                f"Redis VSS search failed: {exc}", query=query
            ) from exc

        results: list[tuple[MemoryEntry, float]] = []
        for entry_id, distance in _parse_knn_reply(reply):
            entry = self.get(entry_id)
            if entry is None:
                # Vector hash without its JSON entry (partial delete);
                # skip rather than fabricate an entry.
                log.warning("VSS hit %s has no stored entry; skipping", entry_id)
                continue
            if entry.is_expired and not include_expired:
                continue
            if not entry.is_current and not include_superseded:
                continue
            # Redis COSINE score is a distance: 1 - cosine similarity.
            similarity = max(0.0, min(1.0, 1.0 - distance))
            results.append((entry, similarity))
            if len(results) >= top_k:
                break
        return results


def _parse_knn_reply(reply: Any) -> list[tuple[str, float]]:
    """Parse an FT.SEARCH reply into (entry_id, distance) pairs.

    Shape (decode_responses=True): ``[total, key, [field, value, ...], …]``.
    """
    pairs: list[tuple[str, float]] = []
    if not reply or len(reply) < 3:
        return pairs
    for i in range(1, len(reply) - 1, 2):
        fields = reply[i + 1] or []
        field_map = {
            str(fields[j]): fields[j + 1] for j in range(0, len(fields) - 1, 2)
        }
        entry_id = field_map.get("entry_id")
        if entry_id is None:
            continue
        pairs.append((str(entry_id), float(field_map.get("score", 1.0))))
    return pairs


def _extract_index_dim(info: Any) -> int | None:
    """Find the vector ``dim`` in an FT.INFO reply (nested lists)."""
    flat: list[Any] = []

    def _flatten(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                _flatten(item)
        else:
            flat.append(node)

    _flatten(info)
    for i, item in enumerate(flat[:-1]):
        if str(item).lower() == "dim":
            try:
                return int(flat[i + 1])
            except (TypeError, ValueError):
                return None
    return None
