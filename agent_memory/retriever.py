from __future__ import annotations

import asyncio
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent_memory.clock import Clock, as_utc, system_clock
from agent_memory.exceptions import RetrievalError
from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryEntry, MemoryScope, RetrievalResult
from agent_memory.observability import query_fingerprint
from agent_memory.policy import DecisionPolicy, DefaultPolicy
from agent_memory.store import MemoryStore
from agent_memory.ttl import is_expired

log = get_logger(__name__)


def _after(moment: datetime, reference: datetime) -> bool:
    """moment > reference, reading naive datetimes as UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment > reference

#: A ranked candidate list as the stores return it.
HitList = list[tuple[MemoryEntry, float]]


# Module-level bucket class for RRF fusion — defined here so Python doesn't
# recreate the class on every fuse() call (each class creation costs ~350µs).
@dataclass
class _RRFBucket:
    entry: MemoryEntry
    semantic: float = 0.0
    keyword: float = 0.0
    rrf: float = 0.0


# ---------------------------------------------------------------------------
# Fusion strategy interface — Open/Closed principle
# ---------------------------------------------------------------------------

_FusedTriple = tuple[MemoryEntry, float, float]   # entry, semantic, keyword


class FusionStrategy(ABC):
    """Abstract strategy for fusing vector and keyword retrieval lists.

    Implement this to swap in a different fusion algorithm (CombSUM,
    weighted linear, learned reranker, …) without touching MemoryRetriever.
    """

    @abstractmethod
    def fuse(
        self,
        vector_hits: list[tuple[MemoryEntry, float]],
        keyword_hits: list[tuple[MemoryEntry, float]],
    ) -> list[_FusedTriple]:
        """Return entries sorted by combined score descending."""


class RRFFusionStrategy(FusionStrategy):
    """Reciprocal Rank Fusion — the default.

    RRF score = Σ 1/(k + rank_i) for each list i.
    Outperforms simple score combination on most retrieval benchmarks.
    k=60 is the empirically strong default from the original RRF paper.
    """

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(
        self,
        vector_hits: list[tuple[MemoryEntry, float]],
        keyword_hits: list[tuple[MemoryEntry, float]],
    ) -> list[_FusedTriple]:
        buckets: dict[str, _RRFBucket] = {}
        k = self.k

        for rank, (entry, score) in enumerate(vector_hits, start=1):
            b = buckets.setdefault(entry.id, _RRFBucket(entry=entry))
            b.semantic = max(b.semantic, score)
            b.rrf += 1.0 / (k + rank)

        for rank, (entry, score) in enumerate(keyword_hits, start=1):
            b = buckets.setdefault(entry.id, _RRFBucket(entry=entry))
            b.keyword = max(b.keyword, score)
            b.rrf += 1.0 / (k + rank)

        fused = sorted(buckets.values(), key=lambda b: b.rrf, reverse=True)
        return [(b.entry, b.semantic, b.keyword) for b in fused]


class LinearFusionStrategy(FusionStrategy):
    """Weighted linear combination of normalised scores.

    Simpler than RRF but easier to tune when semantic and keyword
    channels have very different score distributions.
    """

    def __init__(
        self, semantic_weight: float = 0.6, keyword_weight: float = 0.4
    ) -> None:
        self._sw = semantic_weight
        self._kw = keyword_weight

    def fuse(
        self,
        vector_hits: list[tuple[MemoryEntry, float]],
        keyword_hits: list[tuple[MemoryEntry, float]],
    ) -> list[_FusedTriple]:
        scores: dict[str, list[float]] = {}   # id → [semantic, keyword]
        entries: dict[str, MemoryEntry] = {}

        for entry, score in vector_hits:
            scores.setdefault(entry.id, [0.0, 0.0])[0] = max(scores.get(entry.id, [0.0, 0.0])[0], score)
            entries[entry.id] = entry

        for entry, score in keyword_hits:
            scores.setdefault(entry.id, [0.0, 0.0])[1] = max(scores.get(entry.id, [0.0, 0.0])[1], score)
            entries[entry.id] = entry

        combined = [
            (entries[eid], s[0], s[1], self._sw * s[0] + self._kw * s[1])
            for eid, s in scores.items()
        ]
        combined.sort(key=lambda x: x[3], reverse=True)
        return [(e, sem, kw) for e, sem, kw, _ in combined]


class _LRUCache:
    """Simple fixed-size LRU cache with TTL for retrieval results.

    Used to avoid redundant SQLite queries when the same query string is
    resolved multiple times within a short window (e.g. concurrent agents,
    test loops).  Uses an ``OrderedDict`` for O(1) move-to-end.
    """

    def __init__(self, maxsize: int = 256, ttl_seconds: float = 5.0) -> None:
        from collections import OrderedDict
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._maxsize = maxsize
        self._ttl = ttl_seconds
        # Concurrent aretrieve() calls (and mixed sync/async use) share one
        # cache; OrderedDict mutation is not atomic, so guard every access.
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key not in self._cache:
                return None
            ts, value = self._cache[key]
            if time.monotonic() - ts > self._ttl:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (time.monotonic(), value)
            if len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()


@dataclass(frozen=True)
class LifecycleEvidence:
    """A relevant memory that is no longer eligible, and why.

    Carries identity and lifecycle state only for explanation; callers
    must not surface ``entry.response`` — the value is stale by
    definition (#95).
    """

    entry: MemoryEntry
    kind: str  # "expired" | "superseded"
    score: float


class MemoryRetriever:
    """Hybrid retrieval: BM25 keyword search + vector search + policy rerank.

    Results for identical queries within a short window (default 5 s) are
    served from an in-process LRU cache to avoid redundant SQLite round-trips.
    Call ``invalidate_cache()`` whenever memories are written to ensure
    subsequent resolves see fresh results.
    """

    def __init__(
        self,
        store: MemoryStore,
        policy: DecisionPolicy | None = None,
        *,
        fusion: FusionStrategy | None = None,
        cache_size: int = 256,
        cache_ttl: float = 5.0,
        clock: Clock | None = None,
    ) -> None:
        self._store = store
        self._policy = policy or DefaultPolicy()
        self._fusion: FusionStrategy = fusion or RRFFusionStrategy()
        self._cache = _LRUCache(maxsize=cache_size, ttl_seconds=cache_ttl)
        # One clock for every temporal decision on the read path, so an
        # injected timeline (tests, replay, benchmark) is honoured by
        # eligibility, expiry, and recency alike.
        self._clock: Clock = clock or system_clock

    @property
    def policy(self) -> DecisionPolicy:
        return self._policy

    @property
    def _has_semantic_search(self) -> bool:
        """True only when the store can return genuinely different semantic hits."""
        return bool(getattr(self._store, "semantic_search_enabled", False))

    def is_store_empty(self) -> bool:
        """Confirm that the whole store is empty, for decision diagnostics."""
        try:
            return self._store.count == 0
        except Exception:
            # A diagnostic lookup must not turn a successful retrieval miss
            # into a failed resolve. If uncertain, report only the miss.
            log.warning("Could not check whether the memory store is empty", exc_info=True)
            return False

    def invalidate_cache(self) -> None:
        """Clear the query result cache (call after any write operation)."""
        self._cache.invalidate()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        scopes: list[MemoryScope] | None = None,
        diversify_key: str | None = None,
        max_per_group: int = 2,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top-k memories via hybrid search.

        When *diversify_key* names a metadata field, the top-k is spread
        across groups: at most *max_per_group* entries per distinct value of
        that field (e.g. ``diversify_key="session_id"``), so one dominant
        group cannot crowd out evidence living elsewhere.  Remaining slots
        are back-filled by score if there are too few groups.

        *where* filters candidate entries **before** scoring and ranking, for
        callers that may only see part of the store (see
        :class:`~agent_memory.multiagent.MultiAgentMemory`). Filtered runs
        neither read nor write the query cache: a list narrowed for one caller
        must never be served to another.

        *as_of* reconstructs the state valid at that moment: only entries
        whose validity interval contains it are eligible, so a superseded
        value answers for its own epoch and a later update cannot leak
        into a past read. Without *as_of*, only currently-valid entries
        are eligible — superseded history never competes as current state.
        """
        steps = self._retrieve_steps(
            query, top_k=top_k, scopes=scopes, diversify_key=diversify_key,
            max_per_group=max_per_group, where=where, as_of=as_of,
        )
        try:
            limit, include_history = next(steps)
        except StopIteration as done:
            return done.value  # type: ignore[no-any-return]
        while True:
            hits = self._search_sync(
                query, limit, scopes=scopes, include_history=include_history
            )
            try:
                limit, include_history = steps.send(hits)
            except StopIteration as done:
                return done.value  # type: ignore[no-any-return]

    async def aretrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        scopes: list[MemoryScope] | None = None,
        diversify_key: str | None = None,
        max_per_group: int = 2,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> list[RetrievalResult]:
        """Async :meth:`retrieve` with concurrent BM25 + vector channels (#23).

        Both store queries run at once (worker threads; backends are sync),
        then the identical fusion/policy pipeline as the sync path runs.
        One channel failing is quarantined — the survivor stands in for
        both, as on a store without embeddings; both failing raises
        :class:`RetrievalError`. Cancelling stops waiting but cannot kill
        the worker threads; their results are discarded. See
        ``docs/async-retrieval.md``.
        """
        steps = self._retrieve_steps(
            query, top_k=top_k, scopes=scopes, diversify_key=diversify_key,
            max_per_group=max_per_group, where=where, as_of=as_of,
        )
        try:
            limit, include_history = next(steps)
        except StopIteration as done:
            return done.value  # type: ignore[no-any-return]
        while True:
            hits = await self._search_async(
                query, limit, scopes=scopes, include_history=include_history
            )
            try:
                limit, include_history = steps.send(hits)
            except StopIteration as done:
                return done.value  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Channel execution: sequential (sync) vs concurrent (async), one
    # shared failure policy.
    # ------------------------------------------------------------------

    @staticmethod
    def _store_kwargs(include_history: bool, include_archived: bool = False) -> dict[str, Any]:
        # A point-in-time read needs history rows the current-state path
        # filters out (superseded, since-expired), so it asks the store
        # for them and applies the interval filter in the pipeline.
        # Eligibility is decided against the injected clock, so the store
        # must not pre-filter by wall time first.
        kwargs: dict[str, Any] = (
            {"include_superseded": True, "include_expired": True}
            if include_history
            else {}
        )
        if include_archived:
            # Lifecycle evidence only: archived rows must never enter
            # the eligible pool, they only explain an abstention.
            kwargs["include_archived"] = True
        return kwargs

    def _search_sync(
        self,
        query: str,
        limit: int,
        *,
        scopes: list[MemoryScope] | None,
        include_history: bool,
        include_archived: bool = False,
    ) -> tuple[HitList, HitList]:
        kwargs = self._store_kwargs(include_history, include_archived)
        keyword: HitList | Exception
        try:
            keyword = self._store.keyword_search(
                query, top_k=limit, scopes=scopes, **kwargs
            )
        except Exception as exc:
            keyword = exc
        if not self._has_semantic_search:
            # Without embeddings, search() == keyword_search(); one channel.
            return self._resolve_channels(query, keyword, None)
        vector: HitList | Exception
        try:
            vector = self._store.search(query, top_k=limit, scopes=scopes, **kwargs)
        except Exception as exc:
            vector = exc
        return self._resolve_channels(query, keyword, vector)

    async def _search_async(
        self,
        query: str,
        limit: int,
        *,
        scopes: list[MemoryScope] | None,
        include_history: bool,
    ) -> tuple[HitList, HitList]:
        kwargs = self._store_kwargs(include_history)
        if not self._has_semantic_search:
            try:
                keyword = await asyncio.to_thread(
                    self._store.keyword_search,
                    query, top_k=limit, scopes=scopes, **kwargs,
                )
            except Exception as exc:
                return self._resolve_channels(query, exc, None)
            return self._resolve_channels(query, keyword, None)
        # The point of #23: BM25 and vector queries overlap instead of
        # serialising. return_exceptions lets one channel's failure be
        # quarantined without cancelling the other.
        keyword_result, vector_result = await asyncio.gather(
            asyncio.to_thread(
                self._store.keyword_search,
                query, top_k=limit, scopes=scopes, **kwargs,
            ),
            asyncio.to_thread(
                self._store.search, query, top_k=limit, scopes=scopes, **kwargs
            ),
            return_exceptions=True,
        )
        return self._resolve_channels(query, keyword_result, vector_result)

    @staticmethod
    def _resolve_channels(
        query: str,
        keyword: HitList | BaseException,
        vector: HitList | BaseException | None,
    ) -> tuple[HitList, HitList]:
        """Apply the channel failure policy shared by sync and async.

        One failed channel is quarantined: the survivor stands in for
        both lists (the same shape as a store without embeddings, where
        both lists are the keyword list), so fusion/policy scoring
        semantics are unchanged. Both failing raises RetrievalError.
        """
        if vector is None:
            if isinstance(keyword, BaseException):
                raise RetrievalError(
                    f"Retrieval failed for query {query!r}: {keyword}", query=query
                ) from keyword
            return keyword, keyword
        keyword_ok = not isinstance(keyword, BaseException)
        vector_ok = not isinstance(vector, BaseException)
        if keyword_ok and vector_ok:
            return vector, keyword  # type: ignore[return-value]
        if vector_ok:
            log.warning(
                "retrieve keyword channel failed, serving vector only "
                "query=%s error=%s", query_fingerprint(query), keyword,
            )
            return vector, vector  # type: ignore[return-value]
        if keyword_ok:
            log.warning(
                "retrieve vector channel failed, serving keyword only "
                "query=%s error=%s", query_fingerprint(query), vector,
            )
            return keyword, keyword  # type: ignore[return-value]
        cause = keyword if isinstance(keyword, BaseException) else None
        raise RetrievalError(
            f"Retrieval failed for query {query!r}: "
            f"keyword: {keyword}; vector: {vector}",
            query=query,
        ) from cause

    def _retrieve_steps(
        self,
        query: str,
        top_k: int = 5,
        *,
        scopes: list[MemoryScope] | None = None,
        diversify_key: str | None = None,
        max_per_group: int = 2,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> Generator[tuple[int, bool], tuple[HitList, HitList], list[RetrievalResult]]:
        """The retrieval pipeline, shared verbatim by sync and async.

        Yields ``(fetch_limit, include_history)`` whenever it needs store
        hits and receives ``(vector_hits, keyword_hits)`` back; returns
        the final results. Keeping eligibility, escalation, fusion, and
        policy scoring in exactly one place means aretrieve() cannot
        drift from retrieve().
        """
        if as_of is not None and as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        cache_key = (
            f"{query}|{top_k}|{sorted(s.value for s in scopes) if scopes else ''}"
            f"|{diversify_key}|{max_per_group if diversify_key else ''}"
            f"|{as_of.isoformat() if as_of else ''}"
        )
        cached = None if where is not None else self._cache.get(cache_key)
        if cached is not None:
            # A memory can expire inside the cache window: its TTL may be
            # shorter than the cache TTL, and nothing writes to the store when
            # that happens, so there is no invalidation to hook. Serving the
            # cached list would replay an expired memory even though the store's
            # own read path filters it out, so re-query instead.
            if any(is_expired(result.entry.expires_at, now=as_utc(self._clock())) for result in cached):
                log.debug("retrieve cache_stale query=%s (expired entry)", query_fingerprint(query))
            else:
                log.debug("retrieve cache_hit query=%s top_k=%d", query_fingerprint(query), top_k)
                return cached  # type: ignore[no-any-return]

        # Diversification needs a deeper candidate pool to pick groups from.
        fetch_k = top_k * 3 if diversify_key else top_k * 2
        # A filter discards candidates after the store has already ranked them,
        # so fetch deeper or a visible memory can be crowded out by hidden ones.
        if where is not None or as_of is not None or self._clock is not system_clock:
            # The store pre-filters expired/superseded rows by wall time;
            # under an injected clock (or a past epoch) eligible rows can
            # sit behind ineligible ones, so fetch deeper.
            fetch_k *= 3

        def temporally_eligible(entry: MemoryEntry) -> bool:
            # One bad record must not break resolve: an entry whose interval
            # cannot be evaluated is quarantined from this read, logged,
            # and the remaining candidates proceed.
            try:
                if (entry.metadata or {}).get("authoritative") is False:
                    return False
                if as_of is not None:
                    if not entry.valid_at(as_of):
                        return False
                    # TTL is also evaluated at T: a memory that expired
                    # after T was live at T; one already expired at T was not.
                    return entry.expires_at is None or _after(entry.expires_at, as_of)
                now = as_utc(self._clock())
                if not entry.valid_at(now):
                    return False
                return entry.expires_at is None or _after(entry.expires_at, now)
            except Exception:
                log.warning(
                    "retrieve quarantined entry id=%s (unevaluable validity interval)",
                    entry.id[:8], exc_info=True,
                )
                return False

        include_history = as_of is not None or self._clock is not system_clock
        t0 = time.perf_counter()
        vector_hits, keyword_hits = yield (fetch_k, include_history)

        def eligible(entry: MemoryEntry) -> bool:
            return temporally_eligible(entry) and (where is None or where(entry))

        def apply_filter(
            vector: HitList, keyword: HitList
        ) -> tuple[HitList, HitList]:
            shared_pool = vector is keyword
            kept_keyword = [hit for hit in keyword if eligible(hit[0])]
            kept_vector = (
                kept_keyword if shared_pool else [hit for hit in vector if eligible(hit[0])]
            )
            return kept_vector, kept_keyword

        saturated = len(keyword_hits) >= fetch_k
        vector_hits, keyword_hits = apply_filter(vector_hits, keyword_hits)

        # The store ranked before the filter ran, so a caller with a narrow
        # view (or a past epoch) can have every eligible memory crowded out
        # of the pool by ineligible ones. When the pool came back full and
        # the filter emptied it, escalate once over a much deeper pool.
        if saturated and len(keyword_hits) < top_k:
            deep_k = max(fetch_k * 10, 1_000)
            log.debug(
                "retrieve filter_escalate query=%s fetch_k=%d -> %d", query_fingerprint(query), fetch_k, deep_k
            )
            deep_hits = yield (deep_k, include_history)
            vector_hits, keyword_hits = apply_filter(*deep_hits)

        # Share a single timestamp across all policy score calls — saves
        # N datetime.now() syscalls and makes scoring consistent within a batch.
        # For a point-in-time read, recency is measured from T, not from now:
        # a fact fresh at T must not be penalised for being old today.
        now = as_of or as_utc(self._clock())
        fused = self._fusion.fuse(vector_hits, keyword_hits)

        pool_n = top_k * 3 if diversify_key else top_k
        results: list[RetrievalResult] = []
        for rank, (entry, semantic, keyword) in enumerate(fused[:pool_n], start=1):
            final_score = self._policy.score(entry, semantic, keyword, now=now)  # type: ignore[call-arg]
            results.append(
                RetrievalResult(
                    entry=entry,
                    semantic_score=semantic,
                    keyword_score=keyword,
                    final_score=final_score,
                    rank=rank,
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)

        if diversify_key:
            picked: list[RetrievalResult] = []
            skipped: list[RetrievalResult] = []
            group_counts: dict[object, int] = {}
            for result in results:
                group = (result.entry.metadata or {}).get(diversify_key)
                if group is None or group_counts.get(group, 0) < max_per_group:
                    picked.append(result)
                    if group is not None:
                        group_counts[group] = group_counts.get(group, 0) + 1
                else:
                    skipped.append(result)
                if len(picked) == top_k:
                    break
            # Back-fill by score when there are fewer groups than slots.
            picked.extend(skipped[: top_k - len(picked)])
            results = picked
        else:
            results = results[:top_k]

        for index, result in enumerate(results, start=1):
            result.rank = index

        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.debug(
            "retrieve  %.2fms  query=%s  hits=%d  semantic=%s",
            elapsed_ms, query_fingerprint(query), len(results), self._has_semantic_search,
        )
        if where is None:
            self._cache.set(cache_key, results)
        return results

    def lifecycle_evidence(
        self,
        query: str,
        *,
        scopes: list[MemoryScope] | None = None,
        where: Callable[[MemoryEntry], bool] | None = None,
        min_score: float,
        top_k: int = 10,
    ) -> list[LifecycleEvidence]:
        """Relevant expired/superseded/archived memories, for abstention reasons.

        Eligibility filtering removes these rows before the decision
        layer, so an expired exact match otherwise abstains with a
        generic low-score reason — or "no memories stored" when it was
        the only row. This lookup runs only on abstention, honours the
        same scope/visibility filter as retrieval (an expired memory a
        caller may not see must not be revealed to exist), and applies
        the injected clock. Only candidates clearing *min_score* count:
        a topical neighbour that happened to expire explains nothing.
        """
        now = as_utc(self._clock())
        vector_hits, keyword_hits = self._search_sync(
            query, top_k, scopes=scopes, include_history=True,
            include_archived=True,
        )
        evidence: list[LifecycleEvidence] = []
        for entry, semantic, keyword in self._fusion.fuse(vector_hits, keyword_hits):
            if (entry.metadata or {}).get("authoritative") is False:
                continue
            if where is not None and not where(entry):
                continue
            if entry.archived:
                kind = "archived"
            elif entry.expires_at is not None and not _after(entry.expires_at, now):
                kind = "expired"
            elif entry.valid_until is not None and not _after(entry.valid_until, now):
                kind = "superseded"
            else:
                continue
            score = self._policy.score(entry, semantic, keyword, now=now)  # type: ignore[call-arg]
            if score >= min_score:
                evidence.append(LifecycleEvidence(entry=entry, kind=kind, score=score))
        evidence.sort(key=lambda item: item.score, reverse=True)
        log.debug(
            "lifecycle_evidence query=%s hits=%d kinds=%s",
            query_fingerprint(query), len(evidence), [item.kind for item in evidence],
        )
        return evidence

    async def aretrieve_best(
        self,
        query: str,
        *,
        scopes: list[MemoryScope] | None = None,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> RetrievalResult | None:
        results = await self.aretrieve(
            query, top_k=1, scopes=scopes, where=where, as_of=as_of
        )
        return results[0] if results else None

    def retrieve_best(
        self,
        query: str,
        *,
        scopes: list[MemoryScope] | None = None,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> RetrievalResult | None:
        results = self.retrieve(query, top_k=1, scopes=scopes, where=where, as_of=as_of)
        return results[0] if results else None

    def record_access(self, entry: MemoryEntry) -> MemoryEntry:
        """Increment access count without triggering a full content reindex."""
        entry.touch()                   # update in-memory object
        self._store.touch(entry.id)     # fast SQL UPDATE, no FTS5 reindex
        return entry

