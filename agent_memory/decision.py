from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Iterator
from datetime import datetime

from agent_memory.exceptions import DecisionError
from agent_memory.explain import enrich_decision
from agent_memory.logging_config import get_logger
from agent_memory.models import (
    MemoryAction,
    MemoryDecision,
    MemoryEntry,
    MemoryScope,
    RetrievalResult,
)
from agent_memory.policy import DecisionPolicy, DefaultPolicy
from agent_memory.retriever import LifecycleEvidence, MemoryRetriever
from agent_memory.streaming import ResolveStreamEvent

log = get_logger(__name__)


# Capitalised words that are not entities: sentence starters, question
# words, weekdays/months. Entity binding only fires on proper nouns the
# query actually names, so pronoun/no-entity queries are unaffected.
_NON_ENTITY = frozenset({
    "what", "where", "when", "who", "whom", "which", "how", "why", "do",
    "does", "did", "is", "are", "was", "were", "the", "a", "an", "my",
    "our", "your", "i", "can", "could", "please", "tell", "show", "give",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
})


def _query_entities(query: str) -> list[str]:
    """Proper-noun entities named by *query* (exact tokens, no prefixes).

    "What is the office city in Paris?" names Paris; answering it with a
    stored Mumbai fact is an entity mismatch, however high the lexical
    score. Similar names must not cross-match ("Atlantis" != "Atlas"),
    so matching downstream is exact-token, never prefix/substring.
    """
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", query)
    entities: list[str] = []
    for index, token in enumerate(tokens):
        base = token[:-2] if token.lower().endswith("'s") else token
        if not base[:1].isupper() or base.lower() in _NON_ENTITY:
            continue
        if index == 0 and len(tokens) > 1 and tokens[1][:1].isupper():
            continue  # capitalised opening phrase, not clearly an entity
        if base not in entities:
            entities.append(base)
    return entities


def _entry_tokens(entry: MemoryEntry) -> set[str]:
    text = " ".join([
        entry.query or "", entry.response or "", entry.content or "",
        str((entry.metadata or {}).get("attribute") or ""),
        " ".join(entry.tags or []),
    ])
    return {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", text)}


def _entity_bound(
    query: str, results: list[RetrievalResult]
) -> tuple[list[RetrievalResult], list[str]]:
    """Keep only candidates that mention every entity the query names."""
    entities = _query_entities(query)
    if not entities:
        return results, []
    kept = [
        r for r in results
        if all(e.lower() in _entry_tokens(r.entry) for e in entities)
    ]
    return kept, entities


class DecisionEngine:
    """
    Decides whether the agent should replay, restore, verify, or ignore memory.
    """

    def __init__(
        self,
        retriever: MemoryRetriever,
        policy: DecisionPolicy | None = None,
        replay_threshold: float = 0.85,
        restore_threshold: float = 0.70,
        verify_threshold: float = 0.80,
    ) -> None:
        self._retriever = retriever
        self._policy = policy or DefaultPolicy()
        self.replay_threshold = replay_threshold
        self.restore_threshold = restore_threshold
        self.verify_threshold = verify_threshold

    def decide(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scopes: list[MemoryScope] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> MemoryDecision:
        t0 = time.perf_counter()
        results = self._retrieve(
            query, top_k=top_k, scopes=scopes, where=where, as_of=as_of
        )
        decision = self._decide_from_results(
            query, results, mode=mode, enable_verify=enable_verify, started=t0
        )
        if decision.action == MemoryAction.NONE and as_of is None:
            decision = self._apply_lifecycle(
                decision, self._lifecycle_evidence(query, scopes=scopes, where=where)
            )
        return decision

    async def adecide(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scopes: list[MemoryScope] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> MemoryDecision:
        """Async decide(): BM25 + vector retrieval runs concurrently (#23).

        The decision stage is CPU-light and runs inline; only retrieval
        is awaited, via MemoryRetriever.aretrieve().
        """
        t0 = time.perf_counter()
        try:
            results = await self._retriever.aretrieve(
                query, top_k=top_k, scopes=scopes, where=where, as_of=as_of
            )
        except Exception as exc:
            raise DecisionError(f"Retrieval failed during decide: {exc}") from exc
        decision = self._decide_from_results(
            query, results, mode=mode, enable_verify=enable_verify, started=t0
        )
        if decision.action == MemoryAction.NONE and as_of is None:
            evidence = await asyncio.to_thread(
                self._lifecycle_evidence, query, scopes=scopes, where=where
            )
            decision = self._apply_lifecycle(decision, evidence)
        return decision

    def decide_stream(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scopes: list[MemoryScope] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> Iterator[ResolveStreamEvent]:
        """Yield stage events for one resolve; final decision last (#27).

        One provisional ``candidates`` event after retrieval, then one
        ``decision`` event carrying exactly what :meth:`decide` returns
        for the same input — both run the same stage functions, so
        abstention, entity binding, and provenance rules cannot drift
        between the streaming and non-streaming paths. Entity binding
        runs before the candidates event: an entity-mismatched memory
        never surfaces, not even provisionally. Breaking out after the
        candidates event never computes the decision, so no access is
        recorded. Retrieval failure raises :class:`DecisionError` from
        the first ``next()``, before any event.
        """
        t0 = time.perf_counter()
        results = self._retrieve(
            query, top_k=top_k, scopes=scopes, where=where, as_of=as_of
        )
        bound, _entities = _entity_bound(query, results)
        log.debug(
            "decide_stream  candidates=%d  query=%r", len(bound), query
        )
        yield ResolveStreamEvent.candidates_event(bound)
        decision = self._decide_from_results(
            query, results, mode=mode, enable_verify=enable_verify, started=t0
        )
        if decision.action == MemoryAction.NONE and as_of is None:
            decision = self._apply_lifecycle(
                decision, self._lifecycle_evidence(query, scopes=scopes, where=where)
            )
        yield ResolveStreamEvent.decision_event(decision)

    def _retrieve(
        self,
        query: str,
        *,
        top_k: int,
        scopes: list[MemoryScope] | None,
        where: Callable[[MemoryEntry], bool] | None,
        as_of: datetime | None,
    ) -> list[RetrievalResult]:
        try:
            return self._retriever.retrieve(
                query, top_k=top_k, scopes=scopes, where=where, as_of=as_of
            )
        except Exception as exc:
            raise DecisionError(f"Retrieval failed during decide: {exc}") from exc

    def _decide_from_results(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        mode: str,
        enable_verify: bool,
        started: float,
    ) -> MemoryDecision:
        t0 = started
        if not results:
            log.debug("decide  NONE  query=%r  reason='no memories'", query)
            return MemoryDecision(
                action=MemoryAction.NONE,
                query=query,
                confidence=0.0,
                reason="No memories stored yet.",
                reasons=["no memories stored"],
            )

        bound, entities = _entity_bound(query, results)
        if entities and not bound:
            # Retrieved facts answer a different entity than the one asked
            # about. Abstain explicitly; candidates stay in context for
            # diagnostics, scored as not eligible / not model-visible.
            reason = (
                "entity mismatch: query names "
                + ", ".join(entities)
                + ", no retrieved memory mentions it"
            )
            log.debug("decide  NONE  query=%r  reason=%r", query, reason)
            return MemoryDecision(
                action=MemoryAction.NONE,
                query=query,
                confidence=0.0,
                diagnostic_context=results,
                reason="No memory for the entity asked about.",
                reasons=[reason],
            )
        results = bound

        if mode == "replay":
            decision = self._decide_replay(query, results[0])
        elif mode == "restore":
            decision = self._decide_restore(query, results)
        elif mode == "verify":
            decision = self._decide_verify(query, results)
        else:
            decision = self._decide_auto(query, results, enable_verify=enable_verify)

        enriched = enrich_decision(
            decision,
            self._policy,
            replay_threshold=self.replay_threshold,
            restore_threshold=self.restore_threshold,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.debug(
            "decide  %.2fms  action=%s  conf=%.2f  query=%r  reasons=%r",
            elapsed_ms,
            enriched.action.value,
            enriched.confidence,
            query,
            enriched.reasons,
        )
        return enriched

    def _decide_auto(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        enable_verify: bool,
    ) -> MemoryDecision:
        action, confidence, reason = self._policy.select_action(
            results,
            replay_threshold=self.replay_threshold,
            restore_threshold=self.restore_threshold,
            verify_threshold=self.verify_threshold if enable_verify else 0.0,
        )

        if action == MemoryAction.REPLAY:
            return self._finalize_replay(query, results[0], reason, results)
        if action == MemoryAction.VERIFY:
            if enable_verify:
                return self._finalize_verify(query, results[0], reason, results)
            # Verification disabled: degrade to context injection, not NONE.
            action = MemoryAction.RESTORE
            reason = "Verification disabled — restoring memory as context instead."
        if action == MemoryAction.RESTORE:
            context, diagnostic, reasons = self._supporting_context(query, results)
            return MemoryDecision(
                action=MemoryAction.RESTORE,
                query=query,
                confidence=confidence,
                context=context,
                diagnostic_context=diagnostic,
                reason=reason,
                reasons=reasons,
            )

        return self._none_decision(query, confidence, results, reason)

    def _decide_replay(self, query: str, best: RetrievalResult) -> MemoryDecision:
        if best.decision_score >= self.replay_threshold:
            return self._finalize_replay(query, best, "Replay mode — match found.", [best])
        return self._none_decision(
            query, best.decision_score, [best],
            "Replay mode — no match above replay threshold.",
        )

    def _decide_restore(self, query: str, results: list[RetrievalResult]) -> MemoryDecision:
        best = results[0]
        if best.decision_score >= self.restore_threshold:
            context, diagnostic, reasons = self._supporting_context(query, results)
            return MemoryDecision(
                action=MemoryAction.RESTORE,
                query=query,
                confidence=best.decision_score,
                context=context,
                diagnostic_context=diagnostic,
                reason="Restore mode — returning relevant memories as context.",
                reasons=reasons,
            )
        return self._none_decision(
            query, best.decision_score, results,
            "Restore mode — no match above restore threshold.",
        )

    def _decide_verify(self, query: str, results: list[RetrievalResult]) -> MemoryDecision:
        best = results[0]
        if best.decision_score >= self.restore_threshold:
            return self._finalize_verify(query, best, "Verify mode — memory requires validation.", results)
        return self._none_decision(
            query, best.decision_score, results,
            "Verify mode — no match above restore threshold.",
        )

    def _none_decision(
        self,
        query: str,
        confidence: float,
        results: list[RetrievalResult],
        reason: str,
    ) -> MemoryDecision:
        """Abstain without handing near misses to the model (#95).

        Candidates that did not clear the bar are diagnostics, not
        context: adapters inject ``context`` into prompts, so a
        confusable neighbour retained there leaks on an abstention.
        """
        return MemoryDecision(
            action=MemoryAction.NONE,
            query=query,
            confidence=confidence,
            diagnostic_context=results,
            reason=reason,
            reasons=(
                ["confusable context pruned below restore threshold"]
                if results
                else []
            ),
        )

    def _lifecycle_evidence(
        self,
        query: str,
        *,
        scopes: list[MemoryScope] | None,
        where: Callable[[MemoryEntry], bool] | None,
    ) -> list[LifecycleEvidence]:
        # Explanation lookup must never break the abstention itself:
        # a failed history search quarantines to the generic reason.
        try:
            return self._retriever.lifecycle_evidence(
                query, scopes=scopes, where=where,
                min_score=self.restore_threshold,
            )
        except Exception:
            log.warning(
                "lifecycle evidence lookup failed query=%r", query, exc_info=True
            )
            return []

    @staticmethod
    def _apply_lifecycle(
        decision: MemoryDecision, evidence: list[LifecycleEvidence]
    ) -> MemoryDecision:
        """Name expiry/supersession when it explains an abstention.

        The stale value itself is never attached to the decision —
        only the lifecycle fact and when it took effect.
        """
        if not evidence or any(
            "entity mismatch" in reason for reason in decision.reasons
        ):
            return decision
        # Expiry outranks supersession: a temporary rollout that expired
        # also superseded its predecessor, but expiry is why nothing
        # current remains.
        chosen = next(
            (item for item in evidence if item.kind == "expired"), evidence[0]
        )
        entry = chosen.entry
        if chosen.kind == "expired":
            when = entry.expires_at.isoformat() if entry.expires_at else "unknown"
            decision.reason = (
                "Matching memory expired — no current memory applied."
            )
            lifecycle_reason = (
                f"expired memory matched but is no longer valid "
                f"(expired at {when})"
            )
        else:
            when = entry.valid_until.isoformat() if entry.valid_until else "unknown"
            decision.reason = (
                "Matching memory was superseded — no current memory applied."
            )
            lifecycle_reason = (
                f"superseded memory matched but is no longer current "
                f"(superseded at {when})"
            )
        decision.reasons = [lifecycle_reason] + [
            reason
            for reason in decision.reasons
            if reason not in {"no memories stored", "no matching memories"}
        ]
        log.debug(
            "decide NONE lifecycle=%s entry=%s", chosen.kind, entry.id[:8]
        )
        return decision

    def _supporting_context(
        self, query: str, results: list[RetrievalResult]
    ) -> tuple[list[RetrievalResult], list[RetrievalResult], list[str]]:
        """Best hit plus candidates answering other parts of the query.

        VERIFY/REPLAY used to truncate context to the single best hit, so a
        compound question ("how often does on-call rotate and when is
        handover?") silently dropped the second attribute even though it
        was retrieved and eligible. A supporting candidate is included
        when it clears the restore threshold, or when its attribute is
        named in the query and it clears a lower relevance floor — the
        attribute mention is the evidence it answers part of the question.
        Attribute-named candidates below the floor are reported as
        truncated context instead of vanishing silently. Every other
        candidate is a confusable neighbour: it moves to
        diagnostic_context, never model-visible context (#95).
        """
        if not results:
            return [], [], []
        query_tokens = {
            t.lower() for t in re.findall(r"[a-z0-9][a-z0-9\-]*", query.lower())
        }
        context = [results[0]]
        seen_attributes = {
            str((results[0].entry.metadata or {}).get("attribute") or "")
        }
        truncated = False
        diagnostic: list[RetrievalResult] = []
        for result in results[1:]:
            attribute = str((result.entry.metadata or {}).get("attribute") or "")
            attribute_named = bool(attribute) and any(
                token in query_tokens
                for token in attribute.split() if len(token) > 2
            )
            if attribute and attribute in seen_attributes:
                diagnostic.append(result)
                continue
            # Score alone is not enough: a high-scoring neighbour can be
            # an inverted/stale-shaped fact about the same topic, and
            # pulling it into model-visible context leaks it. Only an
            # attribute the query names earns a supporting slot.
            if attribute_named and result.final_score >= 0.35:
                context.append(result)
                seen_attributes.add(attribute)
            else:
                diagnostic.append(result)
                if attribute_named:
                    truncated = True
        reasons: list[str] = []
        if len(context) > 1:
            reasons.append("supporting context included for compound query")
        if truncated:
            reasons.append("context truncated: attribute candidate below floor")
        if diagnostic:
            reasons.append(
                "confusable context pruned: candidate not answering the query"
            )
        return context, diagnostic, reasons

    def _finalize_replay(
        self, query: str, best: RetrievalResult, reason: str,
        results: list[RetrievalResult],
    ) -> MemoryDecision:
        context, diagnostic, reasons = self._supporting_context(query, results)
        updated = self._retriever.record_access(best.entry)
        best.entry = updated
        log.debug(
            "REPLAY  conf=%.2f  matched=%r  accesses=%d",
            best.decision_score, updated.query[:60], updated.access_count,
        )
        return MemoryDecision(
            action=MemoryAction.REPLAY,
            query=query,
            confidence=best.decision_score,
            response=updated.response,
            memory=updated,
            context=context,
            diagnostic_context=diagnostic,
            reason=reason,
            reasons=reasons,
        )

    def _finalize_verify(
        self, query: str, best: RetrievalResult, reason: str,
        results: list[RetrievalResult],
    ) -> MemoryDecision:
        context, diagnostic, reasons = self._supporting_context(query, results)
        log.debug(
            "VERIFY  conf=%.2f  matched=%r  type=%s",
            best.decision_score, best.entry.query[:60], best.entry.type.value,
        )
        return MemoryDecision(
            action=MemoryAction.VERIFY,
            query=query,
            confidence=best.decision_score,
            memory=best.entry,
            context=context,
            diagnostic_context=diagnostic,
            reason=reason,
            reasons=reasons,
        )
