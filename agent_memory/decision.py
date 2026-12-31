from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable, Iterator
from datetime import datetime

from agent_memory.decision_context import (
    DEFAULT_DECISION_CONFIG,
    DecisionConfig,
    _entity_bound,
    _entity_key,
    _entry_content_tokens,
    _entry_tokens,
    _jaccard,
    _past_intent_order,
    _primary_swap,
    _query_coverage,
    _query_entities,
    _relevance,
    _similar_pair,
    _superseded_similar,
    _temporal_intent,
    _temporary_override_swap,
)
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
from agent_memory.observability import query_fingerprint, span
from agent_memory.policy import DecisionPolicy, DefaultPolicy
from agent_memory.retriever import LifecycleEvidence, MemoryRetriever
from agent_memory.store import content_tokens
from agent_memory.streaming import ResolveStreamEvent
from agent_memory.supersession import attributes_match

log = get_logger(__name__)
class DecisionEngine:
    """Decides whether to replay, restore, verify, or ignore memory.

    Threshold calibration (2026-12-28, LongMemEval vs naive RAG): the
    composite score is 0.55*relevance + 0.15*recency + 0.20*confidence
    + 0.10*usage, so a fresh, confident, never-accessed memory scores
    0.35 before relevance. Restore at 0.70 therefore demanded relevance
    >= 0.64 fresh and >= 0.91 after ~7 weeks — near-exact lexical match
    for episodic conversational memory, abstaining on paraphrases the
    pool had already retrieved. Entity binding, query-coverage floor
    and conflict pruning carry the safety load that a high threshold
    was doing crudely. Restore settled at 0.50, then 0.45 on
    2026-12-29: date-arithmetic questions ("how many days ago did I
    meet Emma?") retrieve their evidence at moderate relevance, and
    0.45 cut false abstention 5.3% -> 3.8% (temporal-reasoning
    15.7% -> 10.2%) for one extra negative-control serve in 72.
    Replay stays at 0.85: verbatim reuse still requires a near-exact
    match.
    """

    def __init__(
        self,
        retriever: MemoryRetriever,
        policy: DecisionPolicy | None = None,
        replay_threshold: float = 0.85,
        restore_threshold: float = 0.45,
        verify_threshold: float = 0.80,
        config: DecisionConfig = DEFAULT_DECISION_CONFIG,
    ) -> None:
        self._retriever = retriever
        self._policy = policy or DefaultPolicy()
        self.replay_threshold = replay_threshold
        self.restore_threshold = restore_threshold
        self.verify_threshold = verify_threshold
        self._config = config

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
        with span("agent_memory.decide", {"mode": mode, "top_k": top_k, "historical": as_of is not None}):
            return self._decide_traced(query, mode=mode, top_k=top_k, scopes=scopes, enable_verify=enable_verify, where=where, as_of=as_of, started=t0)

    def _decide_traced(self, query: str, *, mode: str, top_k: int, scopes: list[MemoryScope] | None, enable_verify: bool, where: Callable[[MemoryEntry], bool] | None, as_of: datetime | None, started: float) -> MemoryDecision:
        t0 = started
        results = self._retrieve(
            query, top_k=top_k, scopes=scopes, where=where, as_of=as_of
        )
        decision = self._decide_from_results(
            query, results, mode=mode, enable_verify=enable_verify, started=t0,
            store_empty=not results and self._store_is_empty(scopes, where, as_of),
            historical=as_of is not None,
        )
        if decision.action != MemoryAction.REPLAY and as_of is None:
            decision = self._apply_lifecycle(
                decision, self._lifecycle_evidence(query, scopes=scopes, where=where),
                intent=_temporal_intent(query, self._config)[0],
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
            query, results, mode=mode, enable_verify=enable_verify, started=t0,
            store_empty=not results and await asyncio.to_thread(
                self._store_is_empty, scopes, where, as_of
            ),
            historical=as_of is not None,
        )
        if decision.action != MemoryAction.REPLAY and as_of is None:
            evidence = await asyncio.to_thread(
                self._lifecycle_evidence, query, scopes=scopes, where=where
            )
            decision = self._apply_lifecycle(
                decision, evidence,
                intent=_temporal_intent(query, self._config)[0],
            )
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
        bound, _entities = _entity_bound(query, results, self._config)
        log.debug(
            "decide_stream  candidates=%d  query=%s", len(bound), query_fingerprint(query)
        )
        yield ResolveStreamEvent.candidates_event(bound)
        decision = self._decide_from_results(
            query, results, mode=mode, enable_verify=enable_verify, started=t0,
            store_empty=not results and self._store_is_empty(scopes, where, as_of),
            historical=as_of is not None,
        )
        if decision.action != MemoryAction.REPLAY and as_of is None:
            decision = self._apply_lifecycle(
                decision, self._lifecycle_evidence(query, scopes=scopes, where=where),
                intent=_temporal_intent(query, self._config)[0],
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

    def _store_is_empty(
        self,
        scopes: list[MemoryScope] | None,
        where: Callable[[MemoryEntry], bool] | None,
        as_of: datetime | None,
    ) -> bool:
        # Global existence is not information a filtered or historical read
        # can safely disclose. Use the same generic miss for those reads,
        # regardless of whether other memories exist.
        if scopes or where is not None or as_of is not None:
            return False
        return self._retriever.is_store_empty()

    def _decide_from_results(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        mode: str,
        enable_verify: bool,
        started: float,
        store_empty: bool,
        historical: bool = False,
    ) -> MemoryDecision:
        t0 = started
        if not results:
            reason = (
                "No memories stored yet."
                if store_empty
                else "No eligible memories matched the query."
            )
            log.debug("decide  NONE  query=%s  reason=%r", query_fingerprint(query), reason)
            return MemoryDecision(
                action=MemoryAction.NONE,
                query=query,
                confidence=0.0,
                reason=reason,
                reasons=["no memories stored" if store_empty else "no matching memories"],
            )

        bound, entities = _entity_bound(query, results, self._config)
        if entities and not bound:
            # Retrieved facts answer a different entity than the one asked
            # about. Abstain explicitly; candidates stay in context for
            # diagnostics, scored as not eligible / not model-visible.
            reason = (
                "entity mismatch: query names "
                + ", ".join(entities)
                + ", no retrieved memory mentions it"
            )
            log.debug("decide  NONE  query=%s  reason=%r", query_fingerprint(query), reason)
            return MemoryDecision(
                action=MemoryAction.NONE,
                query=query,
                confidence=0.0,
                diagnostic_context=results,
                reason="No memory for the entity asked about.",
                reasons=[reason],
            )
        results = bound
        intent, _basis = _temporal_intent(query, self._config)
        # Read-time supersession: an older candidate a newer similar
        # candidate plausibly replaces must not be the primary hit, and
        # must not ride along in model-visible context. It stays in the
        # list (last) so it lands in diagnostic_context, not in a prompt.
        # Supersession demotion is current-intent only: previous
        # questions ask for the older value, comparative for both.
        superseded = (
            _superseded_similar(
                results, self._config, _query_entities(query), query
            )
            if intent == "current"
            else set()
        )
        if superseded:
            results = (
                [r for r in results if r.entry.id not in superseded]
                + [r for r in results if r.entry.id in superseded]
            )

        # Primary swap: the older primary matched the question wording,
        # but a newer similar candidate is the current value. Only when
        # the primary itself would have been served — swap changes
        # *which* value is served, never whether anything is. Past
        # (as_of) reads never swap: history answers for its own epoch.
        swap_reason: str | None = None
        swapped_out: set[str] = set()
        intent_reason: str | None = None
        primary_score = results[0].decision_score
        if not historical and primary_score >= self.restore_threshold:
            if intent == "previous":
                results, intent_reason, swapped_out = _past_intent_order(
                    query, results, self._config, _query_entities(query)
                )
            elif intent == "comparative":
                intent_reason = (
                    "comparative intent: current and previous values "
                    "both served"
                )
            else:
                results, swap_reason, swapped_out = _temporary_override_swap(
                    results
                )
                if not swap_reason:
                    results, swap_reason, swapped_out = _primary_swap(
                        query, results, self._config, _query_entities(query),
                        min_target_score=self.restore_threshold,
                    )
            if swap_reason or intent_reason:
                log.debug(
                    "decide  %s  query=%s", swap_reason or intent_reason, query_fingerprint(query)
                )

        best = results[0]
        if (
            _query_coverage(query, best) < self._config.min_query_coverage
            and best.semantic_score < self._config.semantic_coverage_exemption
        ):
            # Topical neighbour, not an answer: shares almost none of
            # the query's vocabulary and no strong semantic match.
            log.debug("decide  NONE coverage query=%s", query_fingerprint(query))
            return MemoryDecision(
                action=MemoryAction.NONE,
                query=query,
                confidence=best.decision_score,
                diagnostic_context=results,
                reason="No memory answers this question.",
                reasons=["best candidate shares too little query vocabulary"],
            )

        if mode == "replay":
            decision = self._decide_replay(
                query, results[0], results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
        elif mode == "restore":
            decision = self._decide_restore(
                query, results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                primary_score=primary_score,
                intent=intent, intent_reason=intent_reason,
            )
        elif mode == "verify":
            decision = self._decide_verify(
                query, results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                primary_score=primary_score,
                intent=intent, intent_reason=intent_reason,
            )
        else:
            decision = self._decide_auto(
                query, results, enable_verify=enable_verify,
                swap_reason=swap_reason, swapped_out=swapped_out,
                primary_score=primary_score,
                intent=intent, intent_reason=intent_reason,
            )

        enriched = enrich_decision(
            decision,
            self._policy,
            replay_threshold=self.replay_threshold,
            restore_threshold=self.restore_threshold,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.debug(
            "decide  %.2fms  action=%s  conf=%.2f  query=%s  reasons=%r",
            elapsed_ms,
            enriched.action.value,
            enriched.confidence,
            query_fingerprint(query),
            enriched.reasons,
        )
        return enriched

    def _decide_auto(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        enable_verify: bool,
        swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        primary_score: float = 0.0,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        action, confidence, reason = self._policy.select_action(
            results,
            replay_threshold=self.replay_threshold,
            restore_threshold=self.restore_threshold,
            verify_threshold=self.verify_threshold if enable_verify else 0.0,
        )

        if (swap_reason or intent_reason) and action == MemoryAction.NONE:
            # The older primary cleared the restore bar; its newer
            # replacement scores lower only because the update was
            # reworded. Serve the current value as context, with the
            # primary's score as the evidence the question is answered.
            action = MemoryAction.RESTORE
            confidence = primary_score
            reason = (
                "Primary swap — restoring current value as context."
                if swap_reason
                else "Temporal intent — restoring asked-for value as context."
            )
        if action == MemoryAction.REPLAY:
            return self._finalize_replay(
                query, results[0], reason, results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
        if action == MemoryAction.VERIFY:
            if enable_verify:
                return self._finalize_verify(
                    query, results[0], reason, results,
                    swap_reason=swap_reason, swapped_out=swapped_out,
                    intent=intent, intent_reason=intent_reason,
                )
            # Verification disabled: degrade to context injection, not NONE.
            action = MemoryAction.RESTORE
            reason = "Verification disabled — restoring memory as context instead."
        if action == MemoryAction.RESTORE:
            context, diagnostic, reasons = self._supporting_context(
                query, results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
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

    def _decide_replay(
        self, query: str, best: RetrievalResult,
        results: list[RetrievalResult] | None = None,
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        if best.decision_score >= self.replay_threshold:
            return self._finalize_replay(
                query, best, "Replay mode — match found.",
                results or [best],
                swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
        return self._none_decision(
            query, best.decision_score, [best],
            "Replay mode — no match above replay threshold.",
        )

    def _decide_restore(
        self, query: str, results: list[RetrievalResult],
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        primary_score: float = 0.0,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        best = results[0]
        if best.decision_score >= self.restore_threshold or swap_reason or intent_reason:
            context, diagnostic, reasons = self._supporting_context(
                query, results,
                swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
            return MemoryDecision(
                action=MemoryAction.RESTORE,
                query=query,
                confidence=max(best.decision_score, primary_score),
                context=context,
                diagnostic_context=diagnostic,
                reason="Restore mode — returning relevant memories as context.",
                reasons=reasons,
            )
        return self._none_decision(
            query, best.decision_score, results,
            "Restore mode — no match above restore threshold.",
        )

    def _decide_verify(
        self, query: str, results: list[RetrievalResult],
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        primary_score: float = 0.0,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        best = results[0]
        if best.decision_score >= self.restore_threshold or swap_reason or intent_reason:
            return self._finalize_verify(
                query, best, "Verify mode — memory requires validation.",
                results, swap_reason=swap_reason, swapped_out=swapped_out,
                intent=intent, intent_reason=intent_reason,
            )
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
                "lifecycle evidence lookup failed query=%s", query_fingerprint(query), exc_info=True
            )
            return []

    @staticmethod
    def _apply_lifecycle(
        decision: MemoryDecision, evidence: list[LifecycleEvidence],
        *, intent: str = "current",
    ) -> MemoryDecision:
        """Name expiry/supersession; guard confusable-neighbour serves.

        The stale value itself is never attached to the decision —
        only the lifecycle fact and when it took effect.

        Guard: when the best-matching memory has expired (or was
        superseded by something other than what would be served) and
        it matches at least as strongly as the candidate about to be
        restored, serving that neighbour answers a different question
        than the one whose answer expired. Abstain naming the
        lifecycle instead. Serving the superseding value itself is
        exempt — that is the current value working as intended.
        """
        if intent in ("previous", "comparative"):
            # Superseded is the asked-for history here, not a guard;
            # expired/archived still guard.
            evidence = [e for e in evidence if e.kind != "superseded"]
        if not evidence or any(
            "entity mismatch" in reason for reason in decision.reasons
        ):
            return decision
        if decision.action in (MemoryAction.RESTORE, MemoryAction.VERIFY):
            served_ids = {
                r.entry.id for r in decision.context
            } | ({decision.memory.id} if decision.memory else set())
            served_attributes = {
                (r.entry.metadata or {}).get("attribute")
                for r in decision.context
            } | (
                {(decision.memory.metadata or {}).get("attribute")}
                if decision.memory else set()
            )
            blocking = [
                item for item in evidence
                if item.score >= decision.confidence
                and item.entry.superseded_by not in served_ids
                and item.entry.id not in served_ids
                # An expired temporary override whose permanent default
                # is being served is resumption working as intended,
                # not a confusable neighbour.
                and (item.entry.metadata or {}).get("temporary_override_of")
                not in served_ids
                # A superseded earlier value of the very attribute being
                # served is that attribute's history (chain may pass
                # through intermediates), not a confusable neighbour
                # answering a different question.
                and not (
                    item.kind == "superseded"
                    and any(
                        isinstance(attr, str)
                        and attributes_match(
                            str((item.entry.metadata or {}).get("attribute") or ""),
                            attr,
                        )
                        for attr in served_attributes
                    )
                )
            ]
            if not blocking:
                return decision
            evidence = blocking
            decision = MemoryDecision(
                action=MemoryAction.NONE,
                query=decision.query,
                confidence=decision.confidence,
                diagnostic_context=(
                    decision.context + decision.diagnostic_context
                ),
                reason=decision.reason,
                reasons=decision.reasons,
            )
        # Expiry outranks supersession: a temporary rollout that expired
        # also superseded its predecessor, but expiry is why nothing
        # current remains.
        chosen = next(
            (item for item in evidence if item.kind in ("expired", "archived")),
            evidence[0],
        )
        entry = chosen.entry
        if chosen.kind == "archived":
            decision.reason = (
                "Matching memory is archived — no current memory applied."
            )
            lifecycle_reason = "archived memory matched but must not resolve"
        elif chosen.kind == "expired":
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
        self, query: str, results: list[RetrievalResult],
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> tuple[list[RetrievalResult], list[RetrievalResult], list[str]]:
        """Best hit plus candidates answering other parts of the query.

        VERIFY/REPLAY used to truncate context to the single best hit, so a
        compound question ("how often does on-call rotate and when is
        handover?") silently dropped the second attribute even though it
        was retrieved and eligible — and multi-session questions lost
        their second evidence session the same way (LongMemEval
        2026-12-28). A supporting candidate earns a slot when it is
        relevant to the query and *non-redundant* with what is already
        selected: similar candidates are the confusable/stale-shaped
        neighbours #95 pruned, dissimilar relevant candidates answer a
        different part of the question. An attribute the query names
        also earns a slot at a lower floor — the mention is evidence it
        answers part of the question. Candidates a newer similar
        candidate supersedes, duplicates of a selected attribute or
        session, and everything else move to diagnostic_context, never
        model-visible context (#95).
        """
        if not results:
            return [], [], []
        query_tokens = {
            t.lower() for t in re.findall(r"[a-z0-9][a-z0-9\-]*", query.lower())
        }
        superseded = (
            _superseded_similar(
                results, self._config, _query_entities(query), query
            )
            if intent == "current"
            else set()
        )
        context = [results[0]]
        context_tokens = [_entry_content_tokens(results[0].entry)]
        seen_attributes = {
            str((results[0].entry.metadata or {}).get("attribute") or "")
        }
        seen_sessions = {
            str((results[0].entry.metadata or {}).get("session_id") or "")
        }
        truncated = False
        diagnostic: list[RetrievalResult] = []
        # Supporting slots are scarce (max_context): consider
        # candidates by query relevance, not pool order — pool order
        # is composite score, where recency/confidence can put a
        # weakly relevant fresh memory ahead of the evidence.
        candidates = sorted(results[1:], key=_relevance, reverse=True)
        for result in candidates:
            attribute = str((result.entry.metadata or {}).get("attribute") or "")
            session = str((result.entry.metadata or {}).get("session_id") or "")
            attribute_named = bool(attribute) and any(
                token in query_tokens
                for token in attribute.split() if len(token) > 2
            )
            # Marginal query coverage: tokens this candidate covers
            # that selected context does not. Similar wording with new
            # coverage is complementary evidence; similar wording
            # without it is a restatement/stale neighbour.
            query_content = content_tokens(query)
            covered = set().union(*context_tokens) if context_tokens else set()
            gain = (
                len(
                    (query_content & _entry_content_tokens(result.entry))
                    - covered
                )
                / len(query_content)
                if query_content
                else 0.0
            )
            # A candidate naming a query entity the selected context
            # does not cover answers another part of the question,
            # however similar its wording to a selected candidate.
            covered_entities = {
                _entity_key(e)
                for e in _query_entities(query)
                if any(
                    _entity_key(e)
                    in {_entity_key(t) for t in _entry_tokens(selected.entry)}
                    for selected in context
                )
            }
            adds_entity = any(
                _entity_key(e)
                in {_entity_key(t) for t in _entry_tokens(result.entry)}
                and _entity_key(e) not in covered_entities
                for e in _query_entities(query)
            )
            # Older candidate similar to a newer primary is the stale
            # value riding along as "support": prune it at the swap
            # similarity bar when the primary is at least as relevant
            # and the candidate adds neither coverage nor an entity.
            # Default temporal intent is current, so this applies
            # without an explicit current marker; previous/comparative
            # questions keep history. (Marker-only pruning left stale
            # support on unmarked current questions, while pruning
            # without the gain exemption cost multi-session evidence:
            # LongMemEval 2026-12-29.)
            older_similar_to_primary = (
                intent == "current"
                and gain < self._config.supporting_coverage_gain
                and not adds_entity
                and result.entry.effective_valid_from
                < results[0].entry.effective_valid_from
                and _relevance(results[0]) >= _relevance(result)
                and _jaccard(
                    _entry_content_tokens(result.entry), context_tokens[0]
                ) >= self._config.swap_jaccard
            )
            # Session-mates of a swapped-out primary are the same stale
            # statement in another turn: similar to the swapped-out
            # entry and older than the new primary, they stay diagnostic.
            swapped_tokens = [
                _entry_content_tokens(r.entry)
                for r in results
                if r.entry.id in (swapped_out or set())
            ]
            stale_session_mate = (
                bool(swapped_tokens)
                and result.entry.effective_valid_from
                < results[0].entry.effective_valid_from
                and any(
                    _jaccard(_entry_content_tokens(result.entry), tokens)
                    >= self._config.similar_jaccard
                    for tokens in swapped_tokens
                )
            )
            if (
                result.entry.id in superseded
                or result.entry.id in (swapped_out or set())
                or older_similar_to_primary
                or stale_session_mate
                or (attribute and attribute in seen_attributes)
                or (session and session in seen_sessions)
                or len(context) >= self._config.max_context
            ):
                diagnostic.append(result)
                continue
            redundant = any(
                _jaccard(_entry_content_tokens(result.entry), selected)
                >= self._config.supporting_redundancy_jaccard
                for selected in context_tokens
            )
            # Comparative questions need both temporal values. The
            # counterpart earns its slot on same-thing pair evidence
            # at the past-intent relevance floor — not on wording
            # redundancy with the primary, which a reworded update
            # lacks, and not at the supporting floor, which change
            # wording biases against one of the two values
            # (LongMemEval 2026-12-29: newer value at relevance 0.29,
            # pair Jaccard 0.052, dropped). Pair evidence is pair
            # similarity, or an ingestion restatement link on the
            # candidate: ingestion judged it an updated statement, and
            # the link target may be another turn of the older
            # statement than the retrieved primary.
            candidate_meta = result.entry.metadata or {}
            comparative_pair = (
                intent == "comparative"
                and result.entry.effective_valid_from
                != results[0].entry.effective_valid_from
                and result.entry.id not in (swapped_out or set())
                and _relevance(result)
                >= self._config.past_intent_relevance_floor
                and (
                    candidate_meta.get("restates")
                    or candidate_meta.get("restated_by")
                    or _similar_pair(
                        results[0], result, query, self._config,
                        _query_entities(query),
                    )
                )
            )
            if comparative_pair or (attribute_named
                and result.final_score >= self._config.attribute_relevance_floor) or (
                (
                    not redundant
                    or adds_entity
                    or gain >= self._config.supporting_coverage_gain
                )
                and _relevance(result) >= self._config.supporting_relevance_floor
            ):
                context.append(result)
                context_tokens.append(_entry_content_tokens(result.entry))
                seen_attributes.add(attribute)
                seen_sessions.add(session)
            else:
                diagnostic.append(result)
                if attribute_named:
                    truncated = True
        reasons: list[str] = []
        if swap_reason:
            reasons.append(swap_reason)
        if intent_reason:
            reasons.append(intent_reason)
        if intent == "comparative" and len(context) > 1:
            dates = sorted(
                r.entry.effective_valid_from.date().isoformat()
                for r in context
            )
            reasons.append(
                "comparative values labelled by valid_from date: "
                + ", ".join(dates)
            )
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
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        context, diagnostic, reasons = self._supporting_context(
            query, results, swap_reason=swap_reason, swapped_out=swapped_out,
            intent=intent, intent_reason=intent_reason,
        )
        updated = self._retriever.record_access(best.entry)
        best.entry = updated
        log.debug(
            "REPLAY  conf=%.2f  matched=%s  accesses=%d",
            best.decision_score, query_fingerprint(updated.query), updated.access_count,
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
        *, swap_reason: str | None = None,
        swapped_out: set[str] | None = None,
        intent: str = "current",
        intent_reason: str | None = None,
    ) -> MemoryDecision:
        context, diagnostic, reasons = self._supporting_context(
            query, results, swap_reason=swap_reason, swapped_out=swapped_out,
            intent=intent, intent_reason=intent_reason,
        )
        log.debug(
            "VERIFY  conf=%.2f  matched=%s  type=%s",
            best.decision_score, query_fingerprint(best.entry.query), best.entry.type.value,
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
