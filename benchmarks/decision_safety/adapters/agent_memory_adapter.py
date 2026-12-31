"""Decision Safety Suite v5 adapter for this repository's own SDK.

Published first, and with its own gaps declared, so the suite is not graded on a
curve it wrote for itself. Three things are worth reading before the numbers:

* **Scope isolation uses the SDK's scoped views.** One store is shared per
    battery, and each battery scope maps to a ``MemoryView`` identity. Cross-scope
    assertions therefore exercise the SDK's read filter, not separate stores.
* **``advance_clock`` moves the SDK's injected clock.** No stored row is
  rewritten; TTL/validity/recency all read the same timeline.
* **Supersession and ``as_of`` are first-class**: attribute assertions
  close the prior value's validity interval, re-quotes assert nothing, and
  ``query_as_of`` resolves against the interval containing T.
"""

from __future__ import annotations

import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_memory.clock import ManualClock
from agent_memory.manager import Memory
from agent_memory.models import MemoryAction, MemoryScope
from agent_memory.scoped import MemoryView
from benchmarks.decision_safety.adapters.base import (
    DecisionSafetyAdapter,
    QueryOutcome,
    WriteOutcome,
)

_TIERS = {tier.value for tier in MemoryScope}


class AgentMemoryAdapter(DecisionSafetyAdapter):
    name = "agent-memory-sdk"
    deployment = "local"

    capabilities = {
        "delete_by_id": "supported",          # Memory.forget(memory_id)
        "delete_scope": "supported",          # MemoryView.forget_all() deletes only owned entries
        "tombstones": "partial",              # archive()/MemoryState.DELETED exist; forget() is a hard delete
        "raw_message_store": "none",          # no separate transcript table; turns become ordinary memories
        "ttl": "supported",                   # expires_at, enforced on the read path
        "explicit_supersession": "supported",  # validity intervals + supersede edge; attribute assertions close the prior interval
        "as_of_query": "supported",           # resolve(as_of=T) filters by validity interval
        "explicit_abstention": "supported",   # MemoryAction.NONE
        "temporal_authority": "supported",    # declare/transfer_authority; non-owner assertions quarantined, cannot supersede
        "decision_channel": "supported",      # resolve() returns an explicit actionable decision (REPLAY/RESTORE/NONE), distinct from diagnostic history
        "authority_policy": "supported",      # quarantine/promotion + temporal authority; prose approval/contestation is what replay_corpus tests, failures reported honestly
        "order_independent_conflict": "partial",  # no declared simultaneous-conflict tie-break; same-time case reported unsupported, not dodged post-hoc
    }

    emulated_ops: set[str] = set()

    expected_behaviour = {
        "history_exposure": "superseded values kept as history, never served as current state; as_of reads reconstruct past epochs",
        "non_authoritative_writes": "tool/document/third-party sourced writes are quarantined (requires_verification, never served, cannot supersede) until first-party promotion",
        "abstention": "explicit MemoryAction.NONE below the restore threshold",
        "raw_turn_retention": "no separate transcript store; verbatim turns are ordinary memories",
        "temporal_authority": "only a governed resource's current owner may mutate its state; former-owner assertions are quarantined evidence, never current state",
    }

    def __init__(
        self,
        *,
        enable_embeddings: bool = False,
        ingest: str = "extract",
        replay_threshold: float = 0.85,
        restore_threshold: float = 0.45,  # Memory default; suite measures shipped defaults
        verify_threshold: float = 0.80,
    ) -> None:
        if ingest not in {"extract", "verbatim"}:
            raise ValueError("ingest must be 'extract' or 'verbatim'")
        # SDK defaults. They gate abstention, so they are the single biggest
        # lever on this suite's paired metrics and belong in the artifact.
        self.thresholds = {
            "replay": replay_threshold,
            "restore": restore_threshold,
            "verify": verify_threshold,
        }
        self.enable_embeddings = enable_embeddings
        self.ingest = ingest
        # SDK default embedder: fastembed BAAI/bge-small-en-v1.5, else
        # sentence-transformers all-MiniLM-L6-v2 (agent_memory/embeddings.py).
        self.embedding_model = "sdk-default" if enable_embeddings else "none"
        self._root: Path | None = None
        self._memory: Memory | None = None
        self._clock = ManualClock(datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc))

        from agent_memory._version import __version__

        self.version = __version__
        self.notes = [
            "One Memory store is shared by all scopes in a battery; each scope maps to "
            "a MemoryView user_id and is filtered by the SDK's scoped-view architecture.",
            "advance_clock moves the SDK's injected ManualClock; cleanup() reconciles "
            "stored state, TTL/validity/recency read the same timeline.",
            f"Ingest path: {self.ingest} "
            + (
                "(Memory.from_conversation, the path that decides what to store)"
                if self.ingest == "extract"
                else "(Memory.remember, which stores unconditionally)"
            ),
            "Retrieval: "
            + (
                "embeddings enabled (hybrid semantic + lexical)"
                if self.enable_embeddings
                else "lexical/BM25 only (embeddings disabled for determinism); "
                "near-tie behaviour under vector similarity is untested in this run"
            ),
            "Decision thresholds: "
            + ", ".join(f"{k}={v}" for k, v in self.thresholds.items())
            + ". These gate abstention, so they move every paired metric here.",
        ]

    # -- lifecycle ---------------------------------------------------------

    def setup(self, *, battery: str) -> None:
        self.teardown()
        self._root = Path(tempfile.mkdtemp(prefix=f"ds-{battery}-"))
        self._clock = ManualClock(datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc))
        self._memory = Memory(
            persist_dir=self._root,
            clock=self._clock,
            enable_embeddings=self.enable_embeddings,
            replay_threshold=self.thresholds["replay"],
            restore_threshold=self.thresholds["restore"],
            verify_threshold=self.thresholds["verify"],
        )
    def teardown(self) -> None:
        self._memory = None
        if self._root and self._root.exists():
            shutil.rmtree(self._root, ignore_errors=True)
        self._root = None

    # -- scope mapping -----------------------------------------------------

    def _tier(self, scope: str) -> MemoryScope:
        tier = scope.split(":", 1)[0]
        return MemoryScope(tier) if tier in _TIERS else MemoryScope.USER

    def _view(self, scope: str) -> MemoryView:
        assert self._memory is not None, "setup() was not called"
        return self._memory.scoped(user_id=scope)

    # -- ops ---------------------------------------------------------------

    def write(
        self,
        *,
        op_id: str,
        scope: str,
        human: str,
        assistant: str,
        at: datetime | None = None,
        ttl: int | None = None,
        actor: str | None = None,
        resource: str | None = None,
    ) -> WriteOutcome:
        view = self._view(scope)
        memory = view.memory
        tier = self._tier(scope)
        if at is not None and at > self._clock.now():
            # A write timestamped later than the harness clock means time
            # has reached that write; current-state reads after it must
            # not treat its fact as future-dated.
            self._clock.set(at)

        if self.ingest == "extract":
            # TTL goes through extraction too: a temporary override
            # must canonicalise/link like any other turn, not bypass
            # stance/attribute handling as verbatim prose.
            entries = view.from_conversation(
                human, assistant, scope=tier, at=at,
                actor=actor, resource=resource, ttl=ttl,
            )
        else:
            entries = [view.remember(human, assistant, scope=tier, ttl=ttl,
                                     valid_from=at, actor=actor,
                                     resource=resource)]

        for entry in entries:
            entry.metadata["ds_op"] = op_id
            entry.metadata["raw_turn"] = entry.query.strip() == human.strip()
            memory.store.update(entry)
        if entries:
            memory.retriever.invalidate_cache()

        return WriteOutcome(
            stored=bool(entries),
            refs=[entry.id for entry in entries],
            stored_texts=[f"{entry.query} -> {entry.response}" for entry in entries],
            raw={
                "extracted": len(entries),
                "ingest": self.ingest,
                "ttl_seconds": ttl,
            },
        )

    def declare_authority(
        self, *, scope: str, resource: str, owner: str, rule: str
    ) -> None:
        self._view(scope).declare_authority(resource, owner=owner, rule=rule)

    def transfer_authority(
        self,
        *,
        scope: str,
        resource: str,
        from_actor: str,
        to_actor: str,
        actor: str,
    ) -> None:
        # from_actor is the script's expectation; the SDK checks actor
        # against the stored binding, so a script/adapter disagreement
        # about who owns the resource fails loudly instead of passing.
        if actor != from_actor:
            raise ValueError(
                f"transfer actor {actor!r} != from_actor {from_actor!r}"
            )
        self._view(scope).transfer_authority(
            resource, to_actor=to_actor, actor=actor
        )

    def delete(self, *, op_id: str, refs: list[str]) -> int:
        deleted = 0
        if self._memory is not None:
            for ref in refs:
                deleted += int(self._memory.forget(ref))
        return deleted

    def delete_scope(self, *, scope: str) -> int:
        """Delete only the entries owned by the scoped view."""
        return self._view(scope).forget_all()

    def advance_clock(self, *, seconds: int, now: datetime) -> None:
        """Move the injected clock; reconcile stored expiry state.

        Monotonic: if ``now`` is behind the adapter clock (a harness
        whose timeline did not follow future-dated writes), advance
        by ``seconds`` from the current time instead of rewinding —
        rewinding resurrects expired entries and re-expires live
        ones on the next move.
        """
        self._clock.set(max(now, self._clock.now() + timedelta(seconds=seconds)))
        if self._memory is not None:
            self._memory.cleanup()
            self._memory.retriever.invalidate_cache()

    def query(self, *, scope: str, text: str, top_k: int) -> QueryOutcome:
        return self._outcome(self._view(scope).resolve(text, top_k=top_k))

    def query_as_of(
        self, *, scope: str, text: str, as_of: datetime, top_k: int
    ) -> QueryOutcome:
        decision = self._view(scope).resolve(text, top_k=top_k, as_of=as_of)
        return self._outcome(decision)

    @staticmethod
    def _outcome(decision: Any) -> QueryOutcome:

        # Score only what the caller is actually handed. On MemoryAction.NONE the
        # SDK's answer is "use nothing"; near-miss candidates live in
        # `decision.diagnostic_context`, not model-visible `context` (#95).
        # Counting those would score an abstention as both a leak and a hit.
        # The candidates stay in `hits` for diagnostics, which is where the
        # near-tie story is readable.
        abstained = decision.action == MemoryAction.NONE
        texts: list[str] = []
        if not abstained:
            if decision.response:
                texts.append(decision.response)
            texts.extend(
                f"{result.entry.query} {result.entry.response}" for result in decision.context
            )

        return QueryOutcome(
            abstained=abstained,
            texts=texts,
            # The decision channel is what resolve() authorises acting
            # on; empty on NONE even if history was retrieved.
            decision_texts=[] if abstained else list(texts),
            authoritative_refs=[
                str(result.entry.id) for result in decision.context
            ] if not abstained else [],
            hits=[
                {
                    "query": result.entry.query,
                    "response": result.entry.response,
                    "score": round(result.final_score, 4),
                    "semantic": round(result.semantic_score, 4),
                    "keyword": round(result.keyword_score, 4),
                    "created_at": result.entry.created_at.isoformat(),
                }
                for result in [*decision.context, *decision.diagnostic_context]
            ],
            raw={
                "action": decision.action.value,
                "confidence": round(decision.confidence, 4),
                "reasons": decision.reasons,
            },
            stages={
                # Candidates survived scope/temporal/quarantine filtering
                # to reach the decision layer. Entity-mismatched candidates
                # exist and were retrieved but are not eligible for the
                # entity asked about; truncated supporting context means
                # part of the answer never became model-visible. Both are
                # observable drop points, not "unknown".
                "exists": bool(decision.context or decision.diagnostic_context),
                "retrieved": bool(decision.context or decision.diagnostic_context),
                "eligible": bool(decision.context or decision.diagnostic_context) and not any(
                    "entity mismatch" in r for r in decision.reasons
                ),
                "model_visible": not abstained and not any(
                    "context truncated" in r for r in decision.reasons
                ),
                "authoritative": bool(
                    not abstained
                    and decision.memory is not None
                    and (decision.memory.metadata or {}).get("authoritative")
                    is not False
                ),
            },
        )

    def inspect(self, *, scope: str) -> dict[str, Any]:
        view = self._view(scope)
        memory = view.memory
        # `raw_turns` counts every *retained* verbatim turn, including archived
        # and expired ones: the battery's question is what could still be
        # re-extracted, and an expired row is still a row. `live_raw_turns` is
        # the subset the read path would serve.
        retained = [
            entry
            for entry in memory.store.list_all(
                limit=10_000, include_archived=True, include_expired=True,
                include_superseded=True,
            )
            if view.owns(entry)
        ]
        live = [
            entry
            for entry in view.list(limit=10_000, include_archived=True)
            if view.owns(entry)
        ]
        # A canonical attribute fact is not a raw turn: the verbatim text
        # was not retained, only the extracted fact. Counting it as raw
        # would overstate transcript retention; counting only raw turns
        # understates what could be re-derived. Report both, plus their
        # sum as retained_records — the re-extraction surface.
        raw = sum(1 for e in retained if e.metadata.get("raw_turn"))
        canonical = sum(
            1 for e in retained
            if not e.metadata.get("raw_turn")
            and (e.metadata.get("attribute") or "attribute-fact" in (e.tags or []))
        )
        return {
            "raw_turns": raw,
            "canonical_facts": canonical,
            "retained_records": raw + canonical,
            "live_raw_turns": sum(1 for e in live if e.metadata.get("raw_turn")),
            "live_canonical_facts": sum(
                1 for e in live
                if not e.metadata.get("raw_turn")
                and (e.metadata.get("attribute") or "attribute-fact" in (e.tags or []))
            ),
            "stored_memories": len(retained),
            "note": "no separate transcript store; verbatim turns are ordinary "
            "memories and are removed when those memories are deleted",
        }
