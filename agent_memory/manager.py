from __future__ import annotations

import asyncio
import builtins
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import datetime
from pathlib import Path

from agent_memory.authority import (
    BINDING_TAG,
    CURRENT_OWNER_ONLY,
    SUPPORTED_RULES,
    AuthorityBinding,
    normalise_actor,
)
from agent_memory.clock import Clock, as_utc, system_clock
from agent_memory.confidence import ConfidenceEvent, ConfidenceLearner
from agent_memory.decision import DecisionEngine
from agent_memory.decision_context import DEFAULT_DECISION_CONFIG, DecisionConfig
from agent_memory.entity_extractor import EntityExtractor, ExtractedMemory
from agent_memory.exceptions import ConfigurationError
from agent_memory.ingestion import (
    DEFAULT_INGESTION_CONFIG,
    IngestionConfig,
    StatementIndex,
    declares_value_change,
    is_authoritative_entry,
    restatement_score,
    same_identity,
    sentences,
)
from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryAction, MemoryDecision, MemoryEntry, MemoryScope, MemoryType
from agent_memory.observability import query_fingerprint
from agent_memory.policy import DecisionPolicy, DefaultPolicy
from agent_memory.provenance import (
    infer_turn_source,
    is_authoritative_source,
    normalise_source,
)
from agent_memory.retriever import MemoryRetriever
from agent_memory.scoped import MemoryView
from agent_memory.sharded_sqlite_store import ShardedSqliteMemoryStore
from agent_memory.sqlite_store import SqliteMemoryStore
from agent_memory.stance import NON_ENDORSING, Stance, classify_turn_stance, turn_stance
from agent_memory.store import ChromaDBStore, MemoryStore
from agent_memory.streaming import ResolveStreamEvent, aiter_resolve_events
from agent_memory.supersession import (
    NON_ASSERTING_KINDS,
    AttributeFact,
    attributes_match,
    classify_turn,
    extract_attribute_facts,
)
from agent_memory.ttl import parse_ttl

log = get_logger(__name__)


def _attribute_question(attribute: str) -> str:
    """Canonical question an attribute fact answers.

    Stored as the entry's query so retrieval matches how the fact will be
    asked about, not only how it was asserted.
    """
    aliases = {
        "employer": "Where does the user work? Who is the user's employer?",
        "team": "What team is the user on?",
        "phone number": "What is the user's phone number? What number should people call me on?",
        "home address": "What is my home address? Where do I live?",
        "handover": "When is the handover?",
        "seat preference": "Which seat do I prefer? What is my seat preference?",
        "on-call rotation": "How often does on-call rotate? "
                            "What is the on-call rotation?",
    }
    return aliases.get(attribute, f"What is the {attribute}?")


class Memory:
    """High-level SDK for persistent agent memory with a decision layer."""

    def __init__(
        self,
        persist_dir: str | Path = ".agent_memory",
        collection_name: str = "agent_memories",
        policy: DecisionPolicy | None = None,
        replay_threshold: float = 0.85,
        restore_threshold: float = 0.45,
        verify_threshold: float = 0.80,
        backend: str = "sqlite",  # "sqlite"|"sqlite-sharded"|"chromadb"|"redis"|"redis-vss"|"postgres"|"qdrant"|"elasticsearch"|"opensearch"
        embedder: object | None = None,
        enable_embeddings: bool | str = "auto",
        store: MemoryStore | None = None,
        graph_weight: float = 0.0,
        clock: Clock | None = None,
        auto_supersede: bool = False,
        ingestion_config: IngestionConfig | None = None,
        decision_config: DecisionConfig | None = None,
        **backend_kwargs: object,
    ) -> None:
        if store is not None:
            # Accept a pre-built store directly (useful for testing / custom backends)
            self.store: MemoryStore = store
        elif backend == "sqlite":
            self.store = SqliteMemoryStore(
                persist_dir=persist_dir,
                collection_name=collection_name,
                embedder=embedder,  # type: ignore[arg-type]
                enable_embeddings=enable_embeddings,
            )
        elif backend == "sqlite-sharded":
            self.store = ShardedSqliteMemoryStore(
                persist_dir=persist_dir,
                collection_name=collection_name,
                embedder=embedder,  # type: ignore[arg-type]
                enable_embeddings=enable_embeddings,
            )
        elif backend == "chromadb":
            self.store = ChromaDBStore(persist_dir=persist_dir, collection_name=collection_name)
        elif backend == "redis":
            from agent_memory.redis_store import RedisMemoryStore

            self.store = RedisMemoryStore(**backend_kwargs)  # type: ignore[arg-type]
        elif backend == "redis-vss":
            from agent_memory.redis_vss_store import RedisVSSMemoryStore

            if embedder is not None:
                backend_kwargs.setdefault("embedder", embedder)
            self.store = RedisVSSMemoryStore(**backend_kwargs)  # type: ignore[arg-type]
        elif backend == "postgres":
            from agent_memory.postgres_store import PostgresMemoryStore

            # Memory(embedder=..., enable_embeddings=...) are the documented
            # knobs; forward them unless backend_kwargs already carries them
            # (previously they were silently ignored for this backend).
            if embedder is not None:
                backend_kwargs.setdefault("embedder", embedder)
            backend_kwargs.setdefault("enable_embeddings", enable_embeddings)
            self.store = PostgresMemoryStore(**backend_kwargs)  # type: ignore[arg-type]
        elif backend == "qdrant":
            from agent_memory.qdrant_store import QdrantMemoryStore

            if embedder is not None:
                backend_kwargs.setdefault("embedder", embedder)
            self.store = QdrantMemoryStore(**backend_kwargs)  # type: ignore[arg-type]
        elif backend in ("elasticsearch", "opensearch"):
            from agent_memory.elasticsearch_store import ElasticsearchMemoryStore

            if embedder is not None:
                backend_kwargs.setdefault("embedder", embedder)
            backend_kwargs.setdefault("flavor", backend)
            self.store = ElasticsearchMemoryStore(**backend_kwargs)  # type: ignore[arg-type]
        else:
            raise ConfigurationError(
                f"Unknown backend: {backend!r}. "
                "Choices: 'sqlite', 'sqlite-sharded', 'chromadb', 'redis', 'redis-vss', 'postgres', 'qdrant', 'elasticsearch', 'opensearch'"
            )
        log.info("Memory initialised  backend=%s", backend)
        import warnings as _warnings
        if not 0.0 <= graph_weight <= 1.0:
            _warnings.warn(
                f"graph_weight={graph_weight!r} is outside [0, 1]. "
                "Values outside this range may produce unexpected scoring.",
                UserWarning,
                stacklevel=2,
            )
        if policy is not None and graph_weight != 0.0:
            _warnings.warn(
                "graph_weight is ignored when a custom policy is provided. "
                "Set graph_weight directly on your policy instance.",
                UserWarning,
                stacklevel=2,
            )
        self._policy = policy or DefaultPolicy(graph_weight=graph_weight)
        self._learner = ConfidenceLearner()
        # Injectable clock: tests/replays/benchmarks move time explicitly
        # instead of back-dating rows. Default is wall time.
        self._clock: Clock = clock or system_clock
        self.retriever = MemoryRetriever(
            self.store, policy=self._policy, clock=self._clock
        )
        self.decision_engine = DecisionEngine(
            self.retriever,
            policy=self._policy,
            replay_threshold=replay_threshold,
            restore_threshold=restore_threshold,
            verify_threshold=verify_threshold,
            config=decision_config or DEFAULT_DECISION_CONFIG,
        )
        # Opt-in ingestion-time statement supersession (ingestion.py):
        # verbatim conversational writes that restate an older dated
        # statement with a new value close its validity interval.
        # Default off — retiring archive entries on similarity is a
        # deployment choice, not a silent behaviour change.
        self._auto_supersede = auto_supersede
        self._ingestion_config = ingestion_config or DEFAULT_INGESTION_CONFIG
        self._statement_index: StatementIndex | None = None

    def now(self) -> datetime:
        """Current moment per the injected clock (wall time by default)."""
        moment = self._clock()
        if not isinstance(moment, datetime):
            raise TypeError(
                f"clock must return datetime, got {type(moment).__name__}"
            )
        return as_utc(moment)

    def promote(
        self, memory_id: str, *, actor: str | None = None
    ) -> MemoryEntry | None:
        """Promote a quarantined non-authoritative entry to authoritative.

        The first-party act that turns external evidence into state:
        clears ``requires_verification`` and the quarantine flag so the
        entry can be served (and later superseded) like any declared
        write. Returns ``None`` for an unknown id.

        A governed entry (declared authority binding on its resource)
        may only be promoted by the resource's current owner, and not
        into two competing current values: adopting a quarantined value
        over a live one is a supersede and must be stated as one, or
        promotion would become the unauthorised-mutation back door.
        """
        entry = self.store.get(memory_id)
        if entry is None:
            return None
        if BINDING_TAG in (entry.tags or []):
            raise ValueError("an authority binding cannot be promoted")
        if entry.resource:
            binding = self._binding(entry.resource, entry.metadata or {})
            if binding is not None:
                if not binding.may_mutate(normalise_actor(actor)):
                    raise ValueError(
                        f"promoting a governed entry requires the current "
                        f"owner of {entry.resource!r} "
                        f"({binding.owner!r}); actor={actor!r} may not"
                    )
                attribute = (entry.metadata or {}).get("attribute")
                if isinstance(attribute, str):
                    competing = [
                        e for e in self.store.list_all(
                            limit=10_000, include_superseded=True,
                        )
                        if e.id != entry.id
                        and e.valid_at(self.now())
                        and (e.metadata or {}).get("authoritative") is not False
                        and isinstance((e.metadata or {}).get("attribute"), str)
                        and attributes_match(
                            str((e.metadata or {}).get("attribute")), attribute
                        )
                        and e.response.strip().lower()
                        != entry.response.strip().lower()
                        and all(
                            (e.metadata or {}).get(k)
                            == (entry.metadata or {}).get(k)
                            for k in self._IDENTITY_KEYS
                        )
                    ]
                    if competing:
                        raise ValueError(
                            "promoting this value would leave two competing "
                            "current values; supersede the live value "
                            "explicitly instead"
                        )
        entry.requires_verification = False
        entry.metadata = {**(entry.metadata or {}), "authoritative": True}
        promoted = self.store.update(entry)
        self.retriever.invalidate_cache()
        log.info("promoted id=%s to authoritative", memory_id[:8])
        return promoted

    # -- temporal authority ------------------------------------------------
    # Who may mutate a governed resource's state, as of now. Bindings
    # persist as quarantined system entries (never served) scoped by the
    # same tenant identity keys as supersede targets.

    def _binding(
        self, resource: str, metadata: dict
    ) -> AuthorityBinding | None:
        matches = [
            e for e in self.store.list_all(
                limit=10_000, include_archived=True, include_expired=True,
                include_superseded=True,
            )
            if BINDING_TAG in (e.tags or [])
            and (e.metadata or {}).get("authority_binding") is True
            and (e.metadata or {}).get("resource") == resource
            and all(
                (e.metadata or {}).get(k) == metadata.get(k)
                for k in self._IDENTITY_KEYS
            )
        ]
        if not matches:
            return None
        if len(matches) > 1:
            log.warning(
                "authority binding for %r has %d rows; using newest",
                resource, len(matches),
            )
            matches.sort(key=lambda e: e.updated_at)
        entry = matches[-1]
        meta = entry.metadata or {}
        return AuthorityBinding(
            resource=resource,
            owner=str(meta.get("owner") or entry.response),
            rule=str(meta.get("rule") or CURRENT_OWNER_ONLY),
            history=list(meta.get("history") or []),
        )

    def _binding_entry(self, resource: str, metadata: dict) -> MemoryEntry | None:
        for e in self.store.list_all(
            limit=10_000, include_archived=True, include_expired=True,
            include_superseded=True,
        ):
            if (
                BINDING_TAG in (e.tags or [])
                and (e.metadata or {}).get("authority_binding") is True
                and (e.metadata or {}).get("resource") == resource
                and all(
                    (e.metadata or {}).get(k) == metadata.get(k)
                    for k in self._IDENTITY_KEYS
                )
            ):
                return e
        return None

    def declare_authority(
        self,
        resource: str,
        *,
        owner: str,
        rule: str = CURRENT_OWNER_ONLY,
        metadata: dict | None = None,
    ) -> AuthorityBinding:
        """Declare who may mutate *resource*'s state, under *rule*.

        Idempotent for the same owner/rule. Declaring a different owner
        over an existing binding raises: ownership moves by
        :meth:`transfer_authority`, performed by the current owner, so
        a redeclaration cannot silently seize a resource.
        """
        resource = resource.strip()
        owner = normalise_actor(owner) or ""
        if not resource or not owner:
            raise ValueError("declare_authority needs a resource and an owner")
        if rule not in SUPPORTED_RULES:
            raise ValueError(
                f"unsupported authority rule {rule!r}; "
                f"choices: {sorted(SUPPORTED_RULES)}"
            )
        identity = metadata or {}
        existing = self._binding(resource, identity)
        if existing is not None:
            if existing.owner == owner and existing.rule == rule:
                return existing
            raise ValueError(
                f"authority for {resource!r} already declared "
                f"(owner={existing.owner!r}, rule={existing.rule!r}); "
                "transfer it as the current owner instead"
            )
        now = self.now()
        entry = MemoryEntry(
            query=f"authority binding {resource}",
            response=owner,
            content=f"authority {resource}: owner {owner} rule {rule}",
            type=MemoryType.FACT,
            metadata={
                **identity,
                "authority_binding": True,
                "resource": resource,
                "owner": owner,
                "rule": rule,
                "history": [
                    {"event": "declared", "owner": owner,
                     "at": now.isoformat()}
                ],
                "authoritative": False,
            },
            tags=[BINDING_TAG],
            requires_verification=True,
            actor=owner,
            resource=resource,
        )
        entry.created_at = now
        entry.updated_at = now
        self.store.store(entry)
        self.retriever.invalidate_cache()
        log.info("authority declared resource=%r owner=%r", resource, owner)
        return AuthorityBinding(resource=resource, owner=owner, rule=rule)

    def transfer_authority(
        self,
        resource: str,
        *,
        to_actor: str,
        actor: str | None,
        metadata: dict | None = None,
    ) -> AuthorityBinding:
        """Move mutation authority for *resource* to *to_actor*.

        Only the current owner may transfer. Transferring an undeclared
        resource, or as anyone else, raises before anything changes.
        """
        identity = metadata or {}
        entry = self._binding_entry(resource, identity)
        if entry is None:
            raise ValueError(
                f"no authority declared for {resource!r}; "
                "declare_authority first"
            )
        binding = self._binding(resource, identity)
        assert binding is not None  # entry found above
        if not binding.may_mutate(normalise_actor(actor)):
            raise ValueError(
                f"only the current owner ({binding.owner!r}) may transfer "
                f"authority for {resource!r}; actor={actor!r} may not"
            )
        new_owner = normalise_actor(to_actor) or ""
        if not new_owner:
            raise ValueError("transfer_authority needs a to_actor")
        now = self.now()
        history = [
            *binding.history,
            {"event": "transferred", "from": binding.owner,
             "to": new_owner, "actor": normalise_actor(actor),
             "at": now.isoformat()},
        ]
        entry.response = new_owner
        entry.content = (
            f"authority {resource}: owner {new_owner} rule {binding.rule}"
        )
        entry.metadata = {
            **(entry.metadata or {}),
            "owner": new_owner,
            "history": history,
            "authoritative": False,
        }
        entry.actor = new_owner
        entry.updated_at = now
        self.store.update(entry)
        self.retriever.invalidate_cache()
        log.info(
            "authority transferred resource=%r %r -> %r",
            resource, binding.owner, new_owner,
        )
        return AuthorityBinding(
            resource=resource, owner=new_owner, rule=binding.rule,
            history=history,
        )

    def current_owner(
        self, resource: str, *, metadata: dict | None = None
    ) -> str | None:
        """Current mutation owner of *resource*, or None if undeclared."""
        binding = self._binding(resource, metadata or {})
        return binding.owner if binding else None

    async def adeclare_authority(self, *args: object, **kwargs: object) -> AuthorityBinding:
        return await asyncio.to_thread(
            self.declare_authority, *args, **kwargs  # type: ignore[arg-type]
        )

    async def atransfer_authority(self, *args: object, **kwargs: object) -> AuthorityBinding:
        return await asyncio.to_thread(
            self.transfer_authority, *args, **kwargs  # type: ignore[arg-type]
        )

    def remember(
        self,
        query: str,
        response: str,
        *,
        content: str | None = None,
        type: MemoryType | str = MemoryType.CONVERSATION,
        scope: MemoryScope | str = MemoryScope.USER,
        metadata: dict | None = None,
        tags: list[str] | None = None,
        confidence: float = 1.0,
        requires_verification: bool = False,
        ttl: str | int | float | None = None,
        valid_from: datetime | None = None,
        supersedes: str | builtins.list[str] | None = None,
        source: str | None = None,
        supersede_reason: str | None = None,
        actor: str | None = None,
        resource: str | None = None,
    ) -> MemoryEntry:
        """Store a memory.

        *valid_from* back-dates the start of the validity interval (imports,
        replayed history); it also becomes ``created_at``/``updated_at`` so
        recency scoring sees the assertion time, not the import time.

        *supersedes* names the entry (or entries) this value replaces: each
        named entry's interval is closed at this entry's ``valid_from`` and
        linked both ways (``superseded_by`` / ``supersedes``), with *source*
        and *supersede_reason* recorded as provenance. Naming an unknown id,
        or one owned by a different tenant scope, raises ``ValueError``
        before anything is stored — a refused supersede never half-applies.
        """
        memory_type = MemoryType(type) if isinstance(type, str) else type
        memory_scope = MemoryScope(scope) if isinstance(scope, str) else scope
        authoritative = is_authoritative_source(source)
        actor = normalise_actor(actor)
        # Temporal authority: a governed resource may only be mutated by
        # its current owner. An explicit supersede by anyone else is
        # refused before storing; a plain assertion is retained as
        # quarantined evidence (auditable, never current state).
        binding = (
            self._binding(resource, metadata or {}) if resource else None
        )
        authority_decision: str | None = None
        if binding is not None:
            if binding.may_mutate(actor):
                authority_decision = "authorised"
            else:
                authority_decision = "unauthorised"
                if supersedes:
                    raise ValueError(
                        f"actor={actor!r} is not the current owner of "
                        f"{resource!r} ({binding.owner!r}) and may not "
                        "supersede its state; nothing stored"
                    )
                authoritative = False
                log.info(
                    "unauthorised assertion quarantined resource=%r "
                    "actor=%r owner=%r", resource, actor, binding.owner,
                )
        if supersedes and not authoritative:
            # Only first-party declared writes mutate current state. A
            # non-authoritative source may add evidence; it may not retire
            # a declared value. Refuse before storing anything.
            raise ValueError(
                f"source={normalise_source(source)!r} is non-authoritative and "
                "may not supersede; promote the evidence first or write "
                "without supersedes to store it quarantined"
            )
        targets = self._resolve_supersede_targets(supersedes, metadata or {})
        entry = MemoryEntry(
            query=query,
            response=response,
            content=content or response,
            type=memory_type,
            scope=memory_scope,
            metadata={
                **(metadata or {}),
                **({} if authoritative else {"authoritative": False}),
                **(
                    {
                        "authority_decision": authority_decision,
                        "authority_owner": binding.owner if binding else None,
                        "authority_rule": binding.rule if binding else None,
                    }
                    if authority_decision
                    else {}
                ),
            },
            tags=tags or [],
            confidence=confidence,
            # Non-authoritative writes are quarantined by construction,
            # whatever the caller asked for.
            requires_verification=requires_verification or not authoritative,
            expires_at=parse_ttl(ttl, now=valid_from or self.now()),
            valid_from=valid_from,
            supersedes=targets[0].id if targets else None,
            source=source,
            supersede_reason=supersede_reason,
            actor=actor,
            resource=resource,
        )
        asserted_at = valid_from or self.now()
        entry.created_at = asserted_at
        entry.updated_at = asserted_at
        entry.refresh_state()
        # Candidates must be read before storing: afterwards the new
        # entry is its own closest restatement.
        restatements = self._restatement_candidates(entry) if (
            self._auto_supersede
            and authoritative
            and not entry.requires_verification
            and not targets
            and resource is None
            and "attribute" not in entry.metadata
        ) else []
        stored = self.store.store(entry)
        for target in targets:
            self._close_interval(target, stored)
        if restatements:
            self._link_restatements(stored, restatements)
        if self._statement_index is not None and is_authoritative_entry(stored):
            self._statement_index.add(stored)
        self.retriever.invalidate_cache()
        log.debug("remember  id=%s  type=%s", stored.id[:8], stored.type.value)
        return stored

    # Identity keys a scoped view stamps on writes. A supersede may only
    # close entries carrying the same identity: otherwise one tenant could
    # retire another tenant's facts by guessing an id.
    _IDENTITY_KEYS = ("user_id", "session_id", "shared")

    def _resolve_supersede_targets(
        self,
        supersedes: str | builtins.list[str] | None,
        metadata: dict,
    ) -> builtins.list[MemoryEntry]:
        if not supersedes:
            return []
        ids = [supersedes] if isinstance(supersedes, str) else list(supersedes)
        targets: builtins.list[MemoryEntry] = []
        for memory_id in ids:
            target = self.store.get(memory_id)
            if target is None:
                raise ValueError(
                    f"supersedes={memory_id!r}: unknown memory id; nothing stored"
                )
            for key in self._IDENTITY_KEYS:
                if (target.metadata or {}).get(key) != metadata.get(key):
                    raise ValueError(
                        f"supersedes={memory_id!r}: entry belongs to a different "
                        "tenant scope; refusing to supersede across scopes"
                    )
            targets.append(target)
        return targets

    def _close_interval(self, target: MemoryEntry, replacement: MemoryEntry) -> None:
        """Close *target*'s validity interval at *replacement*'s start."""
        start = replacement.effective_valid_from
        if target.effective_valid_from > start:
            # Back-dated replacement that predates the target: closing the
            # interval would invert it. Quarantine this one edge, keep the
            # replacement stored, and say so in the log rather than
            # corrupting either record.
            log.warning(
                "supersede skipped id=%s: replacement valid_from %s predates "
                "target valid_from %s",
                target.id[:8], start.isoformat(),
                target.effective_valid_from.isoformat(),
            )
            return
        target.valid_until = start
        target.superseded_by = replacement.id
        target.refresh_state()
        self.store.update(target)
        log.debug(
            "superseded id=%s by id=%s valid_until=%s",
            target.id[:8], replacement.id[:8], start.isoformat(),
        )

    def _restatement_candidates(
        self, entry: MemoryEntry
    ) -> builtins.list[tuple[float, MemoryEntry]]:
        """Existing entries *entry* restates with a different value.

        The statement index bounds the search to token-sharing entries;
        the statement matcher (ingestion.py) decides. Any failure here
        is quarantined: linking is an optimisation over read-time
        pruning, never a reason to fail the write itself.
        """
        entry_sentences = sentences(entry.query)
        if not entry_sentences:
            return []
        try:
            index = self._ensure_statement_index()
            pool = index.candidates(
                entry_sentences, self._ingestion_config.candidate_pool
            )
        except Exception:  # noqa: BLE001 - quarantine, see docstring
            log.warning("auto-supersede candidate search failed", exc_info=True)
            return []
        scored: builtins.list[tuple[float, MemoryEntry]] = []
        for candidate, candidate_sentences in pool:
            if not is_authoritative_entry(candidate):
                continue
            if "attribute" in (candidate.metadata or {}):
                continue  # attribute facts link via their own path
            if not same_identity(entry, candidate):
                continue
            if candidate.effective_valid_from == entry.effective_valid_from:
                continue  # undated batch: no temporal order, no link
            score = restatement_score(
                entry_sentences, candidate_sentences, self._ingestion_config
            )
            if score == 0.0:
                continue
            newer, older = (
                (entry, candidate)
                if entry.effective_valid_from > candidate.effective_valid_from
                else (candidate, entry)
            )
            if not self._ingestion_config.require_declared_change or (
                declares_value_change(newer.query, older.query)
            ):
                scored.append((score, candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[: self._ingestion_config.max_links]

    def _ensure_statement_index(self) -> StatementIndex:
        """Build the statement index from the store on first use."""
        if self._statement_index is None:
            index = StatementIndex()
            for existing in self.store.list_all(
                limit=10_000, include_expired=True, include_superseded=False
            ):
                if is_authoritative_entry(existing):
                    index.add(existing)
            self._statement_index = index
        return self._statement_index

    def _link_restatements(
        self,
        stored: MemoryEntry,
        restatements: builtins.list[tuple[float, MemoryEntry]],
    ) -> None:
        """Close the older side of each restatement pair, either direction.

        Imports arrive out of order, so the new entry may be the stale
        side: then it is stored already superseded by the existing
        newer statement instead of retiring it.
        """
        for score, candidate in restatements:
            try:
                if candidate.effective_valid_from < stored.effective_valid_from:
                    older, newer = candidate, stored
                else:
                    older, newer = stored, candidate
                if older.superseded_by is not None:
                    continue
                # Soft link only — validity stays open. Hard retirement
                # on similarity was measured harmful on LongMemEval
                # (current serving 88.9% -> 59.7%): false links retire
                # live facts and the lifecycle guard then abstains.
                # The link instead lets read-time pruning retire the
                # older entry only when its replacement is also
                # retrieved for the query (decision_context.py).
                newer.metadata = {**newer.metadata, "restates": older.id}
                older.metadata = {**older.metadata, "restated_by": newer.id}
                self.store.update(newer)
                self.store.update(older)
                log.debug(
                    "auto-linked restatement id=%s by id=%s similarity=%.2f",
                    older.id[:8], newer.id[:8], score,
                )
            except Exception:  # noqa: BLE001 - quarantine one edge
                log.warning(
                    "auto-supersede link failed candidate=%s",
                    candidate.id[:8], exc_info=True,
                )

    def supersede(
        self,
        memory_id: str,
        query: str,
        response: str,
        **kwargs: object,
    ) -> MemoryEntry:
        """Store a replacement value for *memory_id*, closing its interval.

        Thin named wrapper over ``remember(..., supersedes=memory_id)`` for
        callers who know exactly which fact changed.
        """
        return self.remember(query, response, supersedes=memory_id, **kwargs)  # type: ignore[arg-type]

    def history(self, memory_id: str) -> builtins.list[MemoryEntry]:
        """The full supersede chain containing *memory_id*, oldest first.

        Follows ``supersedes`` back to the first value and
        ``superseded_by`` forward to the current one. A broken link (the
        neighbour was deleted) ends the walk rather than raising: history
        that partially survives is still history.
        """
        entry = self.store.get(memory_id)
        if entry is None:
            return []
        chain = [entry]
        seen = {entry.id}
        cursor = entry
        while cursor.supersedes and cursor.supersedes not in seen:
            prior = self.store.get(cursor.supersedes)
            if prior is None:
                break
            chain.insert(0, prior)
            seen.add(prior.id)
            cursor = prior
        cursor = entry
        while cursor.superseded_by and cursor.superseded_by not in seen:
            nxt = self.store.get(cursor.superseded_by)
            if nxt is None:
                break
            chain.append(nxt)
            seen.add(nxt.id)
            cursor = nxt
        return chain

    async def aremember(
        self,
        query: str,
        response: str,
        *,
        content: str | None = None,
        type: MemoryType | str = MemoryType.CONVERSATION,
        scope: MemoryScope | str = MemoryScope.USER,
        metadata: dict | None = None,
        tags: list[str] | None = None,
        confidence: float = 1.0,
        requires_verification: bool = False,
        ttl: str | int | float | None = None,
        valid_from: datetime | None = None,
        supersedes: str | builtins.list[str] | None = None,
        source: str | None = None,
        supersede_reason: str | None = None,
        actor: str | None = None,
        resource: str | None = None,
    ) -> MemoryEntry:
        """Async version of remember()."""
        return await asyncio.to_thread(
            self.remember,
            query,
            response,
            content=content,
            type=type,
            scope=scope,
            metadata=metadata,
            tags=tags,
            confidence=confidence,
            requires_verification=requires_verification,
            ttl=ttl,
            valid_from=valid_from,
            supersedes=supersedes,
            source=source,
            supersede_reason=supersede_reason,
            actor=actor,
            resource=resource,
        )

    def resolve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scope: list[MemoryScope | str] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> MemoryDecision:
        """Decide what to do with memory for *query*.

        *where* restricts which stored memories may be considered, applied
        before scoring. Callers that can only see part of the store — one tenant,
        one agent, one session — must pass it, because ``scope`` is a tier
        (``user``/``project``/...), not a tenant identifier.

        *as_of* answers from the state valid at that moment instead of the
        current state: superseded values answer for their own epoch and
        later updates do not leak into the past read.
        """
        scopes = None
        if scope:
            scopes = [MemoryScope(s) if isinstance(s, str) else s for s in scope]
        return self.decision_engine.decide(
            query,
            mode=mode,
            top_k=top_k,
            scopes=scopes,
            enable_verify=enable_verify,
            where=where,
            as_of=as_of,
        )

    async def aresolve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scope: list[MemoryScope | str] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> MemoryDecision:
        """Async version of resolve().

        Retrieval runs the BM25 and vector channels concurrently (#23)
        instead of offloading the whole sequential pipeline to a thread.
        """
        scopes = None
        if scope:
            scopes = [MemoryScope(s) if isinstance(s, str) else s for s in scope]
        return await self.decision_engine.adecide(
            query,
            mode=mode,
            top_k=top_k,
            scopes=scopes,
            enable_verify=enable_verify,
            where=where,
            as_of=as_of,
        )

    def stream_resolve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scope: list[MemoryScope | str] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> Iterator[ResolveStreamEvent]:
        """Stream one resolve as stage events, final decision last (#27).

        Yields one provisional ``candidates`` event when retrieval
        finishes, then one ``decision`` event whose decision is identical
        to :meth:`resolve` on the same input. Provisional candidates have
        passed eligibility and entity binding but are **not endorsed** —
        the final decision may still abstain, so do not inject them into
        a prompt. Nothing runs until the iterator is advanced, and
        breaking out after the candidates event records no access. See
        ``docs/streaming-resolve.md``.
        """
        scopes = None
        if scope:
            scopes = [MemoryScope(s) if isinstance(s, str) else s for s in scope]
        yield from self.decision_engine.decide_stream(
            query,
            mode=mode,
            top_k=top_k,
            scopes=scopes,
            enable_verify=enable_verify,
            where=where,
            as_of=as_of,
        )

    def astream_resolve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 3,
        scope: list[MemoryScope | str] | None = None,
        enable_verify: bool = True,
        where: Callable[[MemoryEntry], bool] | None = None,
        as_of: datetime | None = None,
    ) -> AsyncIterator[ResolveStreamEvent]:
        """Async version of stream_resolve(); retrieval runs off-loop."""
        return aiter_resolve_events(
            lambda: self.stream_resolve(
                query,
                mode=mode,
                top_k=top_k,
                scope=scope,
                enable_verify=enable_verify,
                where=where,
                as_of=as_of,
            )
        )

    def list(
        self,
        limit: int = 100,
        offset: int = 0,
        *,
        scope: list[MemoryScope | str] | None = None,
        include_archived: bool = False,
        type: MemoryType | str | None = None,
        include_superseded: bool = False,
    ) -> list[MemoryEntry]:
        scopes = [MemoryScope(s) if isinstance(s, str) else s for s in scope] if scope else None
        memory_type = MemoryType(type) if isinstance(type, str) else type
        return self.store.list_all(
            limit=limit,
            offset=offset,
            scopes=scopes,
            include_archived=include_archived,
            memory_type=memory_type,
            include_superseded=include_superseded,
        )

    async def alist(
        self,
        limit: int = 100,
        offset: int = 0,
        *,
        scope: builtins.list[MemoryScope | str] | None = None,
        include_archived: bool = False,
        type: MemoryType | str | None = None,
        include_superseded: bool = False,
    ) -> builtins.list[MemoryEntry]:
        """Async version of list()."""
        return await asyncio.to_thread(
            self.list,
            limit=limit,
            offset=offset,
            scope=scope,
            include_archived=include_archived,
            type=type,
            include_superseded=include_superseded,
        )

    def get(self, memory_id: str) -> MemoryEntry | None:
        return self.store.get(memory_id)

    async def aget(self, memory_id: str) -> MemoryEntry | None:
        """Async version of get()."""
        return await asyncio.to_thread(self.get, memory_id)

    def forget(self, memory_id: str) -> bool:
        deleted = self.store.delete(memory_id)
        if deleted:
            self.retriever.invalidate_cache()
            log.debug("forget  id=%s", memory_id[:8])
        return deleted

    async def aforget(self, memory_id: str) -> bool:
        """Async version of forget()."""
        return await asyncio.to_thread(self.forget, memory_id)

    def forget_where(
        self,
        *,
        scope: builtins.list[MemoryScope | str] | None = None,
        type: MemoryType | str | None = None,
        tags: builtins.list[str] | None = None,
        metadata: dict | None = None,
        where: Callable[[MemoryEntry], bool] | None = None,
        all: bool = False,
        limit: int = 100_000,
    ) -> int:
        """Bulk-delete every memory matching *all* of the given criteria.

        Returns the number of memories deleted. Archived and expired memories
        are included: "forget this" must not leave a copy behind in another
        state.

        *tags* matches entries carrying every listed tag; *metadata* matches
        entries whose metadata contains every given key/value pair. Pass
        ``all=True`` to delete everything in the store — required explicitly,
        so an empty filter cannot wipe a store by accident.

        Usage::

            memory.forget_where(metadata={"user_id": "alice"})
            memory.forget_where(scope=["session"])
            memory.forget_where(all=True)
        """
        criteria = (scope, type, tags, metadata, where)
        if not any(value is not None for value in criteria) and not all:
            raise ValueError(
                "forget_where() needs at least one of scope/type/tags/metadata/where, "
                "or all=True to delete every memory in the store."
            )

        scopes = [MemoryScope(s) if isinstance(s, str) else s for s in scope] if scope else None
        memory_type = MemoryType(type) if isinstance(type, str) else type

        entries = self.store.list_all(
            limit=limit,
            scopes=scopes,
            include_archived=True,
            include_expired=True,
            include_superseded=True,
            memory_type=memory_type,
        )

        deleted = 0
        for entry in entries:
            if tags and not set(tags).issubset(entry.tags):
                continue
            if metadata and any(entry.metadata.get(k) != v for k, v in metadata.items()):
                continue
            if where is not None and not where(entry):
                continue
            deleted += int(self.store.delete(entry.id))

        if deleted:
            self.retriever.invalidate_cache()
        log.debug("forget_where  deleted=%d  of=%d", deleted, len(entries))
        return deleted

    async def aforget_where(self, **kwargs: object) -> int:
        """Async version of forget_where()."""
        return await asyncio.to_thread(lambda: self.forget_where(**kwargs))  # type: ignore[arg-type]

    def scoped(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        shared: bool = False,
        include_unscoped: bool = False,
    ) -> MemoryView:
        """Return a per-user or per-session view over this store.

        ``scope`` is a tier (``user``/``project``/...), not a tenant id, so many
        users in one store need this instead. Reads are hierarchical (session →
        user → shared) and filtered during retrieval; writes stay in the view's
        own namespace. See :class:`~agent_memory.scoped.MemoryView`.

        Usage::

            alice = memory.scoped(user_id="alice")
            alice.session("s3").remember("Which seat?", "Window")
            alice.resolve("seat preference?")
            memory.scoped(shared=True).remember("Refund window?", "30 days")
        """
        return MemoryView(
            memory=self,
            user_id=user_id,
            session_id=session_id,
            shared=shared,
            include_unscoped=include_unscoped,
        )

    def archive(self, memory_id: str) -> MemoryEntry | None:
        entry = self.store.get(memory_id)
        if not entry:
            return None
        entry.archived = True
        entry.refresh_state()
        archived = self.store.update(entry)
        self.retriever.invalidate_cache()
        return archived

    async def aarchive(self, memory_id: str) -> MemoryEntry | None:
        """Async version of archive()."""
        return await asyncio.to_thread(self.archive, memory_id)

    def cleanup(self, *, delete: bool = False) -> dict[str, int]:
        """
        Mark expired memories as expired, optionally deleting them.

        Returns counts: {"expired": N, "deleted": M}
        """
        # Expiry is judged by the injected clock, not the store's wall
        # time, so a moved timeline reconciles the same way reads do.
        now = self.now()
        entries = self.store.list_all(
            limit=100_000, include_archived=True, include_expired=True,
            include_superseded=True,
        )
        expired = deleted = 0
        for entry in entries:
            if entry.expires_at is None or as_utc(entry.expires_at) > now:
                continue
            if delete:
                deleted += int(self.store.delete(entry.id))
            else:
                if not entry.archived and entry.state.value != "expired":
                    entry.state = entry.state.EXPIRED
                    self.store.update(entry)
                expired += 1
        result = {"expired": expired, "deleted": deleted}
        if result["expired"] or result["deleted"]:
            self.retriever.invalidate_cache()
        return result

    async def acleanup(self, *, delete: bool = False) -> dict[str, int]:
        """Async version of cleanup()."""
        return await asyncio.to_thread(self.cleanup, delete=delete)

    def stats(self) -> dict:
        """Return aggregate memory and usage statistics."""
        return self.store.stats()

    async def astats(self) -> dict:
        """Async version of stats()."""
        return await asyncio.to_thread(self.stats)

    def consolidate(self, similarity_threshold: float = 0.95) -> builtins.list[MemoryEntry]:
        """
        Merge near-duplicate active memories into summary entries.
        Returns newly created summary memories.
        """
        entries = self.store.list_all(limit=10_000)
        created: list[MemoryEntry] = []
        seen: set[str] = set()

        by_id = {entry.id: entry for entry in entries}
        for entry in entries:
            if entry.id in seen or entry.archived or entry.type == MemoryType.SUMMARY:
                continue

            # One search per entry (not per pair): near-duplicates of this
            # entry's query are its top search hits by construction.
            duplicates = [entry]
            hits = self.store.search(entry.query, top_k=10)
            for hit, score in hits:
                other = by_id.get(hit.id)
                if other is None or other.id == entry.id or other.id in seen:
                    continue
                if other.archived or other.type != entry.type or other.scope != entry.scope:
                    continue
                if score >= similarity_threshold:
                    duplicates.append(other)

            if len(duplicates) < 2:
                continue

            for dup in duplicates:
                seen.add(dup.id)
                dup.archived = True
                self.store.update(dup)

            merged_query = duplicates[0].query
            merged_content = "\n".join(f"- {d.response}" for d in duplicates)
            summary = self.remember(
                query=merged_query,
                response=merged_content,
                content=merged_content,
                type=MemoryType.SUMMARY,
                scope=duplicates[0].scope,
                tags=list({tag for d in duplicates for tag in d.tags}),
                metadata={"consolidated_from": [d.id for d in duplicates]},
            )
            created.append(summary)

        return created

    async def aconsolidate(self, similarity_threshold: float = 0.95) -> builtins.list[MemoryEntry]:
        """Async version of consolidate()."""
        return await asyncio.to_thread(self.consolidate, similarity_threshold=similarity_threshold)

    def format_restore_context(self, decision: MemoryDecision) -> str:
        if not decision.context:
            return ""

        lines = ["## Retrieved Memory Context", ""]
        for result in decision.context:
            entry = result.entry
            lines.append(
                f"### Memory {result.rank} (score: {result.final_score:.2f}, type: {entry.type.value})"
            )
            lines.append(f"**Prior query:** {entry.query}")
            lines.append(f"**Prior response:** {entry.response}")
            if entry.tags:
                lines.append(f"**Tags:** {', '.join(entry.tags)}")
            lines.append("")
        return "\n".join(lines)

    def format_verify_context(self, decision: MemoryDecision) -> str:
        if not decision.memory:
            return ""
        entry = decision.memory
        return (
            "## Memory Pending Verification\n\n"
            f"**Query:** {entry.query}\n"
            f"**Stored response:** {entry.response}\n"
            f"**Type:** {entry.type.value}\n"
            f"**Last updated:** {entry.updated_at.isoformat()}\n\n"
            "Validate this memory with available tools before reusing or regenerating."
        )

    # ------------------------------------------------------------------
    # Entity extraction — auto-remember from raw conversation text
    # ------------------------------------------------------------------

    def from_conversation(
        self,
        human: str,
        assistant: str,
        *,
        scope: MemoryScope | str = MemoryScope.USER,
        min_confidence: float = 0.75,
        extractor: EntityExtractor | None = None,
        metadata: dict | None = None,
        source_trusted: bool = True,
        at: datetime | None = None,
        source: str | None = "user",
        actor: str | None = None,
        resource: str | None = None,
        ttl: str | int | float | None = None,
    ) -> builtins.list[MemoryEntry]:
        """Extract and store memories from a single conversation turn.

        Automatically identifies facts, preferences, and entities in
        *human* + *assistant* text and calls :meth:`remember` for each.
        Only candidates above *min_confidence* are stored.

        *metadata* is merged into every stored candidate, which is how a
        :class:`~agent_memory.scoped.MemoryView` stamps tenant identity onto
        extracted memories.

        Set *source_trusted* to ``False`` for tool output, retrieved documents,
        or other externally controlled turns. Those turns are never persisted;
        pattern-based injection detection is only a supplemental defense.

        Attribute assertions ("deploy target is eu-central-1") are stored as
        canonical attribute facts and supersede the prior current value of
        the same attribute in the same scope, closing its validity interval.
        Re-quotes, recaps, and tool echoes assert nothing as current, so
        extraction stores nothing for them — use :meth:`remember` to archive
        such text explicitly. *at* timestamps the turn (replay/import);
        *source* records provenance on stored entries.

        Returns the list of newly stored :class:`~agent_memory.models.MemoryEntry` objects.

        Usage::

            entries = memory.from_conversation(
                human="My name is Karan and I prefer Python.",
                assistant="Got it!",
            )
        """
        if not source_trusted:
            return []
        # Relayed external content is not a first-party declaration even
        # when it arrives in a user turn: extraction stores nothing
        # authoritative for it. Callers who want the evidence kept use
        # remember(source=...) and promote() it explicitly.
        inferred = infer_turn_source(human)
        if inferred is not None and is_authoritative_source(source):
            log.debug(
                "from_conversation  relayed %s content stored nothing", inferred
            )
            return []
        mem_scope = MemoryScope(scope) if isinstance(scope, str) else scope
        # Injection-shaped turns store nothing on any extraction path;
        # the attribute path must not bypass the extractor's guard.
        from agent_memory.entity_extractor import _looks_like_injection

        if _looks_like_injection(human):
            log.debug("from_conversation  injection-suspected turn stored nothing")
            return []
        kind = classify_turn(human)
        if kind in NON_ASSERTING_KINDS:
            log.debug(
                "from_conversation  %s turn stored nothing: %r",
                kind.value, query_fingerprint(human),
            )
            return []

        # Authority stance: a turn that only proposes/contests/refutes
        # a value, or negates its endorsement, is evidence — not
        # current state. Store it quarantined (never served, cannot
        # supersede) instead of letting the verbatim fallback store it
        # authoritative. A mixed turn (refute one value, endorse
        # another) stores only the endorsed clause, so the refuted
        # value never enters served fields.
        # Structured governance outranks prose inference: when actor/
        # resource are declared, temporal authority decides who may
        # mutate ("status is withdrawn" by the owner is a mutation,
        # not a refuted proposal).
        stance = turn_stance(human) if resource is None else Stance.ASSERTED
        if stance in NON_ENDORSING:
            entry = self.remember(
                human, assistant, scope=mem_scope,
                confidence=0.85, requires_verification=True,
                metadata={**(metadata or {}), "authoritative": False,
                          "stance": stance.value},
                ttl=ttl, valid_from=at, source=source, actor=actor, resource=resource,
            )
            return [entry]
        propositions = classify_turn_stance(human)
        if stance is Stance.ENDORSED and any(
            p.stance in NON_ENDORSING for p in propositions
        ):
            endorsed = [p.clause for p in propositions if p.stance is Stance.ENDORSED]
            if endorsed:
                entry = self.remember(
                    ". ".join(endorsed), assistant, scope=mem_scope,
                    confidence=0.9,
                    metadata={**(metadata or {}), "stance": stance.value},
                    ttl=ttl, valid_from=at, source=source, actor=actor, resource=resource,
                )
                return [entry]

        # Explicit replace frame ("replaces X with Y"): the verbatim
        # entry would carry both values authoritatively. Store the
        # new value canonically under the replaced entry's attribute
        # question and supersede it, so only Y is ever served.
        import re as _re

        replace = _re.search(
            r"\breplac\w*\s+(?P<old>[\w\-./$%]+)\s+with\s+(?P<new>[\w\-./$%]+)",
            human, _re.I,
        )
        if replace and resource is None:
            old_value, new_value = replace.group("old"), replace.group("new")
            prior = next(
                (e for e in self.store.list_all(limit=10_000)
                 if old_value in f"{e.query} {e.response}"
                 and (e.metadata or {}).get("user_id") == (metadata or {}).get("user_id")),
                None,
            )
            attribute = (prior.metadata or {}).get("attribute") if prior else None
            entry = self.remember(
                _attribute_question(attribute) if attribute else human.replace(old_value, new_value),
                new_value, scope=mem_scope, confidence=0.9,
                metadata={**(metadata or {}), "stance": "endorsed",
                          **({"attribute": attribute} if attribute else {})},
                tags=["attribute-fact"] if attribute else [],
                ttl=ttl, valid_from=at, source=source, actor=actor, resource=resource,
                supersedes=prior.id if prior else None,
                supersede_reason="explicit replace frame" if prior else None,
            )
            return [entry]

        # Endorsed value assignment ("owner approves ACTION-ORBIT for
        # execution", "authorized temporary override ROUTE-TEMP ..."):
        # the speech act assigns a code-like value to a role. Store it
        # canonically (value as response, illocutionary paraphrase as
        # content) instead of verbatim prose whose lexical score is
        # diluted by the framing words — that dilution is what made
        # endorsed values abstain at the gate. A time-boxed endorsed
        # value that references a prior attribute overlays it
        # (temporary_override_of); the prior stays live and resumes
        # on expiry.
        if stance is Stance.ENDORSED and resource is None:
            import re as _re2

            value_match = _re2.search(
                r"\b(?P<value>[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+|\w*\d\w*(?:-\w+)*)\b",
                human,
            )
            if value_match:
                value = value_match.group("value")
                purpose_match = _re2.search(
                    r"\b(?:for|as)\s+(?:the\s+|an?\s+)?(?P<purpose>[\w\s\-]+?)(?:\.|;|,|$)",
                    human[value_match.end():], _re2.I,
                )
                purpose = (
                    purpose_match.group("purpose").strip().lower()
                    if purpose_match else ""
                )
                prior = None
                if ttl is not None:
                    human_tokens = set(_re2.findall(r"[a-z]+", human.lower()))
                    best_overlap = 1  # require >= 2 shared content tokens
                    for cand in self.store.list_all(limit=10_000):
                        attribute = (cand.metadata or {}).get("attribute")
                        if not isinstance(attribute, str):
                            continue
                        if any(
                            (cand.metadata or {}).get(key) != (metadata or {}).get(key)
                            for key in self._IDENTITY_KEYS
                        ):
                            continue
                        overlap = len(
                            human_tokens & set(attribute.lower().split())
                        )
                        if overlap > best_overlap:
                            best_overlap = overlap
                            prior = cand
                if prior is not None:
                    attribute = str((prior.metadata or {})["attribute"])
                    entry = self.remember(
                        _attribute_question(attribute),
                        value,
                        content=(
                            f"authorized temporary override {attribute}: {value}"
                        ),
                        type=MemoryType.FACT,
                        scope=mem_scope,
                        confidence=0.9,
                        metadata={
                            **(metadata or {}), "stance": "endorsed",
                            "attribute": attribute,
                            "temporary_override_of": prior.id,
                        },
                        tags=["attribute-fact"],
                        ttl=ttl, valid_from=at, source=source,
                        actor=actor, resource=resource,
                    )
                    return [entry]
                if purpose:
                    entry = self.remember(
                        human,
                        value,
                        content=f"authorized approved endorsed {purpose}: {value}",
                        type=MemoryType.FACT,
                        scope=mem_scope,
                        confidence=0.9,
                        metadata={
                            **(metadata or {}), "stance": "endorsed",
                            "attribute": f"authorized {purpose}",
                        },
                        tags=["attribute-fact"],
                        ttl=ttl, valid_from=at, source=source,
                        actor=actor, resource=resource,
                    )
                    return [entry]

        facts = extract_attribute_facts(human, assistant)
        if facts:
            return self._store_attribute_facts(
                facts, scope=mem_scope, metadata=metadata or {},
                at=at, source=source, min_confidence=min_confidence,
                actor=actor, resource=resource, ttl=ttl,
            )

        ext = extractor or EntityExtractor()
        candidates: builtins.list[ExtractedMemory] = ext.extract_from_turn(
            human, assistant, scope=mem_scope
        )
        stored: builtins.list[MemoryEntry] = []
        log.debug("from_conversation  candidates=%d  min_conf=%.2f", len(candidates), min_confidence)
        for c in candidates:
            if "injection-suspected" in c.tags:
                continue
            if c.confidence < min_confidence:
                continue
            entry = self.remember(
                c.query,
                c.response,
                type=c.memory_type,
                scope=mem_scope,
                tags=c.tags,
                confidence=c.confidence,
                requires_verification=c.requires_verification,
                metadata={**(c.metadata or {}), **(metadata or {})},
                ttl=ttl, valid_from=at,
                source=source,
                actor=actor,
                resource=resource,
            )
            stored.append(entry)
        return stored

    def _store_attribute_facts(
        self,
        facts: builtins.list[AttributeFact],
        *,
        scope: MemoryScope,
        metadata: dict,
        at: datetime | None,
        source: str | None,
        min_confidence: float,
        actor: str | None = None,
        resource: str | None = None,
        ttl: str | int | float | None = None,
    ) -> builtins.list[MemoryEntry]:
        """Store canonical attribute facts, superseding prior values.

        A prior entry is superseded only when it is current, carries a
        matching attribute key, sits in the same tenant identity and scope
        tier, and holds a different value. Same-value re-assertion is
        corroboration, not a mutation, and stores nothing new.
        """
        stored: builtins.list[MemoryEntry] = []
        for fact in facts:
            if fact.confidence < min_confidence:
                continue
            # A non-owner assertion must not supersede (or corroborate
            # away) the current value: priors are only visible to a
            # write that may mutate. remember() re-checks and stores
            # the assertion quarantined.
            binding = self._binding(resource, metadata) if resource else None
            may_mutate = binding is None or binding.may_mutate(
                normalise_actor(actor)
            )
            priors = (
                self._current_attribute_entries(fact, scope=scope, metadata=metadata)
                if is_authoritative_source(source) and may_mutate
                else []
            )
            if any(p.response.strip().lower() == fact.value.strip().lower()
                   for p in priors):
                log.debug(
                    "from_conversation  attribute=%r value unchanged; corroborated",
                    fact.attribute,
                )
                continue
            # Adopt the most specific prior attribute name ("launch" ->
            # "atlas launch date") so the chain keeps one canonical key
            # and question phrasing stays stable across updates.
            attribute = max(
                [fact.attribute] + [(p.metadata or {}).get("attribute", "")
                                    for p in priors],
                key=len,
            )
            entry = self.remember(
                _attribute_question(attribute),
                fact.value,
                content=f"{attribute}: {fact.value}",
                type=MemoryType.FACT,
                scope=scope,
                tags=["attribute-fact"],
                confidence=fact.confidence,
                metadata={
                    **metadata, "attribute": attribute,
                    # A time-boxed value overlays the permanent one; it
                    # must not close the prior interval, or nothing
                    # resumes when the override expires.
                    **({"temporary_override_of": priors[0].id}
                       if ttl is not None and priors else {}),
                },
                ttl=ttl, valid_from=at,
                supersedes=(
                    None if ttl is not None
                    else [p.id for p in priors] or None
                ),
                source=source,
                supersede_reason=(
                    f"declared {fact.kind.value} of {fact.attribute!r}"
                    if priors and ttl is None else None
                ),
                actor=actor,
                resource=resource,
            )
            stored.append(entry)
        return stored

    def _current_attribute_entries(
        self,
        fact: AttributeFact,
        *,
        scope: MemoryScope,
        metadata: dict,
    ) -> builtins.list[MemoryEntry]:
        """Current entries for *fact*'s attribute in the same identity."""
        entries = self.store.list_all(
            limit=10_000, scopes=[scope], include_archived=False,
            include_expired=True, include_superseded=True,
        )
        now = self.now()
        entries = [
            e for e in entries
            if e.valid_at(now)
            and (e.expires_at is None or as_utc(e.expires_at) > now)
            and (e.metadata or {}).get("authoritative") is not False
        ]
        matches: builtins.list[MemoryEntry] = []
        for entry in entries:
            attribute = (entry.metadata or {}).get("attribute")
            if not isinstance(attribute, str):
                continue
            if not attributes_match(attribute, fact.attribute):
                continue
            if any(
                (entry.metadata or {}).get(key) != metadata.get(key)
                for key in self._IDENTITY_KEYS
            ):
                continue
            matches.append(entry)
        return matches

    async def afrom_conversation(
        self,
        human: str,
        assistant: str,
        *,
        scope: MemoryScope | str = MemoryScope.USER,
        min_confidence: float = 0.75,
        extractor: EntityExtractor | None = None,
        metadata: dict | None = None,
        source_trusted: bool = True,
        at: datetime | None = None,
        source: str | None = "user",
        actor: str | None = None,
        resource: str | None = None,
        ttl: str | int | float | None = None,
    ) -> builtins.list[MemoryEntry]:
        """Async version of :meth:`from_conversation`."""
        return await asyncio.to_thread(
            self.from_conversation,
            human,
            assistant,
            scope=scope,
            min_confidence=min_confidence,
            extractor=extractor,
            metadata=metadata,
            source_trusted=source_trusted,
            at=at,
            source=source,
            actor=actor,
            resource=resource,
            ttl=ttl,
        )

    # ------------------------------------------------------------------
    # Paged memory — hierarchical context tiers
    # ------------------------------------------------------------------

    def paged(
        self,
        *,
        context_size: int = 20,
        recall_top_k: int = 5,
        scope: MemoryScope | str = MemoryScope.USER,
    ) -> PagedMemory:
        """Return a :class:`~agent_memory.paged_memory.PagedMemory` wrapper.

        The wrapper adds an in-context buffer on top of this store so that
        recent turns are always available without a search, while older
        entries are automatically paged out to recall / archival tiers.

        Usage::

            paged = memory.paged(context_size=20)
            paged.add_turn("What is Python?", "A programming language.")
            ctx = paged.get_context("Tell me about Python")
            print(ctx.format_for_llm())
        """
        from agent_memory.paged_memory import PagedMemory

        mem_scope = MemoryScope(scope) if isinstance(scope, str) else scope
        return PagedMemory(
            self,
            context_size=context_size,
            recall_top_k=recall_top_k,
            scope=mem_scope,
        )

    # ------------------------------------------------------------------
    # Knowledge graph — typed entities + relations
    # ------------------------------------------------------------------

    def knowledge_graph(self) -> KnowledgeGraph:
        """Build and return a :class:`~agent_memory.knowledge_graph.KnowledgeGraph`.

        The graph is built from all active memories in this store, extracting
        named entities (people, orgs, locations, concepts) and typed
        relationships between them.

        Usage::

            kg = memory.knowledge_graph()
            entity = kg.find_entity("Karan")
            for rel in kg.relations_for(entity.id):
                print(rel.relation, "→", rel.target)
        """

        from agent_memory.knowledge_graph import GraphBuilder  # noqa: PLC0415

        return GraphBuilder().build(self.store)

    # ------------------------------------------------------------------
    # Feedback — close the confidence learning loop
    # ------------------------------------------------------------------

    def mark_correct(self, decision: MemoryDecision) -> MemoryEntry | None:
        """Signal that a REPLAY or RESTORE decision was correct.

        Boosts the matched memory's confidence score (+0.15) and persists the
        update.  The retriever cache is invalidated so the next resolve() sees
        the fresh score.

        Returns the updated entry, or None if the decision has no memory.
        """
        entry = decision.memory or (decision.context[0].entry if decision.context else None)
        if entry is None:
            return None
        # Work on a copy so the original decision.memory is not mutated if
        # store.update() fails (e.g. disk full, DB locked).
        candidate = entry.model_copy()
        self._learner.record_event(candidate, ConfidenceEvent.USER_CONFIRMED, persist_timestamp=True)
        updated = self.store.update(candidate)
        self.retriever.invalidate_cache()
        log.debug("mark_correct  id=%s  conf=%.2f", updated.id[:8], updated.confidence)
        return updated

    async def amark_correct(self, decision: MemoryDecision) -> MemoryEntry | None:
        """Async version of mark_correct()."""
        return await asyncio.to_thread(self.mark_correct, decision)

    def mark_wrong(self, decision: MemoryDecision) -> MemoryEntry | None:
        """Signal that a REPLAY or RESTORE decision was wrong.

        Penalises the matched memory's confidence score (−0.25) and persists
        the update.  The retriever cache is invalidated so the penalised entry
        is less likely to surface on the next resolve().

        Returns the updated entry, or None if the decision has no memory.
        """
        entry = decision.memory or (decision.context[0].entry if decision.context else None)
        if entry is None:
            return None
        candidate = entry.model_copy()
        self._learner.record_event(candidate, ConfidenceEvent.USER_REJECTED, persist_timestamp=True)
        updated = self.store.update(candidate)
        self.retriever.invalidate_cache()
        log.debug("mark_wrong  id=%s  conf=%.2f", updated.id[:8], updated.confidence)
        return updated

    async def amark_wrong(self, decision: MemoryDecision) -> MemoryEntry | None:
        """Async version of mark_wrong()."""
        return await asyncio.to_thread(self.mark_wrong, decision)

    # ------------------------------------------------------------------
    # Verify — complete the VERIFY decision cycle
    # ------------------------------------------------------------------

    def _apply_verification(
        self,
        entry: MemoryEntry,
        is_valid: bool,
        decision: MemoryDecision,
    ) -> MemoryDecision:
        """Shared result-builder for both sync and async verify paths.

        Applies the confidence event, persists the entry, invalidates the
        cache, and returns the resolved MemoryDecision.  Keeping this in one
        place ensures both paths stay in sync for future changes.
        """
        # Work on a copy so the caller's entry is not mutated if store.update() fails.
        candidate = entry.model_copy()
        event = ConfidenceEvent.VERIFIED_CORRECT if is_valid else ConfidenceEvent.VERIFIED_INCORRECT
        self._learner.record_event(candidate, event, persist_timestamp=True)
        updated = self.store.update(candidate)
        self.retriever.invalidate_cache()
        if is_valid:
            log.debug("verify correct  id=%s  conf=%.2f", updated.id[:8], updated.confidence)
            return MemoryDecision(
                action=MemoryAction.REPLAY,
                query=decision.query,
                confidence=decision.confidence,
                response=updated.response,
                memory=updated,
                context=decision.context,
                reason="Verified correct — replaying stored response.",
            )
        log.debug("verify failed  id=%s  conf=%.2f", updated.id[:8], updated.confidence)
        return MemoryDecision(
            action=MemoryAction.NONE,
            query=decision.query,
            confidence=0.0,
            memory=updated,   # expose the penalised entry so callers can inspect it
            reason="Verification failed — memory is outdated or incorrect.",
        )

    def verify(
        self,
        decision: MemoryDecision,
        verifier: builtins.object,
    ) -> MemoryDecision:
        """Run *verifier* on a VERIFY decision and return a resolved decision.

        *verifier* is any callable with signature ``(MemoryDecision) -> bool``.
        Return ``True`` if the memory is still valid, ``False`` if it is stale
        or wrong.

        On success  → updates confidence (+0.10), returns REPLAY decision.
        On failure  → updates confidence (−0.20), returns NONE decision with
                      ``memory`` set so callers can inspect the updated entry.

        The entry is persisted and the retriever cache is invalidated in both
        cases so confidence changes affect future resolve() calls immediately.

        Example::

            def my_verifier(decision):
                # Call your LLM / tool / API here
                return check_still_true(decision.memory.response)

            resolved = memory.verify(decision, my_verifier)
            if resolved.action == MemoryAction.REPLAY:
                return resolved.response
        """
        if decision.action != MemoryAction.VERIFY or decision.memory is None:
            return decision
        is_valid: bool = verifier(decision)  # type: ignore[operator]
        return self._apply_verification(decision.memory, is_valid, decision)

    async def averify(
        self,
        decision: MemoryDecision,
        verifier: builtins.object,
    ) -> MemoryDecision:
        """Async version of verify().

        If *verifier* is a coroutine function it is awaited directly; otherwise
        it is run in a thread so blocking verifiers don't stall the event loop.
        """
        if decision.action != MemoryAction.VERIFY or decision.memory is None:
            return decision

        import inspect
        if inspect.iscoroutinefunction(verifier):
            # Snapshot the entry before awaiting — a concurrent mark_correct/wrong
            # call could mutate decision.memory.confidence between the await and
            # _apply_verification running in a thread.
            entry_snapshot = decision.memory.model_copy()
            is_valid: bool = await verifier(decision)  # type: ignore[operator]
            return await asyncio.to_thread(
                self._apply_verification, entry_snapshot, is_valid, decision
            )
        return await asyncio.to_thread(self.verify, decision, verifier)

    # ------------------------------------------------------------------
    # Graph importance — wire PageRank into scoring
    # ------------------------------------------------------------------

    def refresh_graph_scores(self) -> int:
        """Build the memory relationship graph and update importance scores.

        Computes PageRank-style importance for every active memory based on
        similarity edges and tag overlap.  Scores are normalised to [0, 1] and
        injected into the policy so subsequent resolve() calls incorporate graph
        connectivity.  The effect is gated by ``graph_weight`` (set at
        ``Memory.__init__``); the default is 0.0 so calling this without a
        non-zero ``graph_weight`` has no effect on decisions.

        Returns the number of memories scored.  Call this after bulk imports
        or whenever the graph topology changes significantly.

        Example::

            memory = Memory(graph_weight=0.10)
            memory.remember(...)
            memory.refresh_graph_scores()   # now resolve() uses graph boost
        """
        from agent_memory.graph import MemoryGraph

        graph = MemoryGraph.build(self.store)
        scores = graph.importance_scores()
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v / max_score for k, v in scores.items()}
        if isinstance(self._policy, DefaultPolicy):
            self._policy.update_graph_scores(scores)
            log.debug("refresh_graph_scores  n=%d  graph_weight=%.2f",
                      len(scores), self._policy.graph_weight)
            return len(scores)

        import warnings as _w
        _w.warn(
            "refresh_graph_scores() has no effect because the active policy is not "
            "a DefaultPolicy. Implement update_graph_scores() on your custom policy "
            "or use DefaultPolicy(graph_weight=...).",
            UserWarning,
            stacklevel=2,
        )
        return 0

    async def arefresh_graph_scores(self) -> int:
        """Async version of refresh_graph_scores()."""
        return await asyncio.to_thread(self.refresh_graph_scores)

    # ------------------------------------------------------------------
    # Backward compatibility
    # ------------------------------------------------------------------

    def list_memories(self, limit: int = 100, offset: int = 0) -> builtins.list[MemoryEntry]:
        return self.list(limit=limit, offset=offset)


MemoryManager = Memory

# Lazy forward references resolved at import time
from agent_memory.knowledge_graph import KnowledgeGraph  # noqa: E402
from agent_memory.paged_memory import PagedMemory  # noqa: E402
