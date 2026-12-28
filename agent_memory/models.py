from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

# Memory types that default to verify-before-reuse when similarity is moderate.
VERIFY_TYPES: frozenset[str] = frozenset({"fact", "tool_output", "workflow"})


def _as_utc(moment: datetime) -> datetime:
    """Naive datetimes are read as UTC, matching the rest of the SDK."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


class MemoryAction(str, Enum):
    """How the agent should use a retrieved memory."""

    REPLAY = "replay"
    RESTORE = "restore"
    VERIFY = "verify"
    NONE = "none"


class MemoryType(str, Enum):
    CONVERSATION = "conversation"
    FACT = "fact"
    WORKFLOW = "workflow"
    TOOL_OUTPUT = "tool_output"
    DOCUMENT = "document"
    SUMMARY = "summary"
    CODE = "code"
    PREFERENCE = "preference"


class MemoryScope(str, Enum):
    SESSION = "session"
    USER = "user"
    PROJECT = "project"
    WORKSPACE = "workspace"
    TEAM = "team"
    GLOBAL = "global"


class MemoryState(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    DELETED = "deleted"
    # Replaced by a newer value for the same attribute. The row is kept as
    # history (addressable via as_of reads), never served as current state.
    SUPERSEDED = "superseded"


class MemoryEntry(BaseModel):
    """A stored memory with structured metadata."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    query: str
    response: str
    content: str = ""
    type: MemoryType = MemoryType.CONVERSATION
    scope: MemoryScope = MemoryScope.USER
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0
    last_accessed_at: datetime | None = None
    archived: bool = False
    requires_verification: bool = False
    expires_at: datetime | None = None
    state: MemoryState = MemoryState.ACTIVE
    # -- Validity interval + supersede edge + write-time provenance -------
    # A memory is the current value of its attribute over
    # [valid_from, valid_until). valid_from=None means "from created_at"
    # (every row written before intervals existed); valid_until=None means
    # "still current". When a newer value supersedes this one, valid_until
    # is set to the new value's valid_from and superseded_by points at it;
    # the new entry's supersedes points back. History is kept, not deleted,
    # so as_of reads can reconstruct past state.
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    supersedes: str | None = None
    superseded_by: str | None = None
    # Who/what asserted this value: "user", "tool", "document",
    # "third_party", ... Free-form so callers can record their own sources;
    # None means unrecorded (legacy rows).
    source: str | None = None
    # Why this entry superseded its predecessor, when known.
    supersede_reason: str | None = None
    # Authenticated actor who asserted this value, and the governed
    # resource it mutates (temporal authority, agent_memory.authority).
    # None means unrecorded/ungoverned: legacy behaviour is unchanged.
    actor: str | None = None
    resource: str | None = None

    @property
    def effective_valid_from(self) -> datetime:
        """Start of the validity interval (created_at for legacy rows)."""
        return _as_utc(self.valid_from or self.created_at)

    @property
    def is_current(self) -> bool:
        """True while this entry is the live value of its attribute."""
        if self.valid_until is None:
            return True
        return _as_utc(self.valid_until) > datetime.now(timezone.utc)

    def valid_at(self, moment: datetime) -> bool:
        """True if this entry was the valid value at *moment*."""
        moment = _as_utc(moment)
        if moment < self.effective_valid_from:
            return False
        return self.valid_until is None or moment < _as_utc(self.valid_until)

    @property
    def is_expired(self) -> bool:
        if self.state == MemoryState.EXPIRED:
            return True
        if self.expires_at is None:
            return False
        now = datetime.now(timezone.utc)
        expires = self.expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return now >= expires

    def refresh_state(self) -> None:
        if self.archived:
            self.state = MemoryState.ARCHIVED
        elif self.is_expired:
            self.state = MemoryState.EXPIRED
        elif not self.is_current:
            self.state = MemoryState.SUPERSEDED
        else:
            self.state = MemoryState.ACTIVE

    @model_validator(mode="after")
    def default_content(self) -> MemoryEntry:
        if not self.content:
            self.content = self.response
        # An inverted interval can never be valid at any moment; accepting
        # it would silently quarantine the entry from every read. An empty
        # interval is allowed only for a superseded entry: a replacement
        # asserted at the same instant (batch import, same-timestamp turns)
        # legitimately closes the prior value at its own start.
        if (
            self.valid_until is not None
            and _as_utc(self.valid_until) < self.effective_valid_from
            or (
                self.valid_until is not None
                and _as_utc(self.valid_until) == self.effective_valid_from
                and not self.superseded_by
            )
        ):
            raise ValueError(
                "valid_until must be after valid_from "
                f"({self.valid_until!r} <= {self.effective_valid_from!r})"
            )
        return self

    def touch(self) -> None:
        # Deliberately leaves updated_at alone: replaying a memory must not
        # make it look fresher, or stale facts would never trigger VERIFY.
        self.access_count += 1
        self.last_accessed_at = datetime.now(timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "query": self.query,
            "response": self.response,
            "type": self.type.value,
            "scope": self.scope.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_accessed": self.last_accessed_at.isoformat() if self.last_accessed_at else None,
            "access_count": self.access_count,
            "confidence": self.confidence,
            "tags": self.tags,
            "archived": self.archived,
            "state": self.state.value,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "valid_from": self.effective_valid_from.isoformat(),
            "valid_until": self.valid_until.isoformat() if self.valid_until else None,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
            "source": self.source,
            "supersede_reason": self.supersede_reason,
            "actor": self.actor,
            "resource": self.resource,
        }


class RetrievalResult(BaseModel):
    """A memory match from hybrid retrieval."""

    entry: MemoryEntry
    semantic_score: float
    keyword_score: float = 0.0
    final_score: float = 0.0
    rank: int = 0

    @property
    def similarity(self) -> float:
        """Backward-compatible alias for decision score."""
        return self.decision_score

    @property
    def decision_score(self) -> float:
        """Score used for action thresholds.

        Uses the policy-weighted final score so that confidence, recency, and
        usage can lower the score below the raw retrieval signal. Falls back to
        the raw retrieval signal only when no policy score was computed.
        """
        if self.final_score > 0.0:
            return self.final_score
        return max(self.semantic_score, 0.7 * self.semantic_score + 0.3 * self.keyword_score)


class MemoryDecision(BaseModel):
    """Agent-facing decision on how to answer a query."""

    action: MemoryAction
    query: str
    confidence: float
    response: str | None = None
    memory: MemoryEntry | None = None
    # Model-visible candidates only: what an agent may inject as context.
    # Near misses that were considered but not selected (below the restore
    # bar, confusable neighbours, entity mismatches) live in
    # diagnostic_context instead, so abstentions and pruned candidates
    # cannot leak into a prompt through context (#95).
    context: list[RetrievalResult] = Field(default_factory=list)
    diagnostic_context: list[RetrievalResult] = Field(default_factory=list)
    reason: str = ""
    matched: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)

    def explain(self) -> str:
        from agent_memory.explain import format_explanation

        return format_explanation(self)

    def __repr__(self) -> str:
        matched = ", ".join(self.matched[:3])
        if len(self.matched) > 3:
            matched += ", ..."
        return (
            f"Decision(action={self.action.value!r}, confidence={self.confidence:.2f}, "
            f"matched=[{matched}], reasons={self.reasons!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()
