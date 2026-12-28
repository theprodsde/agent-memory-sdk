"""Issue #95: lifecycle reasons and confusable lexical context.

A superseding/temporary memory must explain its lifecycle, a paraphrase
of it must select the current value (VERIFY) rather than RESTORE a
confusable neighbour into model-visible context, and an expired match
must abstain naming expiry without exposing stale/confusable answers
in ``decision.context`` (near misses belong in ``diagnostic_context``).
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_memory import Memory, MemoryAction
from agent_memory.clock import ManualClock

DAY = 24 * 60 * 60
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
QUESTION = "Where can I reset my password?"
CHANGE_QUESTION = "How do I change my password if I know the current password?"
CURRENT = "Settings > Account > Security > Reset password"
CHANGE = "Profile > Change password; enter your existing password"


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(START)


@pytest.fixture
def memory(tmp_path: Path, clock: ManualClock) -> Memory:
    return Memory(persist_dir=tmp_path / "mem", enable_embeddings=False, clock=clock)


def _seed_superseded(memory: Memory, clock: ManualClock) -> None:
    old = memory.remember(QUESTION, "Settings > Security > Reset password")
    clock.advance(14 * DAY)
    memory.remember(
        QUESTION, CURRENT, supersedes=old.id, source="user",
        supersede_reason="v2.4 moved Security under Account",
    )
    memory.remember(CHANGE_QUESTION, CHANGE)


def test_exact_superseding_replay_names_supersession(
    memory: Memory, clock: ManualClock
) -> None:
    _seed_superseded(memory, clock)
    decision = memory.resolve(QUESTION)
    assert decision.action == MemoryAction.REPLAY
    assert decision.response == CURRENT
    explanation = " ".join((decision.reason, *decision.reasons)).lower()
    assert "supersed" in explanation
    assert "v2.4 moved security under account" in explanation


def test_paraphrase_of_superseding_memory_verifies_current_value(
    memory: Memory, clock: ManualClock
) -> None:
    _seed_superseded(memory, clock)
    decision = memory.resolve("I forgot my password — where do I reset it?")
    assert decision.action == MemoryAction.VERIFY
    assert decision.memory is not None
    assert decision.memory.response == CURRENT
    assert [r.entry.response for r in decision.context] == [CURRENT]
    assert CHANGE in [r.entry.response for r in decision.diagnostic_context]
    explanation = " ".join((decision.reason, *decision.reasons)).lower()
    assert "supersed" in explanation


def test_expired_match_abstains_naming_expiry_without_context_leak(
    memory: Memory, clock: ManualClock
) -> None:
    _seed_superseded(memory, clock)
    current = memory.resolve(QUESTION).memory
    assert current is not None
    clock.advance(7 * DAY)
    memory.remember(
        QUESTION, "Settings > Account > Reset password (temporary rollout)",
        supersedes=current.id, source="user", ttl=2 * DAY,
        supersede_reason="temporary rollout",
    )
    clock.advance(2 * DAY + 60)
    decision = memory.resolve(QUESTION)
    assert decision.action == MemoryAction.NONE
    assert decision.response is None
    assert decision.memory is None
    assert decision.context == []
    explanation = " ".join((decision.reason, *decision.reasons)).lower()
    assert "expir" in explanation
    # The stale temporary answer is not handed back anywhere on the decision.
    exposed = [r.entry.response for r in decision.diagnostic_context]
    assert "Settings > Account > Reset password (temporary rollout)" not in exposed


def test_expired_only_store_names_expiry(memory: Memory, clock: ManualClock) -> None:
    memory.remember(QUESTION, CURRENT, ttl=DAY)
    clock.advance(DAY + 60)
    decision = memory.resolve(QUESTION)
    assert decision.action == MemoryAction.NONE
    assert decision.context == []
    explanation = " ".join((decision.reason, *decision.reasons)).lower()
    assert "expir" in explanation


def test_unrelated_query_gets_no_lifecycle_reason(
    memory: Memory, clock: ManualClock
) -> None:
    _seed_superseded(memory, clock)
    decision = memory.resolve("Where is my latest billing invoice?")
    assert decision.action == MemoryAction.NONE
    explanation = " ".join((decision.reason, *decision.reasons)).lower()
    assert "expir" not in explanation
