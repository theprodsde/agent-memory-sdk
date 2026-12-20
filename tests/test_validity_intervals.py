"""Validity intervals, supersede edges, provenance, and as_of reads.

These close the SDK-side commitment made on mem0#7453: a declared mutation
closes the prior value's validity interval instead of leaving both values
competing as "current", a re-quote does not, and a point-in-time query
reconstructs the state valid at T without leaking later updates.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent_memory.manager import Memory
from agent_memory.models import MemoryAction, MemoryEntry, MemoryState

UTC = timezone.utc


@pytest.fixture()
def mem(tmp_path):
    return Memory(persist_dir=tmp_path, enable_embeddings=False)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_entry_validity_interval_defaults_to_created_at():
    entry = MemoryEntry(query="q", response="r")
    assert entry.valid_from is None  # None means "from created_at"
    assert entry.effective_valid_from == entry.created_at
    assert entry.valid_until is None
    assert entry.is_current
    assert entry.valid_at(entry.created_at)


def test_entry_rejects_empty_or_inverted_interval():
    start = datetime(2026, 1, 10, tzinfo=UTC)
    with pytest.raises(ValueError):
        MemoryEntry(query="q", response="r", valid_from=start, valid_until=start)
    with pytest.raises(ValueError):
        MemoryEntry(
            query="q", response="r",
            valid_from=start, valid_until=start - timedelta(days=1),
        )


def test_superseded_entry_state_and_valid_at():
    start = datetime(2026, 1, 10, tzinfo=UTC)
    end = datetime(2026, 2, 1, tzinfo=UTC)
    entry = MemoryEntry(query="q", response="r", valid_from=start, valid_until=end)
    entry.refresh_state()
    assert entry.state == MemoryState.SUPERSEDED
    assert not entry.is_current
    assert entry.valid_at(datetime(2026, 1, 15, tzinfo=UTC))
    assert not entry.valid_at(datetime(2026, 2, 10, tzinfo=UTC))
    assert not entry.valid_at(datetime(2026, 1, 1, tzinfo=UTC))


# ---------------------------------------------------------------------------
# Explicit supersede API
# ---------------------------------------------------------------------------


def test_remember_with_supersedes_closes_prior_interval(mem):
    old = mem.remember("deploy target", "eu-west-1")
    new = mem.remember(
        "deploy target", "eu-central-1",
        supersedes=old.id, source="user", supersede_reason="capacity",
    )
    closed = mem.get(old.id)
    assert closed is not None
    assert closed.valid_until is not None
    assert closed.superseded_by == new.id
    assert closed.state == MemoryState.SUPERSEDED
    assert new.supersedes == old.id
    assert new.source == "user"
    assert new.supersede_reason == "capacity"


def test_supersede_unknown_id_fails_loudly_and_stores_nothing(mem):
    with pytest.raises(ValueError, match="unknown"):
        mem.remember("q", "r", supersedes="no-such-id")
    assert mem.list() == []


def test_supersede_across_tenants_is_refused(mem):
    alice = mem.scoped(user_id="alice")
    bob = mem.scoped(user_id="bob")
    entry = alice.remember("deploy target", "eu-west-1")
    with pytest.raises(ValueError, match="another scope|different scope|tenant"):
        bob.remember("deploy target", "eu-central-1", supersedes=entry.id)
    # The original is untouched: a refused supersede must not half-apply.
    assert mem.get(entry.id).valid_until is None


def test_current_resolve_never_returns_superseded_value(mem):
    old = mem.remember("What is the deploy target?", "eu-west-1")
    mem.remember("What is the deploy target?", "eu-central-1", supersedes=old.id)
    decision = mem.resolve("What is the deploy target?", top_k=5)
    texts = " ".join(
        [decision.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in decision.context]
    )
    assert "eu-central-1" in texts
    assert "eu-west-1" not in texts


def test_history_walks_the_supersede_chain(mem):
    a = mem.remember("launch date", "3 March")
    b = mem.remember("launch date", "17 April", supersedes=a.id)
    c = mem.remember("launch date", "2 May", supersedes=b.id)
    chain = mem.history(c.id)
    assert [e.response for e in chain] == ["3 March", "17 April", "2 May"]
    # History is reachable from any link in the chain.
    assert [e.id for e in mem.history(a.id)] == [a.id, b.id, c.id]


def test_list_excludes_superseded_by_default(mem):
    old = mem.remember("q", "old")
    mem.remember("q", "new", supersedes=old.id)
    assert [e.response for e in mem.list()] == ["new"]
    assert {e.response for e in mem.list(include_superseded=True)} == {"old", "new"}


def test_forget_where_removes_history_too(mem):
    old = mem.remember("q", "old")
    mem.remember("q", "new", supersedes=old.id)
    assert mem.forget_where(all=True) == 2
    assert mem.list(include_superseded=True) == []


# ---------------------------------------------------------------------------
# Point-in-time reads
# ---------------------------------------------------------------------------


def test_as_of_reconstructs_past_state_without_future_leakage(mem):
    t1 = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    t3 = datetime(2026, 2, 1, 11, 0, tzinfo=UTC)
    first = mem.remember("Atlas launch date", "3 March", valid_from=t1)
    mem.remember("Atlas launch date", "17 April", valid_from=t3, supersedes=first.id)

    past = mem.resolve(
        "When is the Atlas launch date?",
        as_of=datetime(2026, 1, 15, tzinfo=UTC), top_k=5,
    )
    texts = " ".join(
        [past.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in past.context]
    )
    assert "3 March" in texts
    assert "17 April" not in texts

    # The as_of read must not pin the live view to the past epoch.
    live = mem.resolve("When is the Atlas launch date?", top_k=5)
    live_texts = " ".join(
        [live.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in live.context]
    )
    assert "17 April" in live_texts
    assert "3 March" not in live_texts


def test_as_of_before_any_write_abstains(mem):
    mem.remember(
        "pricing", "$29/month",
        valid_from=datetime(2026, 1, 10, 9, 5, tzinfo=UTC),
    )
    decision = mem.resolve(
        "What is the pricing?",
        as_of=datetime(2026, 1, 10, 9, 2, tzinfo=UTC), top_k=5,
    )
    assert decision.action == MemoryAction.NONE


def test_as_of_is_deterministic(mem):
    mem.remember("pricing", "$29/month",
                 valid_from=datetime(2026, 1, 10, tzinfo=UTC))
    at = datetime(2026, 1, 15, tzinfo=UTC)
    results = [
        [r.entry.id for r in mem.resolve("pricing", as_of=at, top_k=5).context]
        for _ in range(3)
    ]
    assert results[0] == results[1] == results[2]


# ---------------------------------------------------------------------------
# Auto-supersession from conversation turns
# ---------------------------------------------------------------------------


def test_declared_mutation_supersedes_prior_value(mem):
    mem.from_conversation("The deploy target is eu-west-1.", "Noted.")
    mem.from_conversation("Change of plan, deploy target is eu-central-1.", "Updated.")
    decision = mem.resolve("What is the deploy target?", top_k=5)
    texts = " ".join(
        [decision.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in decision.context]
    )
    assert "eu-central-1" in texts
    assert "eu-west-1" not in texts
    # The old value is history, not deleted.
    history = mem.list(include_superseded=True)
    assert any(e.response == "eu-west-1" and e.valid_until for e in history)


def test_requote_does_not_supersede_or_store_as_current(mem):
    mem.from_conversation("The deploy target is eu-west-1.", "Noted.")
    mem.from_conversation("Change of plan, deploy target is eu-central-1.", "Updated.")
    stored = mem.from_conversation(
        "For context, here's what I wrote last week: "
        "'Ship the release to the eu-west-1 region.'",
        "Thanks for the context.",
    )
    assert stored == []
    decision = mem.resolve("What is the deploy target?", top_k=5)
    texts = " ".join(
        [decision.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in decision.context]
    )
    assert "eu-central-1" in texts
    assert "eu-west-1" not in texts


def test_declared_revert_to_old_value_is_accepted(mem):
    mem.from_conversation("The deploy target is eu-west-1.", "Noted.")
    mem.from_conversation("Change of plan, deploy target is eu-central-1.", "Updated.")
    mem.from_conversation(
        "Revert the deploy target back to eu-west-1, eu-central-1 is constrained.",
        "Updated.",
    )
    decision = mem.resolve("What is the deploy target?", top_k=5)
    texts = " ".join(
        [decision.response or ""]
        + [f"{r.entry.query} {r.entry.response}" for r in decision.context]
    )
    assert "eu-west-1" in texts
    assert "eu-central-1" not in texts


def test_unrelated_fact_is_not_superseded_by_mutation(mem):
    mem.from_conversation("I also mentor two interns.", "Noted.")
    mem.from_conversation("The deploy target is eu-west-1.", "Noted.")
    mem.from_conversation("Change of plan, deploy target is eu-central-1.", "Updated.")
    assert any("interns" in e.response or "interns" in e.query
               for e in mem.list())


def test_from_conversation_at_sets_validity_start(mem):
    at = datetime(2026, 1, 10, 9, 0, tzinfo=UTC)
    entries = mem.from_conversation(
        "The Atlas launch date is 3 March.", "Noted.", at=at,
    )
    assert entries
    assert entries[0].effective_valid_from == at
    assert entries[0].created_at == at


# ---------------------------------------------------------------------------
# Persistence / migration
# ---------------------------------------------------------------------------


def test_validity_fields_survive_reopen(tmp_path):
    mem = Memory(persist_dir=tmp_path, enable_embeddings=False)
    old = mem.remember("deploy target", "eu-west-1")
    new = mem.remember("deploy target", "eu-central-1", supersedes=old.id,
                       source="user", supersede_reason="capacity")
    reopened = Memory(persist_dir=tmp_path, enable_embeddings=False)
    closed = reopened.get(old.id)
    assert closed.superseded_by == new.id
    assert closed.valid_until is not None
    assert reopened.get(new.id).supersedes == old.id
    assert reopened.get(new.id).source == "user"


def test_legacy_database_without_validity_columns_migrates(tmp_path):
    import sqlite3

    db = tmp_path / "agent_memories.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """CREATE TABLE memories (
            id TEXT PRIMARY KEY, query TEXT NOT NULL, response TEXT NOT NULL,
            content TEXT NOT NULL, type TEXT NOT NULL, scope TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}', tags TEXT NOT NULL DEFAULT '[]',
            confidence REAL NOT NULL DEFAULT 1.0,
            requires_verification INTEGER NOT NULL DEFAULT 0,
            archived INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL DEFAULT 'active',
            access_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, expires_at TEXT
        )"""
    )
    conn.execute(
        "INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("legacy-1", "deploy target", "eu-west-1", "eu-west-1", "fact", "user",
         "{}", "[]", 1.0, 0, 0, "active", 0,
         "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00", None),
    )
    conn.commit()
    conn.close()

    mem = Memory(persist_dir=tmp_path, enable_embeddings=False)
    entry = mem.get("legacy-1")
    assert entry is not None
    assert entry.response == "eu-west-1"
    assert entry.is_current  # pre-interval rows are current from created_at
    # And the migrated store accepts supersession of the legacy row.
    mem.remember("deploy target", "eu-central-1", supersedes="legacy-1")
    assert mem.get("legacy-1").valid_until is not None
