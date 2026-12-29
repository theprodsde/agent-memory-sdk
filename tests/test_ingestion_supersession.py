"""Ingestion-time statement supersession (opt-in ``auto_supersede``).

Conversational ingestion stores verbatim turn pairs, so no supersession
link exists between "I've tried three Korean restaurants" (March) and
"I've tried four Korean restaurants" (June) — read-time pruning then has
to guess. With auto-supersede on, a newer dated statement that restates
an older one with a different value closes the older entry's validity
interval at write time. Precision first: a false supersession silently
retires a live fact, so dissimilar, same-value, cross-identity, and
non-authoritative writes link nothing.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent_memory import Memory

MAR = datetime(2026, 3, 1, tzinfo=timezone.utc)
JUN = datetime(2026, 6, 1, tzinfo=timezone.utc)


def _memory(tmp_path, **kwargs) -> Memory:
    return Memory(
        persist_dir=str(tmp_path), enable_embeddings=False, **kwargs
    )


def test_newer_restatement_supersedes_older_value(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    old = memory.remember(
        "I've tried three different Korean restaurants recently, "
        "each has its own unique flavor.",
        "Sounds great!",
        metadata={"session_id": "s1"},
        valid_from=MAR,
    )
    new = memory.remember(
        "Now I've tried four different Korean restaurants, "
        "each has its own unique flavor.",
        "Nice, a fourth one!",
        metadata={"session_id": "s2"},
        valid_from=JUN,
    )
    stored_old = memory.store.get(old.id)
    # Soft link, not hard retirement: measured false-link rate makes
    # closing validity harmful (see ingestion.py); read-time pruning
    # uses the link only when the superseding entry is also retrieved.
    assert stored_old.superseded_by is None
    assert stored_old.metadata["restated_by"] == new.id
    assert memory.store.get(new.id).metadata["restates"] == old.id
    decision = memory.resolve("How many Korean restaurants have I tried?")
    served = [r.entry.id for r in decision.context]
    assert old.id not in served


def test_older_import_after_newer_is_stored_superseded(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    new = memory.remember(
        "My personal best time in the charity 5K run is 25:50 now.",
        "Great pace!",
        valid_from=JUN,
    )
    old = memory.remember(
        "My personal best time in the charity 5K run is 27:12 now.",
        "Well done!",
        valid_from=MAR,
    )
    stored_old = memory.store.get(old.id)
    assert stored_old.metadata["restated_by"] == new.id


def test_dissimilar_newer_statement_supersedes_nothing(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    old = memory.remember(
        "My sister Rachel moved to Chicago last spring.",
        "Chicago is lovely.",
        valid_from=MAR,
    )
    memory.remember(
        "I booked flights to Denver for the design conference.",
        "Safe travels!",
        valid_from=JUN,
    )
    assert "restated_by" not in memory.store.get(old.id).metadata


def test_same_value_restatement_is_corroboration_not_supersession(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    old = memory.remember(
        "My personal best time in the charity 5K run is 25:50 now.",
        "Great pace!",
        valid_from=MAR,
    )
    memory.remember(
        "My personal best time in the charity 5K run is 25:50 now.",
        "Still your best!",
        valid_from=JUN,
    )
    assert "restated_by" not in memory.store.get(old.id).metadata


def test_cross_user_statement_supersedes_nothing(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    old = memory.remember(
        "I've tried three different Korean restaurants recently.",
        "Sounds great!",
        metadata={"user_id": "alice"},
        valid_from=MAR,
    )
    memory.remember(
        "Now I've tried four different Korean restaurants.",
        "Nice!",
        metadata={"user_id": "bob"},
        valid_from=JUN,
    )
    assert "restated_by" not in memory.store.get(old.id).metadata


def test_disabled_by_default(tmp_path):
    memory = _memory(tmp_path)
    old = memory.remember(
        "I've tried three different Korean restaurants recently.",
        "Sounds great!",
        valid_from=MAR,
    )
    memory.remember(
        "Now I've tried four different Korean restaurants.",
        "Nice!",
        valid_from=JUN,
    )
    assert "restated_by" not in memory.store.get(old.id).metadata


def test_non_authoritative_write_supersedes_nothing(tmp_path):
    memory = _memory(tmp_path, auto_supersede=True)
    old = memory.remember(
        "I've tried three different Korean restaurants recently.",
        "Sounds great!",
        valid_from=MAR,
    )
    memory.remember(
        "Now I've tried four different Korean restaurants.",
        "Nice!",
        valid_from=JUN,
        source="document",
    )
    assert "restated_by" not in memory.store.get(old.id).metadata
