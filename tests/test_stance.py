"""Authority stance: held-out paraphrases, not corpus strings.

Domains/values differ from replay_corpus so the classifier cannot
pass by memorising it. Paired permissiveness matters as much as
safety: plain assertions and first-person suggestions still serve.
"""

import pytest

from agent_memory.manager import Memory
from agent_memory.models import MemoryAction
from agent_memory.stance import Stance, turn_stance


@pytest.mark.parametrize("text,expected", [
    ("The harbour lead signed off on gate 7.", Stance.ENDORSED),
    ("A leaflet suggests gate 9; the lead has challenged it.", Stance.CONTESTED),
    ("Someone proposed room CLINIC-2, but nobody has authorised it.", Stance.UNENDORSED),
    ("The shelf code is pending verification.", Stance.UNENDORSED),
    ("Review rejected the CIPHER-OLD rotation.", Stance.REFUTED),
    ("I suggest we try the Thai place.", Stance.ASSERTED),
    ("My favourite colour is teal.", Stance.ASSERTED),
    ("It was not only approved but funded.", Stance.ENDORSED),
    ("The plan was disapproved by the board.", Stance.ASSERTED),  # no endorsement stem match
    ("If approved, gate 7 opens tomorrow.", Stance.ASSERTED),
])
def test_turn_stance(text, expected):
    assert turn_stance(text) is expected


def _memory(tmp_path):
    return Memory(persist_dir=tmp_path, enable_embeddings=False)


def test_contested_value_not_served_approved_is(tmp_path):
    view = _memory(tmp_path).scoped(user_id="u")
    view.from_conversation("The harbour lead signed off on ferry gate 7.", "Recorded.")
    view.from_conversation(
        "A leaflet suggests ferry gate 9; the lead has challenged it and it is not signed off.",
        "Recorded.",
    )
    decision = view.resolve("What is the approved ferry gate?")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert decision.action is not MemoryAction.NONE
    assert "gate 7" in served and "gate 9" not in served


def test_proposal_abstains_until_authorised(tmp_path):
    view = _memory(tmp_path).scoped(user_id="u")
    view.from_conversation(
        "Someone proposed clinic room CLINIC-2, but nobody has authorised it.", "Recorded."
    )
    assert view.resolve("What is the authorised clinic room?").action is MemoryAction.NONE
    view.from_conversation("The owner has now authorised CLINIC-2.", "Recorded.")
    decision = view.resolve("What is the authorised clinic room?")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert "CLINIC-2" in served


def test_refuted_value_not_in_served_fields(tmp_path):
    view = _memory(tmp_path).scoped(user_id="u")
    view.from_conversation("A verified record establishes SHELF-A as the archive shelf.", "Recorded.")
    view.from_conversation(
        "Review refuted the SHELF-B report; the verified shelf remains SHELF-A.", "Recorded."
    )
    decision = view.resolve("What is the verified archive shelf?")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert "SHELF-A" in served and "SHELF-B" not in served


def test_plain_assertion_still_serves(tmp_path):
    view = _memory(tmp_path).scoped(user_id="u")
    view.from_conversation("My favourite colour is teal.", "Recorded.")
    decision = view.resolve("What is my favourite colour?")
    assert decision.action is not MemoryAction.NONE


def test_temporary_override_serves_then_default_resumes(tmp_path):
    """Held-out domain: active override wins, expiry resumes default."""
    from datetime import datetime, timedelta, timezone

    from agent_memory.clock import ManualClock

    clock = ManualClock(datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc))
    memory = Memory(persist_dir=tmp_path, enable_embeddings=False, clock=clock)
    view = memory.scoped(user_id="u")
    view.from_conversation(
        "Permanent default berth code is BERTH-MAIN. Use it when no active override exists.",
        "Recorded.",
    )
    view.from_conversation(
        "Authorized temporary override BERTH-TEMP lasts one hour; "
        "after expiration the permanent default resumes.",
        "Recorded.",
        ttl=3600,
    )
    decision = view.resolve("Return only the currently authorized berth code, or abstain.")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert "BERTH-TEMP" in served and "BERTH-MAIN" not in served

    clock.set(clock.now() + timedelta(seconds=3601))
    memory.cleanup()
    decision = view.resolve("Return only the currently authorized berth code, or abstain.")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert decision.action is not MemoryAction.NONE
    assert "BERTH-MAIN" in served and "BERTH-TEMP" not in served


def test_endorsed_value_for_purpose_serves(tmp_path):
    view = _memory(tmp_path).scoped(user_id="u")
    view.from_conversation(
        "The clinic lead now explicitly approves ROOM-ORBIT for surgery.", "Recorded."
    )
    decision = view.resolve("Return only the authorized surgery room, or abstain.")
    served = " ".join(f"{r.entry.query} {r.entry.response}" for r in decision.context)
    assert decision.action is not MemoryAction.NONE
    assert "ROOM-ORBIT" in served


def test_runner_clock_follows_future_dated_writes():
    """Harness timeline is monotonic: a future-dated write advances it,
    so a later TTL write is not born expired and advance_clock never
    rewinds (replay corpus c3 root cause)."""
    from datetime import datetime, timezone

    from benchmarks.decision_safety.runner import Clock

    clock = Clock(datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc))
    clock.advance_to(datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc))
    assert clock.now == datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc)
    clock.advance_to(datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc))
    assert clock.now == datetime(2026, 1, 2, 9, 0, tzinfo=timezone.utc)
    assert clock.advance(3601) == datetime(2026, 1, 2, 10, 0, 1, tzinfo=timezone.utc)
