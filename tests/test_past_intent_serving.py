"""Past-intent serving: previous/comparative questions get history.

The answer-aware LongMemEval metric (2026-12-29) showed the decision
layer is current-biased: "what was my previous status?" served the
current value 75% of the time, comparative questions rarely got both
values. Context selection must follow the question's temporal intent:
previous -> older value primary, current value diagnostic;
comparative -> both values, labelled; current -> unchanged.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent_memory import Memory

MAR = datetime(2026, 3, 1, tzinfo=timezone.utc)
JUN = datetime(2026, 6, 1, tzinfo=timezone.utc)

# Newer statement matches likely question wording closely, so it ranks
# first in the pool — the shape where past-intent serving failed.
OLD_QUERY = "I go to the gym on Monday, Wednesday and Friday mornings."
OLD_RESPONSE = "Gym days noted: Monday, Wednesday, Friday."
NEW_QUERY = (
    "My gym schedule changed: I now go to the gym on Tuesday, "
    "Thursday and Saturday mornings instead."
)
NEW_RESPONSE = "Updated gym schedule noted: Tuesday, Thursday, Saturday."


def _memory(tmp_path, **kwargs) -> Memory:
    return Memory(persist_dir=str(tmp_path), enable_embeddings=False, **kwargs)


def _seed(memory):
    old = memory.remember(OLD_QUERY, OLD_RESPONSE, valid_from=MAR)
    new = memory.remember(NEW_QUERY, NEW_RESPONSE, valid_from=JUN)
    return old, new


def test_previous_question_serves_older_value_primary(tmp_path):
    memory = _memory(tmp_path)
    old, new = _seed(memory)
    decision = memory.resolve(
        "What was my previous gym schedule before it changed?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    diagnostic = [r.entry.id for r in decision.diagnostic_context]
    assert served and served[0] == old.id
    assert new.id not in served
    assert new.id in diagnostic
    assert any("previous" in reason for reason in decision.reasons)


def test_comparative_question_serves_both_values_labelled(tmp_path):
    memory = _memory(tmp_path)
    old, new = _seed(memory)
    decision = memory.resolve(
        "How did my gym schedule change — previously versus now?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert old.id in served
    assert new.id in served
    assert any("comparative" in reason for reason in decision.reasons)


def test_current_question_still_serves_newer_value(tmp_path):
    memory = _memory(tmp_path)
    old, new = _seed(memory)
    decision = memory.resolve(
        "What is my current gym schedule now?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == new.id
    assert old.id not in served


def test_as_of_read_unchanged_by_past_intent(tmp_path):
    memory = _memory(tmp_path)
    old, _new = _seed(memory)
    decision = memory.resolve(
        "What was my previous gym schedule on Monday Wednesday Friday mornings?",
        top_k=5, as_of=datetime(2026, 4, 1, tzinfo=timezone.utc),
    )
    served = [r.entry.id for r in decision.context]
    assert old.id in served
    assert not any("previous-value intent" in r for r in decision.reasons)


def test_past_marker_modifying_referent_still_serves_current(tmp_path):
    memory = _memory(tmp_path)
    old, new = _seed(memory)
    decision = memory.resolve(
        "What is my gym schedule now, after my previous schedule changed?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == new.id
    assert old.id not in served
