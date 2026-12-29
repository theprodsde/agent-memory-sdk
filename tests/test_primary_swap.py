"""Read-time primary swap: newer similar candidate replaces older primary.

Conversational pools often rank the stale statement first because it
matches the question wording, while its replacement — same topic, newer
date, slightly weaker lexical match — sits lower in the pool and is
pruned as redundant. The swap promotes the newer candidate to primary
and moves the older one to diagnostic context, with the reason named.

Precision first: exact question matches, previous-value questions,
``as_of`` reads, different entities, cross-identity and
non-authoritative candidates never swap.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent_memory import Memory

MAR = datetime(2026, 3, 1, tzinfo=timezone.utc)
JUN = datetime(2026, 6, 1, tzinfo=timezone.utc)

# Old statement matches the question wording closely; the newer one
# shares only the topic vocabulary (Rachel / moved) amid a longer,
# differently-worded update — the LongMemEval knowledge-update shape.
OLD_QUERY = (
    "My friend Rachel recently moved to a new apartment in Chicago. "
    "I am visiting her there soon and want dinner and sightseeing "
    "ideas near her neighborhood, plus weather advice for travel."
)
OLD_RESPONSE = "Chicago in spring is lovely for a visit."
NEW_QUERY = (
    "Rachel just moved back to the suburbs near her family home. "
    "Rent is cheaper, the commute is longer, and she wanted a garden, "
    "quiet streets, good schools, parks and a train station nearby "
    "after years of city noise, traffic, crowds and small rooms."
)
NEW_RESPONSE = "The suburbs sound like a calmer pace for her."
QUESTION = "Where did Rachel move to after her recent relocation?"


def _memory(tmp_path, **kwargs) -> Memory:
    return Memory(persist_dir=str(tmp_path), enable_embeddings=False, **kwargs)


def _seed(memory, **new_kwargs):
    old = memory.remember(OLD_QUERY, OLD_RESPONSE, valid_from=MAR)
    new = memory.remember(NEW_QUERY, NEW_RESPONSE, valid_from=JUN, **new_kwargs)
    return old, new


def test_newer_similar_candidate_swaps_into_primary(tmp_path):
    memory = _memory(tmp_path)
    old, new = _seed(memory)
    decision = memory.resolve(QUESTION, top_k=5)
    served = [r.entry.id for r in decision.context]
    diagnostic = [r.entry.id for r in decision.diagnostic_context]
    assert served and served[0] == new.id
    assert old.id not in served
    assert old.id in diagnostic
    assert any("primary swap" in reason for reason in decision.reasons)


def test_previous_value_question_never_swaps(tmp_path):
    memory = _memory(tmp_path)
    old, _new = _seed(memory)
    decision = memory.resolve(
        "Where did Rachel live previously, before her recent relocation?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == old.id
    assert not any("primary swap" in r for r in decision.reasons)


def test_as_of_read_never_swaps(tmp_path):
    memory = _memory(tmp_path)
    old, _new = _seed(memory)
    decision = memory.resolve(QUESTION, top_k=5, as_of=MAR)
    served = [r.entry.id for r in decision.context]
    assert old.id in served
    assert not any("primary swap" in r for r in decision.reasons)


def test_exact_question_match_never_swaps_away(tmp_path):
    memory = _memory(tmp_path)
    old = memory.remember(QUESTION, "Chicago.", valid_from=MAR)
    memory.remember(NEW_QUERY, NEW_RESPONSE, valid_from=JUN)
    decision = memory.resolve(QUESTION, top_k=5)
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == old.id
    assert not any("primary swap" in r for r in decision.reasons)


def test_different_entity_newer_candidate_never_swaps(tmp_path):
    memory = _memory(tmp_path)
    old, _new = _seed(memory)
    memory.remember(
        "Priya just moved back to the suburbs near her family home. "
        "Rent is cheaper, the commute is longer, and she wanted a "
        "garden, quiet streets, good schools, parks and a train "
        "station nearby after years of city noise and traffic.",
        "The suburbs sound calmer for Priya.",
        valid_from=JUN,
    )
    decision = memory.resolve(QUESTION, top_k=5)
    served = [r.entry.id for r in decision.context]
    # Rachel's newer update may swap in; Priya's must not be primary.
    assert served
    assert "Priya" not in decision.context[0].entry.query
    assert old.id not in served or served[0] == old.id


def test_non_authoritative_newer_candidate_never_swaps(tmp_path):
    memory = _memory(tmp_path)
    old = memory.remember(OLD_QUERY, OLD_RESPONSE, valid_from=MAR)
    memory.remember(
        NEW_QUERY, NEW_RESPONSE, valid_from=JUN, source="document"
    )
    decision = memory.resolve(QUESTION, top_k=5)
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == old.id
    assert not any("primary swap" in r for r in decision.reasons)
