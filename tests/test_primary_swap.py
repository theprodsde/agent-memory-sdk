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


def test_templated_neighbours_do_not_supersede_paraphrase_match(tmp_path):
    """Near-duplicate templates are distinct instances, not updates.

    "postgres task 12" paraphrased must not be demoted as superseded by
    newer templated neighbours that answer a different domain
    ("onboarding task 12") or a different instance ("postgres task
    24"): neither covers the query as well as the match itself, so
    neither is evidence of an updated value (CI 2026-12-29, PR #101:
    onboarding served for a postgres question).
    """
    memory = _memory(tmp_path)
    match = memory.remember(
        "How do I handle postgres task number 12?",
        "Run the migration in migrations/12.sql inside a transaction.",
        tags=["postgres"],
        valid_from=MAR,
    )
    memory.remember(
        "How do I handle onboarding task number 12?",
        "New hire task 12 is tracked in the onboarding board.",
        tags=["onboarding"],
        valid_from=JUN,
    )
    memory.remember(
        "How do I handle postgres task number 24?",
        "Run the migration in migrations/24.sql inside a transaction.",
        tags=["postgres"],
        valid_from=JUN,
    )
    decision = memory.resolve(
        "What's the process for postgres task 12?", top_k=5
    )
    assert decision.context
    assert decision.context[0].entry.id == match.id


def test_untagged_templated_neighbours_do_not_supersede_match(tmp_path):
    """Template structure alone (no tags) marks distinct instances."""
    memory = _memory(tmp_path)
    match = memory.remember(
        "How do I handle postgres task number 12?",
        "Run the migration in migrations/12.sql inside a transaction.",
        valid_from=MAR,
    )
    memory.remember(
        "How do I handle onboarding task number 12?",
        "New hire task 12 is tracked in the onboarding board.",
        valid_from=JUN,
    )
    memory.remember(
        "How do I handle postgres task number 24?",
        "Run the migration in migrations/24.sql inside a transaction.",
        valid_from=JUN,
    )
    decision = memory.resolve(
        "What's the process for postgres task 12?", top_k=5
    )
    assert decision.context
    assert decision.context[0].entry.id == match.id


def test_reworded_update_supersedes_despite_low_query_coverage(tmp_path):
    """A genuine update reworded around a long turn covers few of the
    question's tokens ("many/currently/own") — that is not a templated
    neighbour, so the coverage gate must not protect the stale value.
    LongMemEval 2026-12-29: the unconditional gate flipped six
    knowledge-update rows stale (KU correct 94.4% -> 88.9%)."""
    memory = _memory(tmp_path)
    stale = memory.remember(
        "I currently own three bikes: a road bike for century rides, "
        "a mountain bike for trail rides, and a commuter bike for "
        "daily rides to work, and I ride each of them every week.",
        "Three bikes, each with a purpose: road, mountain, commuter.",
        valid_from=MAR,
    )
    current = memory.remember(
        "Thanks for the route tips. My new hybrid bike joins the road "
        "bike, mountain bike and commuter bike I already own and ride "
        "on trails, century rides and daily commutes, so I will have "
        "four bikes with me on the trip.",
        "Four bikes now: road, mountain, commuter and the new hybrid.",
        valid_from=JUN,
    )
    decision = memory.resolve(
        "How many bikes do I currently own?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == current.id
    assert stale.id not in served


def test_same_instance_templated_update_still_supersedes(tmp_path):
    """Near-duplicate stored question, same slot values, newer answer:
    a real update to the same instance must still retire the old one."""
    memory = _memory(tmp_path)
    stale = memory.remember(
        "How do I handle postgres task number 12?",
        "Run the migration in migrations/12.sql inside a transaction.",
        tags=["postgres"],
        valid_from=MAR,
    )
    current = memory.remember(
        "How do I handle postgres task number 12?",
        "Use the new runner: pg-migrate apply 12, then verify checksums.",
        tags=["postgres"],
        valid_from=JUN,
    )
    decision = memory.resolve(
        "What's the process for postgres task 12?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    assert served and served[0] == current.id
    assert stale.id not in served


def test_templated_update_at_exact_coverage_boundary_supersedes(tmp_path):
    """Same question frame, same trip, newer plan: coverage retained
    is exactly the 0.8 bar (4 of 6 query tokens vs 5 of 6), which
    must pass — not fail on floating-point representation."""
    memory = _memory(tmp_path)
    stale = memory.remember(
        "I am planning a birthday trip to Hawaii and I was wondering "
        "if you could recommend some good hiking trails on Kauai?",
        "Kauai hiking trails: Kalalau, Waimea Canyon, Sleeping Giant.",
        valid_from=MAR,
    )
    current = memory.remember(
        "I am planning a birthday trip to Hawaii in October and I was "
        "wondering if you could recommend some good snorkeling spots "
        "on the island? I am actually planning to stay on Oahu.",
        "Oahu snorkeling: Hanauma Bay and Shark's Cove.",
        valid_from=JUN,
    )
    decision = memory.resolve(
        "Where am I planning to stay for my birthday trip to Hawaii?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert current.id in served
    assert stale.id not in served
