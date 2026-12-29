"""Regression tests from the LongMemEval vs naive-RAG comparison (2026-12-28).

The public-dataset run exposed three decision-layer defects on dated
conversational memory:

1. Entity binding required *every* capitalised query token verbatim in a
   single entry, so compound questions ("Hawaii compared to Tokyo") and
   degree names ("Bachelor's degree in Computer Science") abstained even
   when the pool collectively covered every entity.
2. Context was truncated to the single best hit, dropping the second
   evidence session of multi-session questions.
3. An older, similar candidate could be served alongside (or instead of)
   its newer replacement when conversational ingestion created no
   supersession link.

These tests use realistic conversational memories, not dataset rows.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_memory import Memory, MemoryAction
from agent_memory.clock import ManualClock

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


@pytest.fixture
def memory(tmp_path: Path) -> Memory:
    return Memory(
        persist_dir=tmp_path / "mem",
        enable_embeddings=False,
        clock=ManualClock(NOW),
    )


def test_compound_question_entities_across_entries_do_not_abstain(
    memory: Memory,
) -> None:
    memory.remember(
        "My hotel in Hawaii cost 220 dollars per night.",
        "Noted: Hawaii hotel, 220 dollars per night.",
        valid_from=NOW - timedelta(days=20),
    )
    memory.remember(
        "My hotel in Tokyo cost 140 dollars per night.",
        "Noted: Tokyo hotel, 140 dollars per night.",
        valid_from=NOW - timedelta(days=10),
    )
    decision = memory.resolve(
        "How much more did I spend on accommodations per night in Hawaii "
        "compared to Tokyo?",
        top_k=5,
    )
    assert decision.action != MemoryAction.NONE
    served = " ".join(r.entry.response for r in decision.context)
    assert "Hawaii" in served
    assert "Tokyo" in served


def test_degree_name_capitals_do_not_abstain(memory: Memory) -> None:
    memory.remember(
        "I completed my bachelor's degree in computer science at Pune University.",
        "Congratulations on the computer science degree from Pune University.",
        valid_from=NOW - timedelta(days=60),
    )
    decision = memory.resolve(
        "Where did I complete my Bachelor's degree in Computer Science?",
        top_k=5,
    )
    assert decision.action != MemoryAction.NONE
    assert decision.context


def test_entity_nowhere_in_pool_still_abstains(memory: Memory) -> None:
    memory.remember(
        "What is the office city in Mumbai?",
        "The Mumbai office is in Andheri.",
        valid_from=NOW - timedelta(days=5),
    )
    decision = memory.resolve("What is the office city in Paris?", top_k=5)
    assert decision.action == MemoryAction.NONE
    assert any("entity mismatch" in r for r in decision.reasons)


def test_newer_similar_candidate_replaces_older_in_context(
    memory: Memory,
) -> None:
    memory.remember(
        "I go to the gym on Mondays, Wednesdays, and Fridays.",
        "Noted: gym on Mondays, Wednesdays, and Fridays.",
        valid_from=NOW - timedelta(days=90),
    )
    memory.remember(
        "Update on my gym routine: I now go to the gym on Tuesdays, "
        "Thursdays, and Saturdays.",
        "Noted: gym on Tuesdays, Thursdays, and Saturdays now.",
        valid_from=NOW - timedelta(days=7),
    )
    decision = memory.resolve(
        "Which days do I go to the gym?", top_k=5
    )
    assert decision.action != MemoryAction.NONE
    served = " ".join(
        r.entry.query + r.entry.response for r in decision.context
    )
    assert "Tuesdays" in served
    assert "Mondays" not in served


def test_dotted_acronym_entity_matches_plain_form(memory: Memory) -> None:
    memory.remember(
        "My parents have been staying with me in the U.S. for six months "
        "while their green card application is processed.",
        "Noted: parents in the U.S. for six months.",
        valid_from=NOW - timedelta(days=2),
    )
    decision = memory.resolve(
        "How long have my parents been staying with me in the US?",
        top_k=5,
    )
    assert decision.action != MemoryAction.NONE
