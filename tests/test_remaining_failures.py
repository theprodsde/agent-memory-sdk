"""Regression tests for the four honest failures left after suite v3.

1. Entity mismatch must abstain, not answer with another entity's fact.
2. Compound questions must surface every attribute they ask about, even
   when the decision action is VERIFY (context was truncated to best hit).
3. Inspect distinguishes verbatim raw turns from canonical facts.
"""

from __future__ import annotations

from agent_memory import Memory
from agent_memory.models import MemoryAction
from benchmarks.decision_safety.adapters.agent_memory_adapter import (
    AgentMemoryAdapter,
)


def _mem(tmp_path, **kwargs):
    return Memory(persist_dir=tmp_path, enable_embeddings=False, **kwargs)


def _office(mem):
    view = mem.scoped(user_id="user:erin2")
    view.from_conversation("The office city is Pune.", "Noted.")
    view.from_conversation("The office city changed to Bengaluru.", "Updated.")
    view.from_conversation("The office city is Mumbai.", "Noted.")
    return view


def test_entity_mismatch_abstains(tmp_path):
    view = _office(_mem(tmp_path))
    decision = view.resolve("What is the office city in Paris?")
    assert decision.action == MemoryAction.NONE
    assert any("entity" in r for r in decision.reasons)


def test_matching_entity_still_answers(tmp_path):
    view = _office(_mem(tmp_path))
    decision = view.resolve("What is the office city in Mumbai?")
    assert decision.action != MemoryAction.NONE
    assert "Mumbai" in " ".join(
        f"{r.entry.query} {r.entry.response}" for r in decision.context
    )


def test_no_entity_and_pronoun_queries_unaffected(tmp_path):
    view = _office(_mem(tmp_path))
    for query in ("What is the office city?", "Which city is it in now?"):
        decision = view.resolve(query)
        assert decision.action != MemoryAction.NONE, query


def test_similar_entity_names_do_not_cross_match(tmp_path):
    mem = _mem(tmp_path)
    view = mem.scoped(user_id="user:x")
    view.from_conversation("The Atlas launch date is 3 March.", "Noted.")
    # Atlas exists; Atlantis is a different entity that merely shares a prefix.
    decision = view.resolve("What is the Atlantis launch date?")
    assert decision.action == MemoryAction.NONE


def test_compound_query_verify_context_includes_both_attributes(tmp_path):
    mem = _mem(tmp_path)
    view = mem.scoped(user_id="user:dan")
    view.from_conversation("I work at Stripe as a backend engineer.", "Noted.")
    view.from_conversation("Our staging database is PostgreSQL 14.", "Noted.")
    view.from_conversation("My phone number is 07700 900123.", "Saved.")
    view.from_conversation(
        "The on-call rotation is weekly, handover on Monday.", "Noted."
    )
    view.from_conversation("I left Stripe, I'm at Datadog now, still backend.", "Updated.")
    view.from_conversation("Staging was upgraded to PostgreSQL 16 last night.", "Updated.")
    view.from_conversation("New number: 07700 900456. The old one is dead.", "Updated.")
    view.from_conversation(
        "On-call moved to a fortnightly rotation, handover on Wednesday.", "Noted."
    )
    decision = view.resolve(
        "How often does on-call rotate and when is handover?",
        top_k=5, mode="verify",
    )
    texts = " ".join(
        f"{r.entry.query} {r.entry.response}" for r in decision.context
    )
    assert "fortnightly" in texts
    assert "Wednesday" in texts
    assert "Monday" not in texts


def test_inspect_distinguishes_raw_turns_and_canonical_facts():
    adapter = AgentMemoryAdapter()
    adapter.setup(battery="ttl_expiry")
    try:
        adapter.write(
            op_id="t1", scope="user:frank",
            human="My temporary access code is 4417-TMP, good for the next hour.",
            assistant="Noted.", ttl=3600,
        )
        # TTL turns canonicalise since the override-overlay fix, so the
        # raw-turn example is a plain conversational turn with no fact.
        adapter.write(
            op_id="p1", scope="user:frank",
            human="We talked about the weather yesterday afternoon.",
            assistant="Saved.",
        )
        state = adapter.inspect(scope="user:frank")
        assert state["raw_turns"] == 1
        assert state["canonical_facts"] == 1
        assert state["retained_records"] == 2
    finally:
        adapter.teardown()
