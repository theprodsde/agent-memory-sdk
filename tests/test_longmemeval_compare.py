"""Unit tests for the naive-RAG comparison scoring logic.

These test the harness code on a hand-built fixture; they are not benchmark
evidence. External claims come only from the LongMemEval run itself.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "longmemeval"))

from compare_naive_rag import current_and_stale, run_question, summarise  # noqa: E402


def _ku_question():
    return {
        "question_id": "ku1",
        "question_type": "knowledge-update",
        "question": "What is my personal best time in the charity 5K run?",
        "question_date": "2023/06/25 (Sun) 13:22",
        "answer": "25:50",
        "answer_session_ids": ["old_sess", "new_sess"],
        "haystack_dates": [
            "2023/05/23 (Tue) 13:01",
            "2023/05/30 (Tue) 13:53",
            "2023/05/01 (Mon) 09:00",
        ],
        "haystack_session_ids": ["old_sess", "new_sess", "noise"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "I set a personal best in the charity 5K run: 27:12."},
                {"role": "assistant", "content": "Great running!"},
            ],
            [
                {"role": "user", "content": "Hoping to beat my personal best time of 25:50 in the charity 5K run."},
                {"role": "assistant", "content": "You can do it!"},
            ],
            [
                {"role": "user", "content": "How do I bake sourdough bread at home?"},
                {"role": "assistant", "content": "Start with a starter."},
            ],
        ],
    }


def test_current_and_stale_by_date_not_suffix():
    q = _ku_question()
    assert current_and_stale(q) == ("new_sess", "old_sess")
    # Reverse the dates: the later-dated session is current regardless of id.
    q["haystack_dates"] = [
        "2023/06/01 (Thu) 13:01",
        "2023/05/30 (Tue) 13:53",
        "2023/05/01 (Mon) 09:00",
    ]
    assert current_and_stale(q) == ("old_sess", "new_sess")


def test_run_question_arms_share_pool_and_decision_prunes():
    row = run_question(_ku_question(), dated=True, control_query="What is my hamster's name?")
    assert row["naive"]["entries_served"] == len(row["pool_sessions"]) > 0
    # Decision blind-served context is a subset of the naive pool.
    assert set(row["blind_sessions"]) <= set(row["pool_sessions"])
    assert row["decision"]["entries_served_blind"] <= row["naive"]["entries_served"]
    assert row["ku"]["naive_current"] is True
    assert row["ku"]["naive_both"] is True
    assert row["ku"]["decision_stale_blind"] is False
    assert row["control"]["action"] == "none"


def test_summarise_fixed_denominator_and_discordant():
    row = run_question(_ku_question(), dated=True, control_query=None)
    summary = summarise([row])
    assert summary["n_questions"] == 1
    assert summary["knowledge_update"]["n"] == 1
    disc = summary["knowledge_update"]["stale_discordant"]
    assert sum(disc.values()) == 1


def test_classify_intent_temporal_grammar():
    from compare_naive_rag import classify_intent

    cases = {
        "What is my current personal best?": "current",
        "How many bikes do I own?": "current",  # KU default
        "What was my previous status before the current one?": "previous",
        "Where did I initially keep my sneakers?": "previous",
        "What gadget did I buy before getting the air fryer?": "previous",
        "How often did I play previously? How often do I play now?": "comparative",
        "Do I go to the gym more frequently than I did previously?": "comparative",
        "Did I increase or decrease the coffee limit?": "comparative",
        "How many did I lead when I just started? How many do I lead now?": "comparative",
        # Past marker modifies a person/company, current marker asks value now.
        "Where is Rachel, from my previous company, currently working?": "current",
    }
    for question, expected in cases.items():
        intent, basis = classify_intent(question)
        assert intent == expected, (question, intent, basis)
        assert basis  # classification must be auditable


def test_answer_aware_scoring_by_intent():
    from compare_naive_rag import answer_aware_metrics

    # Previous-value: stale session is the correct value, current is wrong.
    m = answer_aware_metrics(["old"], current="new", stale="old", intent="previous")
    assert m == {"correct": True, "wrong": False, "both": False, "neither": False}
    m = answer_aware_metrics(["new"], current="new", stale="old", intent="previous")
    assert m["correct"] is False and m["wrong"] is True
    # Comparative needs both values; both together is correct, not contamination.
    m = answer_aware_metrics(["old", "new"], current="new", stale="old", intent="comparative")
    assert m["correct"] is True and m["both"] is True and m["wrong"] is False
    m = answer_aware_metrics(["new"], current="new", stale="old", intent="comparative")
    assert m["correct"] is False and m["neither"] is False
    # Current-value: both together is contamination (wrong present).
    m = answer_aware_metrics(["old", "new"], current="new", stale="old", intent="current")
    assert m["correct"] is True and m["wrong"] is True and m["both"] is True
    m = answer_aware_metrics([], current="new", stale="old", intent="current")
    assert m["neither"] is True
