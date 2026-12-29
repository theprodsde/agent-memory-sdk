"""Context-admission rules: comparative pairs, split similarity bars.

LongMemEval answer-aware analysis (2026-12-29) left three admission
defects, each reproduced here with realistic memories, not dataset rows:

1. A comparative question ("more frequently than previously?") dropped
   the newer value when it was soft-linked to the older primary but
   scored just below the supporting relevance floor and was not
   wording-redundant with the primary — the pair admission required
   redundancy, which a reworded update does not have.
2. One ``similar_jaccard`` bar served three different roles (stale
   pruning, supporting redundancy, same-thing pair evidence), so
   loosening supporting admission to recover multi-session evidence
   also weakened stale pruning and served the wrong value. The roles
   need independent injected bars.
3. REPLAY/VERIFY finalisation dropped temporal intent, so comparative
   context selection silently reverted to current-intent rules.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent_memory import Memory
from agent_memory.decision import DecisionEngine
from agent_memory.decision_context import DecisionConfig
from agent_memory.models import MemoryEntry, RetrievalResult

MAR = datetime(2026, 3, 1, tzinfo=timezone.utc)
JUN = datetime(2026, 6, 1, tzinfo=timezone.utc)


class _FakeRetriever:
    """Pool fixed by the test; decision logic is the unit under test."""

    def __init__(self, results):
        self._results = results

    def retrieve(self, query, **kwargs):
        return list(self._results)

    def lifecycle_evidence(self, query, **kwargs):
        return []

    def record_access(self, entry):
        return entry

    def is_store_empty(self):
        return False


def _result(query, response, *, score, valid_from, metadata=None,
            entry_id=None, requires_verification=False):
    entry = MemoryEntry(
        query=query,
        response=response,
        valid_from=valid_from,
        metadata=metadata or {},
        requires_verification=requires_verification,
    )
    if entry_id:
        entry.id = entry_id
    return RetrievalResult(
        entry=entry, semantic_score=score, keyword_score=score,
        final_score=score,
    )


def _engine(results, config=None):
    return DecisionEngine(
        _FakeRetriever(results), config=config or DecisionConfig()
    )


# Older statement matches the comparative question wording; the newer
# update is reworded (low wording overlap, relevance just below the
# supporting floor) but ingestion soft-linked it as a restatement.
OLD = _result(
    "I go to the gym on Tuesdays, Thursdays and Saturdays.",
    "Gym days noted: Tuesday, Thursday, Saturday.",
    score=0.70, valid_from=MAR, entry_id="old-gym",
)
NEW_LINKED = _result(
    "Weekly routine update: training sessions now happen four mornings "
    "each week before work, plus a long Sunday ride.",
    "Routine noted: four training mornings weekly.",
    score=0.29, valid_from=JUN, entry_id="new-gym",
    metadata={"restates": "old-gym"},
)
DISTRACTOR = _result(
    "I changed the water in the fish tank more frequently this month.",
    "Tank water changes noted.",
    score=0.29, valid_from=JUN, entry_id="tank",
)


def test_comparative_soft_linked_pair_both_served():
    decision = _engine([OLD, NEW_LINKED]).decide(
        "Do I go to the gym more frequently than I did previously?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert "old-gym" in served
    assert "new-gym" in served


def test_comparative_unlinked_distractor_not_admitted_as_pair():
    decision = _engine([OLD, DISTRACTOR]).decide(
        "Do I go to the gym more frequently than I did previously?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert "old-gym" in served
    assert "tank" not in served


def test_replay_keeps_comparative_intent():
    exact = _result(
        "Do I go to the gym more frequently than I did previously?",
        "Yes: four mornings a week now, three before.",
        score=0.92, valid_from=JUN, entry_id="exact",
    )
    older = _result(
        "I go to the gym on Tuesdays, Thursdays and Saturdays, "
        "three mornings a week before work.",
        "Gym days noted: Tuesday, Thursday, Saturday.",
        score=0.60, valid_from=MAR, entry_id="older",
    )
    decision = _engine([exact, older]).decide(
        "Do I go to the gym more frequently than I did previously?",
        top_k=5,
    )
    assert decision.action.value == "replay"
    served = [r.entry.id for r in decision.context]
    assert "older" in served
    assert any("comparative" in reason for reason in decision.reasons)


def test_verify_keeps_comparative_intent():
    flagged = _result(
        "I go to the gym four mornings a week now.",
        "Gym noted: four mornings weekly.",
        score=0.70, valid_from=JUN, entry_id="flagged",
        requires_verification=True,
    )
    older = _result(
        "I go to the gym on Tuesdays, Thursdays and Saturdays, "
        "three mornings a week before work.",
        "Gym days noted: Tuesday, Thursday, Saturday.",
        score=0.60, valid_from=MAR, entry_id="older",
    )
    decision = _engine([flagged, older]).decide(
        "Do I go to the gym more frequently than I did previously?",
        top_k=5,
    )
    assert decision.action.value == "verify"
    served = [r.entry.id for r in decision.context]
    assert "older" in served
    assert any("comparative" in reason for reason in decision.reasons)


# Two same-date, similarly worded candidates: no supersession (neither
# is newer), so only the supporting-redundancy bar decides admission.
PRIMARY = _result(
    "The office in Pune has a gym, a cafeteria and parking for "
    "employees who cycle to work.",
    "Pune office noted: gym, cafeteria, cycle parking.",
    score=0.70, valid_from=MAR, entry_id="pune-office",
)
SIMILAR_SUPPORT = _result(
    "The office in Pune also has a library, a cafeteria and parking "
    "for employees who drive to work.",
    "Pune office noted: library, cafeteria, car parking.",
    score=0.55, valid_from=MAR, entry_id="pune-library",
)


def test_supporting_redundancy_bar_is_independent():
    query = "What facilities does the Pune office have?"
    strict = _engine(
        [PRIMARY, SIMILAR_SUPPORT],
        DecisionConfig(supporting_redundancy_jaccard=0.05),
    ).decide(query, top_k=5)
    assert "pune-library" not in [r.entry.id for r in strict.context]

    loose = _engine(
        [PRIMARY, SIMILAR_SUPPORT],
        DecisionConfig(supporting_redundancy_jaccard=0.60),
    ).decide(query, top_k=5)
    assert "pune-library" in [r.entry.id for r in loose.context]


def test_supersede_bar_is_independent_of_redundancy():
    # Older similar candidate against a newer primary: stale pruning
    # alone decides, with redundancy admission held loose.
    newer = _result(
        "The office in Pune has a gym, a cafeteria and parking for "
        "employees who cycle to work.",
        "Pune office noted: gym, cafeteria, cycle parking.",
        score=0.70, valid_from=JUN, entry_id="pune-new",
    )
    older = _result(
        "The office in Pune also has a library, a cafeteria and parking "
        "for employees who drive to work.",
        "Pune office noted: library, cafeteria, car parking.",
        # More relevant than the newer primary, so only the supersede
        # bar (not the older-similar support guard) can prune it.
        score=0.75, valid_from=MAR, entry_id="pune-old",
    )
    query = "What facilities does the Pune office have?"
    pruned = _engine(
        [newer, older],
        DecisionConfig(
            supersede_jaccard=0.05, supporting_redundancy_jaccard=0.60
        ),
    ).decide(query, top_k=5)
    assert "pune-old" not in [r.entry.id for r in pruned.context]

    kept = _engine(
        [newer, older],
        DecisionConfig(
            supersede_jaccard=0.60, supporting_redundancy_jaccard=0.60
        ),
    ).decide(query, top_k=5)
    assert "pune-old" in [r.entry.id for r in kept.context]


def test_memory_accepts_injected_decision_config(tmp_path):
    memory = Memory(
        persist_dir=str(tmp_path),
        enable_embeddings=False,
        decision_config=DecisionConfig(max_context=1),
    )
    memory.remember(
        "My hotel in Hawaii cost 220 dollars per night.",
        "Noted: Hawaii hotel, 220 dollars per night.",
        valid_from=MAR,
    )
    memory.remember(
        "My hotel in Tokyo cost 140 dollars per night.",
        "Noted: Tokyo hotel, 140 dollars per night.",
        valid_from=JUN,
    )
    decision = memory.resolve(
        "How much more did I spend on accommodations per night in "
        "Hawaii compared to Tokyo?",
        top_k=5,
    )
    assert len(decision.context) == 1


def test_redundant_support_admitted_on_coverage_gain():
    # Similar wording to the primary (redundant at the default bar) but
    # covers a query aspect the primary misses ("library"): that is
    # evidence for another part of the question, not a restatement.
    query = "Does the Pune office have a gym and a library?"
    gained = _engine(
        [PRIMARY, SIMILAR_SUPPORT],
        DecisionConfig(supporting_coverage_gain=0.1),
    ).decide(query, top_k=5)
    assert "pune-library" in [r.entry.id for r in gained.context]

    # Same pair, question the primary already covers: no gain, the
    # similar candidate stays diagnostic.
    no_gain = _engine(
        [PRIMARY, SIMILAR_SUPPORT],
        DecisionConfig(supporting_coverage_gain=0.1),
    ).decide("Does the Pune office have a gym and a cafeteria?", top_k=5)
    assert "pune-library" not in [r.entry.id for r in no_gain.context]


def test_older_similar_support_pruned_without_current_marker():
    # Default temporal intent is current: an older candidate similar to
    # the newer primary is the stale value riding along, even when the
    # question carries no explicit "current/now" marker. It earns a
    # slot only by covering query tokens the primary misses.
    newer = _result(
        "I attend yoga classes three times a week for my anxiety.",
        "Yoga noted: three times a week.",
        score=0.80, valid_from=JUN, entry_id="yoga-new",
    )
    older = _result(
        "I attend yoga classes twice a week for my anxiety and sleep.",
        "Yoga noted: twice a week.",
        score=0.60, valid_from=MAR, entry_id="yoga-old",
    )
    config = DecisionConfig(supporting_coverage_gain=0.15)
    decision = _engine([newer, older], config).decide(
        "How often do I attend yoga classes for my anxiety?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    assert "yoga-new" in served
    assert "yoga-old" not in served

    # An older entry covering an aspect the primary misses, without
    # restating the primary's statement, is complementary evidence.
    complementary = _result(
        "Evening stretching and breathing exercises before bed have "
        "improved my sleep quality a lot this spring.",
        "Sleep noted: stretching and breathing before bed help.",
        score=0.60, valid_from=MAR, entry_id="sleep-old",
    )
    decision = _engine([newer, complementary], config).decide(
        "How do yoga classes help my anxiety and sleep?", top_k=5
    )
    served = [r.entry.id for r in decision.context]
    assert "sleep-old" in served


def test_entity_plural_matches_singular_in_store():
    # "Hiltons" in the question, "Hilton" in the memory: plural
    # folding mirrors content_tokens; exact-token matching abstained.
    entry = _result(
        "I stayed at a Hilton near the airport last week.",
        "Noted: Hilton stay near the airport.",
        score=0.70, valid_from=MAR, entry_id="hilton",
    )
    decision = _engine([entry]).decide(
        "How many Hiltons have I stayed at?", top_k=5
    )
    assert decision.action.value != "none"
    assert "hilton" in [r.entry.id for r in decision.context]


def test_supporting_slots_considered_by_relevance_not_pool_order():
    # Pool order is composite score (recency/confidence diluted);
    # scarce supporting slots should go to the most query-relevant
    # candidates first.
    primary = _result(
        "My hotel in Hawaii cost 220 dollars per night.",
        "Noted: Hawaii hotel.",
        score=0.80, valid_from=MAR, entry_id="hawaii",
    )
    distractor = _result(
        "I read a magazine about hotels and travel deals.",
        "Noted: travel magazine.",
        score=0.40, valid_from=MAR, entry_id="magazine",
    )
    distractor.final_score = 0.75  # fresh/confident, weakly relevant
    evidence = _result(
        "Tokyo lodging ran 140 dollars nightly during the spring trip, "
        "near the station with breakfast included and a late checkout.",
        "Noted: Tokyo lodging, 140 dollars nightly.",
        score=0.65, valid_from=MAR, entry_id="tokyo",
    )
    evidence.final_score = 0.55
    decision = _engine(
        [primary, distractor, evidence],
        DecisionConfig(max_context=2, supporting_redundancy_jaccard=0.2),
    ).decide(
        "How much did hotels cost per night in each city?",
        top_k=5,
    )
    served = [r.entry.id for r in decision.context]
    assert "tokyo" in served
    assert "magazine" not in served
