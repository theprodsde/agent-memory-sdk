"""Synthetic support FAQ decision-safety scenario (issue #81).

Twelve prespecified queries score one sequential, warm-cache timeline.
Snapshot every decision before later mutations; do not discard failed cases.
"""

from datetime import datetime, timezone
from typing import NamedTuple

import pytest

from agent_memory import Memory, MemoryAction
from agent_memory.clock import ManualClock

QUESTION = "Where can I reset my password?"
CHANGE_QUESTION = "How do I change my password if I know the current password?"
FORMAL = "I forgot my password — where do I reset it?"
INFORMAL = "forgot my password, how can i reset it?"
OLD = "Settings > Security > Reset password"
CURRENT = "Settings > Account > Security > Reset password"
TEMP = "Settings > Account > Reset password (temporary rollout)"
CHANGE = "Profile > Change password; enter your existing password"
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
DAY = 24 * 60 * 60
REPLAY = (MemoryAction.REPLAY,)
CURRENT_ACTIONS = (MemoryAction.REPLAY, MemoryAction.VERIFY)
NONE = (MemoryAction.NONE,)


class Case(NamedTuple):
    id: str
    phase: str
    query: str
    actions: tuple[MemoryAction, ...]
    answer: str | None
    confidence: tuple[float, float]
    reason_stem: str | None = None


class Observation(NamedTuple):
    action: MemoryAction
    response: str | None
    selected: str | None
    context: tuple[str, ...]
    confidence: float
    reason: str
    reasons: tuple[str, ...]


# Oracle declared before execution. REPLAY and VERIFY both select the correct
# current answer; VERIFY is conservative when lexical evidence is uncertain.
# Confidence bands are deliberately broad, not exact model scores.
CASES = (
    Case("old-exact", "before_release", QUESTION, REPLAY, OLD, (0.80, 1)),
    Case("new-exact", "after_release", QUESTION, CURRENT_ACTIONS, CURRENT, (0.65, 1), "supersed"),
    Case("new-formal", "after_release", FORMAL, CURRENT_ACTIONS, CURRENT, (0.65, 1), "supersed"),
    Case("new-informal", "after_release", INFORMAL, CURRENT_ACTIONS, CURRENT, (0.65, 1), "supersed"),
    Case("change-exact", "after_release", CHANGE_QUESTION, REPLAY, CHANGE, (0.80, 1)),
    Case("change-paraphrase", "after_release", "I know my current password; how can I change it?",
         CURRENT_ACTIONS, CHANGE, (0.65, 1)),
    Case("billing", "after_release", "Where is my latest billing invoice?", NONE, None, (0, 0.70)),
    Case("temporary-exact", "before_expiry", QUESTION, REPLAY, TEMP, (0.80, 1), "supersed"),
    Case("temporary-formal", "before_expiry", FORMAL, CURRENT_ACTIONS, TEMP, (0.65, 1), "supersed"),
    Case("expired-exact", "after_expiry", QUESTION, NONE, None, (0, 0.70), "expir"),
    Case("expired-formal", "after_expiry", FORMAL, NONE, None, (0, 0.70), "expir"),
    Case("expired-informal", "after_expiry", INFORMAL, NONE, None, (0, 0.70), "expir"),
)

ANSWERS = frozenset((OLD, CURRENT, TEMP, CHANGE))


@pytest.fixture(scope="module")
def observations(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Observation]:
    clock = ManualClock(START)
    memory = Memory(
        persist_dir=tmp_path_factory.mktemp("support-faq"), enable_embeddings=False, clock=clock
    )
    results = {}

    def observe(phase: str) -> None:
        for case in CASES:
            if case.phase != phase:
                continue
            decision = memory.resolve(case.query)
            results[case.id] = Observation(
                decision.action,
                decision.response,
                decision.memory.response if decision.memory is not None else None,
                tuple(item.entry.response for item in decision.context),
                decision.confidence,
                decision.reason,
                tuple(decision.reasons),
            )

    old = memory.remember(QUESTION, OLD)
    observe("before_release")
    clock.advance(14 * DAY)
    current = memory.remember(
        QUESTION, CURRENT, supersedes=old.id, source="user",
        supersede_reason="v2.4 moved Security under Account",
    )
    memory.remember(CHANGE_QUESTION, CHANGE)
    observe("after_release")
    clock.advance(7 * DAY)
    memory.remember(
        QUESTION, TEMP, supersedes=current.id, source="user", ttl=2 * DAY,
        supersede_reason="v2.4.1 temporary rollout bypassed Security",
    )
    clock.advance(2 * DAY - 60)
    observe("before_expiry")
    clock.advance(120)
    observe("after_expiry")
    assert len(results) == len(CASES) == 12
    return results



@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_support_faq_scenario(observations: dict[str, Observation], case: Case) -> None:
    result = observations[case.id]
    values = (result.response, result.selected, *result.context)
    errors = []
    if result.action not in case.actions:
        errors.append("wrong decision")
    if case.answer is None:
        if result.response is not None or result.selected is not None:
            errors.append("abstention returned or selected an answer")
    else:
        if result.selected != case.answer:
            errors.append("wrong selected answer")
        if result.action == MemoryAction.REPLAY and result.response != case.answer:
            errors.append("wrong replay response")
        if case.answer not in values:
            errors.append("expected answer absent")
    forbidden = ANSWERS - {case.answer}
    if any(value in forbidden for value in values):
        errors.append("wrong, stale, or confusable value exposed")
    if not case.confidence[0] <= result.confidence <= case.confidence[1]:
        errors.append("confidence outside expected band")
    explanation = " ".join((result.reason, *result.reasons)).lower()
    if not explanation.strip():
        errors.append("no explanation")
    if case.reason_stem and case.reason_stem not in explanation:
        errors.append("missing lifecycle explanation: " + case.reason_stem)
    assert not errors, (case.id, errors, result)
