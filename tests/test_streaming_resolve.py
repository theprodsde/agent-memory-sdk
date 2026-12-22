"""Streaming resolve (#27): stage events, final decision identical to resolve().

The safety contract under test: streaming must not become a way around
abstention. Provisional candidates have passed eligibility and entity
binding but are not endorsed; the final event carries exactly the decision
``resolve()`` returns on the same input and store state.
"""

from __future__ import annotations

import pytest

from agent_memory.decision import DecisionEngine
from agent_memory.exceptions import DecisionError
from agent_memory.manager import Memory
from agent_memory.models import MemoryAction, MemoryEntry, RetrievalResult
from agent_memory.multiagent import IsolationMode, MultiAgentMemory
from agent_memory.streaming import ResolveEventKind


def _seed(memory: Memory) -> None:
    memory.remember("Which seat do I prefer?", "Window seat")
    memory.remember("What is the refund window?", "30 days")
    memory.remember("What is the office city in Mumbai?", "Mumbai office")


def _twin(tmp_path, name: str) -> Memory:
    memory = Memory(persist_dir=tmp_path / name, enable_embeddings=False)
    _seed(memory)
    return memory


def _assert_same_decision(streamed, resolved) -> None:
    assert streamed.action == resolved.action
    assert streamed.response == resolved.response
    assert streamed.confidence == pytest.approx(resolved.confidence, abs=1e-3)
    assert streamed.reasons == resolved.reasons
    # matched carries entry ids, which differ across the twin stores.
    assert len(streamed.matched) == len(resolved.matched)
    assert [r.entry.response for r in streamed.context] == [
        r.entry.response for r in resolved.context
    ]
    assert (streamed.memory.response if streamed.memory else None) == (
        resolved.memory.response if resolved.memory else None
    )


# --- event shape -------------------------------------------------------------


def test_stream_yields_candidates_then_final_decision(tmp_path) -> None:
    memory = _twin(tmp_path, "a")

    events = list(memory.stream_resolve("Which seat do I prefer?"))

    assert [e.kind for e in events] == [
        ResolveEventKind.CANDIDATES,
        ResolveEventKind.DECISION,
    ]
    candidates, final = events
    assert candidates.provisional is True
    assert candidates.decision is None
    assert candidates.candidates
    assert candidates.candidates[0].entry.response == "Window seat"
    assert final.provisional is False
    assert final.decision is not None
    assert final.decision.action == MemoryAction.REPLAY
    assert final.decision.response == "Window seat"
    assert [r.entry.id for r in final.candidates] == [
        r.entry.id for r in final.decision.context
    ]


def test_stream_on_empty_store_yields_empty_candidates_then_none(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "empty", enable_embeddings=False)

    events = list(memory.stream_resolve("anything?"))

    assert [e.kind for e in events] == [
        ResolveEventKind.CANDIDATES,
        ResolveEventKind.DECISION,
    ]
    assert events[0].candidates == []
    assert events[1].decision.action == MemoryAction.NONE


def test_stream_is_lazy_until_iterated(tmp_path) -> None:
    memory = _twin(tmp_path, "a")
    entry = memory.list()[0]

    stream = memory.stream_resolve("Which seat do I prefer?")
    # Creating the iterator must not run retrieval or record access.
    assert memory.get(entry.id).access_count == 0

    next(stream)
    stream.close()
    assert memory.get(entry.id).access_count == 0


# --- final decision identical to resolve() ------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "Which seat do I prefer?",
        "What is the refund window?",
        "What is the capital of France?",
        "What is the office city in Paris?",
    ],
)
def test_final_decision_matches_resolve(tmp_path, query: str) -> None:
    streamed_memory = _twin(tmp_path, "streamed")
    resolved_memory = _twin(tmp_path, "resolved")

    events = list(streamed_memory.stream_resolve(query))
    resolved = resolved_memory.resolve(query)

    _assert_same_decision(events[-1].decision, resolved)


@pytest.mark.parametrize("mode", ["auto", "replay", "restore", "verify"])
def test_final_decision_matches_resolve_per_mode(tmp_path, mode: str) -> None:
    streamed_memory = _twin(tmp_path, "streamed")
    resolved_memory = _twin(tmp_path, "resolved")
    query = "seat preference window"

    events = list(streamed_memory.stream_resolve(query, mode=mode))
    resolved = resolved_memory.resolve(query, mode=mode)

    _assert_same_decision(events[-1].decision, resolved)


class _StubRetriever:
    """Fixed candidate list; record_access is a no-op so runs are identical."""

    def __init__(self, results: list[RetrievalResult]) -> None:
        self._results = results

    def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN202
        return list(self._results)

    def record_access(self, entry):  # noqa: ANN001, ANN202
        return entry


def test_engine_stream_decision_is_exactly_decide() -> None:
    entry = MemoryEntry(query="Which seat do I prefer?", response="Window seat")
    result = RetrievalResult(
        entry=entry, semantic_score=0.99, keyword_score=0.99, final_score=0.99, rank=1
    )
    engine = DecisionEngine(_StubRetriever([result]))  # type: ignore[arg-type]

    events = list(engine.decide_stream("Which seat do I prefer?"))
    direct = engine.decide("Which seat do I prefer?")

    streamed = events[-1].decision.model_dump()
    expected = direct.model_dump()
    # Explain scores embed a recency term measured at call time; everything
    # else must be byte-identical between the two paths.
    assert streamed.pop("scores").keys() == expected.pop("scores").keys()
    assert streamed == expected


def test_engine_stream_propagates_retrieval_failure() -> None:
    class FailingRetriever:
        def retrieve(self, query, **kwargs):  # noqa: ANN001, ANN202
            raise RuntimeError("store down")

        def record_access(self, entry):  # noqa: ANN001, ANN202
            return entry

    engine = DecisionEngine(FailingRetriever())  # type: ignore[arg-type]
    stream = engine.decide_stream("anything?")
    with pytest.raises(DecisionError, match="Retrieval failed"):
        next(stream)


# --- abstention rules are not weakened ----------------------------------------


def test_entity_mismatch_never_appears_provisionally(tmp_path) -> None:
    memory = _twin(tmp_path, "a")

    events = list(memory.stream_resolve("What is the office city in Paris?"))

    assert events[0].candidates == []
    final = events[-1].decision
    assert final.action == MemoryAction.NONE
    assert final.response is None
    assert any("entity mismatch" in reason for reason in final.reasons)


def test_quarantined_memory_never_appears_provisionally(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    memory.remember("refund window", "30 days", type="fact", source="user")
    memory.remember("refund window", "365 days", type="fact", source="document")

    events = list(memory.stream_resolve("refund window"))

    surfaced = [r.entry.response for r in events[0].candidates]
    assert "365 days" not in surfaced
    final = events[-1].decision
    assert "365" not in (final.response or "")
    assert all("365" not in r.entry.response for r in final.context)


def test_early_break_records_no_access(tmp_path) -> None:
    memory = _twin(tmp_path, "a")
    seat = next(e for e in memory.list() if e.response == "Window seat")

    for event in memory.stream_resolve("Which seat do I prefer?"):
        assert event.kind == ResolveEventKind.CANDIDATES
        break

    assert memory.get(seat.id).access_count == 0

    # Consuming the full stream records the REPLAY access exactly once.
    list(memory.stream_resolve("Which seat do I prefer?"))
    assert memory.get(seat.id).access_count == 1


# --- isolation filters apply to the stream too --------------------------------


def test_where_filter_applies_before_candidates_event(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    memory.scoped(user_id="alice").remember("Which seat do I prefer?", "Window seat")
    memory.scoped(user_id="bob").remember("Which seat do I prefer?", "Aisle seat")

    events = list(
        memory.stream_resolve(
            "Which seat do I prefer?",
            where=lambda e: e.metadata.get("user_id") == "bob",
        )
    )

    assert [r.entry.response for r in events[0].candidates] == ["Aisle seat"]
    assert events[-1].decision.response == "Aisle seat"


def test_scoped_view_stream_stays_inside_the_view(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    memory.scoped(user_id="alice").remember("Which seat do I prefer?", "Window seat")
    memory.scoped(user_id="bob").remember("Which seat do I prefer?", "Aisle seat")

    events = list(memory.scoped(user_id="bob").stream_resolve("Which seat do I prefer?"))

    assert all(
        "Window" not in r.entry.response for r in events[0].candidates
    )
    assert events[-1].decision.response == "Aisle seat"


def test_multiagent_stream_caller_where_cannot_widen_isolation(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    agent_a = MultiAgentMemory(memory, agent_id="a", isolation=IsolationMode.ISOLATED)
    agent_b = MultiAgentMemory(memory, agent_id="b", isolation=IsolationMode.ISOLATED)
    agent_a.remember("Which seat do I prefer?", "Window seat")

    events = list(
        agent_b.stream_resolve(
            "Which seat do I prefer?", where=lambda entry: True
        )
    )

    assert events[0].candidates == []
    assert events[-1].decision.action == MemoryAction.NONE


# --- async variant -------------------------------------------------------------


async def test_astream_resolve_matches_sync(tmp_path) -> None:
    async_memory = _twin(tmp_path, "async")
    sync_memory = _twin(tmp_path, "sync")
    query = "Which seat do I prefer?"

    events = [event async for event in async_memory.astream_resolve(query)]
    resolved = sync_memory.resolve(query)

    assert [e.kind for e in events] == [
        ResolveEventKind.CANDIDATES,
        ResolveEventKind.DECISION,
    ]
    _assert_same_decision(events[-1].decision, resolved)


async def test_astream_resolve_on_scoped_view(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    memory.scoped(user_id="alice").remember("Which seat do I prefer?", "Window seat")

    events = [
        event
        async for event in memory.scoped(user_id="bob").astream_resolve(
            "Which seat do I prefer?"
        )
    ]

    assert events[0].candidates == []
    assert events[-1].decision.action == MemoryAction.NONE
