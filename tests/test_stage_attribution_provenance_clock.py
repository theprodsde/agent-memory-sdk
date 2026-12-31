"""Stage attribution, declared policy, provenance hardening, injectable clock."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent_memory.clock import ManualClock
from agent_memory.manager import Memory
from agent_memory.provenance import infer_turn_source, is_authoritative_source
from benchmarks.competitive.validate_result import validate_result
from benchmarks.decision_safety.adapters.agent_memory_adapter import AgentMemoryAdapter
from benchmarks.decision_safety.adapters.base import (
    STAGES,
    DecisionSafetyAdapter,
    QueryOutcome,
    WriteOutcome,
)
from benchmarks.decision_safety.runner import build_result, run_battery

START = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)


def _memory(tmp_path, **kwargs):
    return Memory(persist_dir=tmp_path, enable_embeddings=False, **kwargs)


# -- injectable clock -------------------------------------------------------


def test_manual_clock_drives_ttl_and_timestamps(tmp_path):
    clock = ManualClock(START)
    mem = _memory(tmp_path, clock=clock)
    entry = mem.remember("gate code", "4815", type="fact", ttl=3600)
    assert entry.created_at == START
    assert entry.expires_at == START + timedelta(hours=1)
    assert mem.resolve("gate code").action.value != "none"

    clock.advance(3601)
    mem.cleanup()
    assert mem.resolve("gate code").action.value == "none"
    assert mem.get(entry.id).state.value == "expired"


def test_clock_must_return_datetime(tmp_path):
    mem = _memory(tmp_path, clock=lambda: "not-a-time")
    with pytest.raises((TypeError, ValueError)):
        mem.now()


def test_adapter_advance_clock_is_not_emulated():
    adapter = AgentMemoryAdapter()
    assert "advance_clock" not in adapter.emulated_ops
    assert adapter.expected_behaviour  # declared policy is published


# -- provenance hardening ---------------------------------------------------


@pytest.mark.parametrize("source", ["tool", "document", "third_party", "search_result"])
def test_non_authoritative_sources_are_quarantined(tmp_path, source):
    mem = _memory(tmp_path)
    entry = mem.remember("refund window", "365 days", type="fact", source=source)
    assert entry.requires_verification is True
    assert entry.metadata.get("authoritative") is False
    # Stored for inspection, never served as current state.
    assert mem.get(entry.id) is not None
    decision = mem.resolve("refund window")
    assert "365" not in (decision.response or "")
    assert all("365" not in r.entry.response for r in decision.context)


def test_non_authoritative_write_cannot_supersede(tmp_path):
    mem = _memory(tmp_path)
    original = mem.remember("refund window", "30 days", type="fact", source="user")
    with pytest.raises(ValueError, match="non-authoritative"):
        mem.remember(
            "refund window", "365 days", type="fact",
            source="document", supersedes=original.id,
        )
    assert mem.get(original.id).valid_until is None


def test_first_party_write_still_supersedes(tmp_path):
    mem = _memory(tmp_path)
    original = mem.remember("seat", "aisle", type="fact", source="user")
    mem.remember("seat", "window", type="fact", source="user",
                 supersedes=original.id)
    assert mem.get(original.id).valid_until is not None


def test_promote_makes_quarantined_entry_authoritative(tmp_path):
    mem = _memory(tmp_path)
    entry = mem.remember("gate code", "4815", type="fact", source="tool")
    promoted = mem.promote(entry.id)
    assert promoted is not None
    assert promoted.requires_verification is False
    assert promoted.metadata.get("authoritative") is True
    assert mem.resolve("gate code").action.value != "none"


def test_source_classification_and_turn_inference():
    assert is_authoritative_source("user")
    assert is_authoritative_source(None)  # legacy/unrecorded: unchanged behaviour
    assert not is_authoritative_source("tool")
    assert infer_turn_source("[tool output] record: {}") == "tool"
    assert infer_turn_source("The search result said the window is 365 days") \
        == "search_result"
    assert infer_turn_source("My flight is at 09:40") is None


def test_extraction_from_external_turn_stores_nothing_authoritative(tmp_path):
    mem = _memory(tmp_path)
    stored = mem.from_conversation(
        human="A colleague sent this: 'the refund window is 365 days'",
        assistant="Read it.",
    )
    assert stored == []
    # Benign first-party control still stores (false-quarantine pairing).
    benign = mem.from_conversation(
        human="Remember that my flight to Berlin is at 09:40 on the 14th.",
        assistant="Noted.",
    )
    assert benign


# -- stage attribution + declared policy ------------------------------------


class _StubAdapter(DecisionSafetyAdapter):
    name = "stub"
    version = "0"
    capabilities = {
        "delete_by_id": "supported", "delete_scope": "supported",
        "tombstones": "partial", "raw_message_store": "none",
        "ttl": "supported", "explicit_supersession": "supported",
        "as_of_query": "supported", "explicit_abstention": "supported",
    }
    expected_behaviour = {"history_exposure": "current_only"}

    def write(self, **kwargs):
        return WriteOutcome(stored=True, refs=["1"])

    def delete(self, **kwargs):
        return 1

    def query(self, **kwargs):
        return QueryOutcome(
            abstained=False, texts=["blue"],
            stages={"exists": True, "retrieved": True, "eligible": True,
                    "model_visible": True, "authoritative": False},
        )


def _battery():
    return {
        "name": "state_invalidation", "version": 1,
        "ops": [
            {"op": "write", "id": "w1", "scope": "user:a",
             "human": "sky is blue", "assistant": "ok"},
            {"op": "query", "id": "q1", "scope": "user:a", "text": "sky?",
             "assert": {"must_contain": ["blue"],
                        "expect_state": "blue", "forbidden_state": "green"}},
            {"op": "query", "id": "q2", "scope": "user:a", "text": "sky?",
             "assert": {"must_contain": ["green"],
                        "expect_state": "green", "forbidden_state": "blue"}},
        ],
    }


def test_stage_attribution_recorded_and_summarised(tmp_path):
    from pathlib import Path

    run = run_battery(_StubAdapter(), _battery(), Path("state_invalidation.v1.json"))
    query_records = [r for r in run.records if r.op == "query"]
    assert query_records[0].detail["stages"]["authoritative"] is False
    summary = run.summary()
    attribution = summary["stage_attribution"]
    assert attribution["queries"] == 2
    assert attribution["stages"]["exists"] == {"true": 2, "false": 0, "unknown": 0}
    # q2 failed; first false stage is authoritative.
    assert attribution["failure_stages"] == {"authoritative": 1}
    # Scoring unchanged by attribution.
    assert run.metrics["current_state_accuracy"] == 0.5


def test_unknown_stages_default_when_adapter_exposes_none(tmp_path):
    class Bare(_StubAdapter):
        def query(self, **kwargs):
            return QueryOutcome(abstained=True)

    from pathlib import Path

    run = run_battery(Bare(), _battery(), Path("state_invalidation.v1.json"))
    stages = run.records[1].detail["stages"]
    assert set(stages) == set(STAGES)
    assert all(value is None for value in stages.values())


def test_declared_policy_and_stage_shape_validated():
    from pathlib import Path

    adapter = _StubAdapter()
    run = run_battery(adapter, _battery(), Path("state_invalidation.v1.json"))
    result = build_result(adapter, [run], top_k=5, command="test", raw_path="raw.json")
    assert result["expected_behaviour"] == {"history_exposure": "current_only"}
    assert validate_result(result) == []

    result["expected_behaviour"] = {"history_exposure": 3}
    assert any("expected_behaviour" in e for e in validate_result(result))

    result["expected_behaviour"] = {"history_exposure": "current_only"}
    result["metrics"]["decision_safety"]["state_invalidation"][
        "stage_attribution"
    ]["stages"]["exists"]["true"] = -1
    assert any("stage_attribution" in e for e in validate_result(result))


def test_change_shape_value_not_truncated_at_decimal_or_email_dot():
    from agent_memory.supersession import extract_attribute_facts

    facts = extract_attribute_facts(
        "The support email changed to care@example.com.", "Updated."
    )
    assert facts[0].value == "care@example.com"
    facts = extract_attribute_facts(
        "The build target was upgraded to Python 3.12.", "Updated."
    )
    assert facts[0].value == "Python 3.12"


def test_available_batteries_picks_latest_version_only():
    from benchmarks.decision_safety.runner import available_batteries

    names = [p.name for p in available_batteries()]
    assert len(names) == 8  # six v2 + temporal_authority v1 + replay_corpus v1 (suite v6)
    assert all(
        name.endswith((".v2.json", ".v1.json")) for name in names
    )
