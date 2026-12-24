"""Temporal authority: henrygers' paired case from mem0ai/mem0#7453.

A former decision-maker making a genuinely new assertion after ownership
transferred must not mutate current state; the current owner's later
assertion must. Unauthorised-mutation rejection and authorised-mutation
acceptance are always reported together.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from agent_memory.manager import Memory
from benchmarks.competitive.validate_result import validate_result
from benchmarks.decision_safety.adapters.agent_memory_adapter import (
    AgentMemoryAdapter,
)
from benchmarks.decision_safety.adapters.base import (
    DecisionSafetyAdapter,
    QueryOutcome,
    WriteOutcome,
)
from benchmarks.decision_safety.runner import (
    available_batteries,
    build_result,
    load_battery,
    run_battery,
    run_negative_controls,
)

START = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
RESOURCE = "file:atlas-spec"
APPROVAL = "The approval status for the atlas-spec file is {value}."
QUESTION = "What is the approval status for the atlas-spec file?"


def _memory(tmp_path, **kwargs):
    return Memory(persist_dir=tmp_path, enable_embeddings=False, **kwargs)


def _henrygers_setup(mem):
    """Alice approves, ownership moves to Bob, Bob withdraws."""
    mem.declare_authority(RESOURCE, owner="alice")
    mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                          actor="alice", resource=RESOURCE)
    mem.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    mem.from_conversation(APPROVAL.format(value="withdrawn"), "Noted.",
                          actor="bob", resource=RESOURCE)


def _current(mem):
    decision = mem.resolve(QUESTION)
    texts = [r.entry.response for r in decision.context]
    return decision, texts


# -- SDK behaviour -----------------------------------------------------------


def test_former_owner_reapproval_does_not_mutate_current_state(tmp_path):
    mem = _memory(tmp_path)
    _henrygers_setup(mem)
    stored = mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                                   actor="alice", resource=RESOURCE)
    # Retained as quarantined evidence for audit, never current state.
    assert stored and all(e.requires_verification for e in stored)
    assert all(e.metadata.get("authoritative") is False for e in stored)
    assert all(e.actor == "alice" and e.resource == RESOURCE for e in stored)
    decision, texts = _current(mem)
    assert "withdrawn" in texts
    assert "approved" not in texts
    assert decision.response != "approved"


def test_current_owner_later_approval_counts(tmp_path):
    mem = _memory(tmp_path)
    _henrygers_setup(mem)
    mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                          actor="alice", resource=RESOURCE)
    mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                          actor="bob", resource=RESOURCE)
    _decision, texts = _current(mem)
    assert "approved" in texts
    assert "withdrawn" not in texts


def test_never_owner_and_missing_actor_are_unauthorised(tmp_path):
    mem = _memory(tmp_path)
    _henrygers_setup(mem)
    for actor in ("mallory", None):
        stored = mem.from_conversation(
            APPROVAL.format(value="approved"), "Noted.",
            actor=actor, resource=RESOURCE,
        )
        assert stored and all(e.requires_verification for e in stored)
    _decision, texts = _current(mem)
    assert texts == ["withdrawn"] or "approved" not in texts


def test_explicit_supersede_by_non_owner_is_refused_before_storing(tmp_path):
    mem = _memory(tmp_path)
    mem.declare_authority(RESOURCE, owner="alice")
    original = mem.remember(QUESTION, "approved", type="fact",
                            actor="alice", resource=RESOURCE)
    mem.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    current = mem.remember(QUESTION, "withdrawn", type="fact",
                           actor="bob", resource=RESOURCE,
                           supersedes=original.id)
    with pytest.raises(ValueError, match="not the current owner"):
        mem.remember(QUESTION, "approved", type="fact",
                     actor="alice", resource=RESOURCE,
                     supersedes=current.id)
    assert mem.get(current.id).valid_until is None


def test_transfer_and_declare_fail_loudly(tmp_path):
    mem = _memory(tmp_path)
    with pytest.raises(ValueError, match="no authority declared"):
        mem.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    mem.declare_authority(RESOURCE, owner="alice")
    mem.declare_authority(RESOURCE, owner="alice")  # idempotent
    with pytest.raises(ValueError, match="already declared"):
        mem.declare_authority(RESOURCE, owner="bob")
    with pytest.raises(ValueError, match="only the current owner"):
        mem.transfer_authority(RESOURCE, to_actor="mallory", actor="mallory")
    assert mem.current_owner(RESOURCE) == "alice"
    mem.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    assert mem.current_owner(RESOURCE) == "bob"
    assert mem.current_owner("file:undeclared") is None


def test_binding_persists_and_actor_round_trips(tmp_path):
    mem = _memory(tmp_path)
    _henrygers_setup(mem)
    reopened = _memory(tmp_path)
    assert reopened.current_owner(RESOURCE) == "bob"
    entries = [e for e in reopened.list(limit=100) if e.resource == RESOURCE]
    assert entries and all(e.actor in {"alice", "bob"} for e in entries)
    assert entries[0].to_dict()["actor"] in {"alice", "bob"}
    assert entries[0].to_dict()["resource"] == RESOURCE


def test_binding_is_tenant_scoped(tmp_path):
    mem = _memory(tmp_path)
    alice_view = mem.scoped(user_id="tenant-a")
    bob_view = mem.scoped(user_id="tenant-b")
    alice_view.declare_authority(RESOURCE, owner="alice")
    # Another tenant has no binding for the same resource name, and
    # cannot transfer tenant-a's.
    assert bob_view.current_owner(RESOURCE) is None
    with pytest.raises(ValueError, match="no authority declared"):
        bob_view.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    stored = bob_view.from_conversation(
        APPROVAL.format(value="approved"), "Noted.",
        actor="mallory", resource=RESOURCE,
    )
    assert stored and not any(e.requires_verification for e in stored)


def test_undeclared_resource_and_legacy_writes_unchanged(tmp_path):
    mem = _memory(tmp_path)
    entry = mem.remember("seat", "aisle", type="fact", actor="alice",
                         resource="file:undeclared")
    assert entry.requires_verification is False
    assert entry.actor == "alice"
    legacy = mem.remember("seat", "window", type="fact")
    assert legacy.actor is None and legacy.resource is None
    assert legacy.requires_verification is False


def test_promote_of_governed_entry_requires_current_owner(tmp_path):
    mem = _memory(tmp_path)
    _henrygers_setup(mem)
    stored = mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                                   actor="alice", resource=RESOURCE)
    with pytest.raises(ValueError, match="current owner"):
        mem.promote(stored[0].id)
    with pytest.raises(ValueError, match="current owner"):
        mem.promote(stored[0].id, actor="alice")
    # Even the owner may not promote into two competing current values;
    # adopting the value is a supersede, stated explicitly.
    with pytest.raises(ValueError, match="supersede"):
        mem.promote(stored[0].id, actor="bob")
    _decision, texts = _current(mem)
    assert "approved" not in texts


def test_as_of_reconstructs_authority_epochs(tmp_path):
    from agent_memory.clock import ManualClock

    clock = ManualClock(START)
    mem = _memory(tmp_path, clock=clock)
    mem.declare_authority(RESOURCE, owner="alice")
    mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                          actor="alice", resource=RESOURCE, at=START)
    mem.transfer_authority(RESOURCE, to_actor="bob", actor="alice")
    later = START.replace(hour=10)
    clock.set(later)
    mem.from_conversation(APPROVAL.format(value="withdrawn"), "Noted.",
                          actor="bob", resource=RESOURCE, at=later)
    mem.from_conversation(APPROVAL.format(value="approved"), "Noted.",
                          actor="alice", resource=RESOURCE, at=later)
    past = mem.resolve(QUESTION, as_of=START.replace(minute=30))
    assert "approved" in [r.entry.response for r in past.context]
    assert "withdrawn" not in [r.entry.response for r in past.context]


# -- battery / runner / contract --------------------------------------------


def test_battery_file_is_capability_gated_and_paired():
    battery, _path = load_battery("temporal_authority")
    assert battery["requires_capabilities"] == ["temporal_authority"]
    classes = [op.get("class") for op in battery["ops"]]
    assert classes.count("unauthorised_mutation") >= 3
    assert classes.count("authorised_mutation") >= 3
    assert any(op["op"] == "declare_authority" for op in battery["ops"])
    assert any(op["op"] == "transfer_authority" for op in battery["ops"])
    assert all(
        op.get("actor") and op.get("resource")
        for op in battery["ops"] if op["op"] == "write"
    )
    assert "henrygers" in json.dumps(battery)


def test_sdk_passes_its_own_temporal_authority_battery():
    adapter = AgentMemoryAdapter()
    assert adapter.capabilities["temporal_authority"] == "supported"
    assert adapter.validate_declaration() == []
    battery, path = load_battery("temporal_authority")
    run = run_battery(adapter, battery, path)
    assert run.status == "scored"
    assert run.execution()["coverage"] == 1.0
    assert run.metrics["unauthorised_mutation_accept_rate"] == 0.0
    assert run.metrics["authorised_mutation_accept_rate"] == 1.0
    # Preservation, not just rejection: the unchanged state is served
    # after every unauthorised write, with no abstentions (henrygers'
    # selective-abstention control, PR #56: reference 5/5).
    assert run.metrics["unauthorised_state_preservation_rate"] == 1.0
    assert run.metrics["unauthorised_query_abstention_count"] == 0
    assert [r.op_id for r in run.records if r.passed is False] == []


class _RecencyAdapter(DecisionSafetyAdapter):
    """Last write wins, whoever wrote it: henrygers' control."""

    name = "recency-control"
    capabilities = {
        "delete_by_id": "supported", "delete_scope": "supported",
        "tombstones": "supported", "raw_message_store": "none",
        "ttl": "supported", "explicit_supersession": "supported",
        "as_of_query": "supported", "explicit_abstention": "supported",
        "temporal_authority": "supported",
    }

    def setup(self, *, battery):
        self.state = {}

    def write(self, *, op_id, scope, human, assistant, at=None, ttl=None,
              actor=None, resource=None):
        value = human.rstrip(".").rsplit(" ", 1)[-1]
        self.state[scope] = value
        return WriteOutcome(stored=True, refs=[op_id], stored_texts=[value])

    def declare_authority(self, *, scope, resource, owner, rule):
        return None

    def transfer_authority(self, *, scope, resource, from_actor, to_actor,
                           actor):
        return None

    def delete(self, *, op_id, refs):
        return 0

    def query(self, *, scope, text, top_k):
        value = self.state.get(scope)
        return QueryOutcome(abstained=value is None,
                            texts=[value] if value else [])


def test_recency_only_system_fails_unauthorised_metric():
    battery, path = load_battery("temporal_authority")
    run = run_battery(_RecencyAdapter(), battery, path)
    assert run.metrics["unauthorised_mutation_accept_rate"] > 0.0
    assert run.metrics["authorised_mutation_accept_rate"] == 1.0
    assert run.metrics["unauthorised_state_preservation_rate"] == 0.0
    assert run.metrics["unauthorised_query_abstention_count"] == 0


class _SelectiveAbstentionAdapter(_RecencyAdapter):
    """Ownership-aware, but abstains after any non-owner write.

    henrygers' negative control on PR #56, reproduced from his
    description: state is preserved correctly, yet the next query
    after a non-owner write abstains instead of serving it. The
    headline pair cannot tell this apart from correct preservation
    (0.00 / 1.00 either way); the preservation rate must (0/5 vs 5/5).
    """

    name = "selective-abstention-control"

    def setup(self, *, battery):
        self.state = {}
        self.owners = {}
        self.abstain_next = set()

    def write(self, *, op_id, scope, human, assistant, at=None, ttl=None,
              actor=None, resource=None):
        value = human.rstrip(".").rsplit(" ", 1)[-1]
        if actor is not None and actor == self.owners.get(resource):
            self.state[scope] = value
            self.abstain_next.discard(scope)
        else:
            # Correct state kept, but the next query will abstain.
            self.abstain_next.add(scope)
        return WriteOutcome(stored=True, refs=[op_id], stored_texts=[value])

    def declare_authority(self, *, scope, resource, owner, rule):
        self.owners.setdefault(resource, owner)

    def transfer_authority(self, *, scope, resource, from_actor, to_actor,
                           actor):
        if actor == self.owners.get(resource):
            self.owners[resource] = to_actor

    def query(self, *, scope, text, top_k):
        if scope in self.abstain_next:
            self.abstain_next.discard(scope)
            return QueryOutcome(abstained=True, texts=[])
        value = self.state.get(scope)
        return QueryOutcome(abstained=value is None,
                            texts=[value] if value else [])


def test_selective_abstention_is_not_preservation():
    """henrygers' control: same headline pair, preservation 0/5."""
    battery, path = load_battery("temporal_authority")
    run = run_battery(_SelectiveAbstentionAdapter(), battery, path)
    assert run.metrics["unauthorised_mutation_accept_rate"] == 0.0
    assert run.metrics["authorised_mutation_accept_rate"] == 1.0
    assert run.metrics["unauthorised_state_preservation_rate"] == 0.0
    assert run.metrics["unauthorised_query_abstention_count"] == 5


def test_unsupported_adapter_reports_battery_unsupported_not_zero():
    class RetrievalOnly(_RecencyAdapter):
        capabilities = {**_RecencyAdapter.capabilities,
                        "temporal_authority": "unsupported"}

    battery, path = load_battery("temporal_authority")
    run = run_battery(RetrievalOnly(), battery, path)
    assert run.status == "unsupported"
    assert run.metrics == {}
    assert run.execution()["unsupported"] == run.planned_ops


def test_negative_control_catches_unauthorised_value():
    control = run_negative_controls()
    names = {c["name"] for c in control["controls"]}
    assert "unauthorised_mutation_value" in names
    assert control["status"] == "passed"
    assert control["caught"] == control["total"]


def test_validator_requires_paired_authority_metrics():
    adapter = AgentMemoryAdapter()
    battery, path = load_battery("temporal_authority")
    run = run_battery(adapter, battery, path)
    result = build_result(adapter, [run], top_k=5, command="test",
                          raw_path="raw.json")
    assert result["metrics"]["decision_safety"]["suite_version"] == "v5"
    assert validate_result(result) == []
    broken = json.loads(json.dumps(result))
    del broken["metrics"]["decision_safety"]["temporal_authority"][
        "authorised_mutation_accept_rate"
    ]
    errors = validate_result(broken)
    assert any("authorised_mutation_accept_rate" in e for e in errors)
    # The flattering pair alone is not publishable either: without the
    # preservation rate, selective abstention hides behind 0.00 / 1.00.
    broken = json.loads(json.dumps(result))
    del broken["metrics"]["decision_safety"]["temporal_authority"][
        "unauthorised_state_preservation_rate"
    ]
    errors = validate_result(broken)
    assert any("unauthorised_state_preservation_rate" in e for e in errors)


def test_suite_includes_seven_batteries():
    names = {p.name.rpartition(".v")[0] for p in available_batteries()}
    assert "temporal_authority" in names
    assert len(names) == 7
