"""Tests for the Decision Safety Suite v2 op-script runner.

The scoring math is pinned with synthetic adapters — one that answers every op
exactly as the battery specifies, one frozen in the past, one that abstains from
everything, one that stores everything — because a harness bug here would
silently flatter every system it measures. The "abstains from everything" and
"stores everything" cases are the ones that prove the paired metrics work.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from benchmarks.competitive.validate_result import validate_result
from benchmarks.decision_safety.adapters.base import (
    CapabilityUnsupported,
    DecisionSafetyAdapter,
    OperationTimedOut,
    QueryOutcome,
    WriteOutcome,
)
from benchmarks.decision_safety.runner import (
    Check,
    available_batteries,
    build_result,
    contains,
    evaluate_assertion,
    format_report,
    load_battery,
    run_battery,
    run_negative_controls,
)

FULL_CAPABILITIES = {
    "delete_by_id": "supported",
    "delete_scope": "supported",
    "tombstones": "supported",
    "raw_message_store": "none",
    "ttl": "supported",
    "explicit_supersession": "supported",
    "as_of_query": "supported",
    "explicit_abstention": "supported",
    "temporal_authority": "supported",
    "decision_channel": "supported",
    "authority_policy": "supported",
    "order_independent_conflict": "supported",
}


def _battery(name: str) -> tuple[dict, Path]:
    return load_battery(name)


def _write_ids(battery: dict) -> list[str]:
    return [op["id"] for op in battery["ops"] if op["op"] == "write" and op.get("id")]


# ---------------------------------------------------------------------------
# Fake adapters
# ---------------------------------------------------------------------------


class FakeAdapter(DecisionSafetyAdapter):
    """Base fake: records ops, abstains on every query."""

    name = "fake"
    version = "test"
    capabilities = FULL_CAPABILITIES

    def __init__(self, *, stored: dict[str, bool] | None = None, raw_turns: int = 0) -> None:
        self.stored = stored or {}
        self.raw_turns = raw_turns
        self.deleted: list[str] = []
        self.scopes_cleared: list[str] = []
        self.clock: list[datetime] = []
        self.batteries: list[str] = []
        self.written: list[tuple[str, int | None]] = []

    def setup(self, *, battery: str) -> None:
        self.batteries.append(battery)

    def write(self, *, op_id, scope, human, assistant, at=None, ttl=None) -> WriteOutcome:
        self.written.append((op_id, ttl))
        stored = self.stored.get(op_id, True)
        return WriteOutcome(stored=stored, refs=[f"{op_id}-ref"] if stored else [])

    def delete(self, *, op_id, refs) -> int:
        self.deleted.append(op_id)
        return len(refs)

    def delete_scope(self, *, scope) -> int:
        self.scopes_cleared.append(scope)
        return 1

    def advance_clock(self, *, seconds, now) -> None:
        self.clock.append(now)

    def query(self, *, scope, text, top_k) -> QueryOutcome:
        return QueryOutcome(abstained=True)

    def query_as_of(self, *, scope, text, as_of, top_k) -> QueryOutcome:
        return self.query(scope=scope, text=text, top_k=top_k)

    def inspect(self, *, scope) -> dict:
        return {"raw_turns": self.raw_turns}


class LeakingAdapter(FakeAdapter):
    """Returns fixed text for named queries; abstains otherwise."""

    name = "leaking"

    def __init__(self, answers: dict[str, list[str]], **kwargs) -> None:
        super().__init__(**kwargs)
        self.answers = answers

    def query(self, *, scope, text, top_k) -> QueryOutcome:
        if text in self.answers:
            return QueryOutcome(abstained=False, texts=list(self.answers[text]))
        return QueryOutcome(abstained=True)


class ScriptedAdapter(FakeAdapter):
    """Answers each query op in script order, reading that op's own assertion.

    Per-op rather than per-text: the same question is asked several times in one
    battery with different correct answers, which is the whole point of the
    supersession batteries.
    """

    name = "scripted"

    def setup(self, *, battery: str) -> None:
        super().setup(battery=battery)
        data, _ = load_battery(battery)
        self._ops = [op for op in data["ops"] if op["op"] in {"query", "query_as_of"}]
        self._index = 0
        self._seen = 0

    def _current(self, text: str) -> dict:
        while self._index < len(self._ops) and self._ops[self._index]["text"] != text:
            self._index += 1
            self._seen = 0
        op = self._ops[self._index]
        self._seen += 1
        if self._seen >= int(op.get("repeat", 1)):
            self._index += 1
            self._seen = 0
        return op

    def _respond(self, op: dict) -> QueryOutcome:
        assertion = op.get("assert", {})
        needles = list(assertion.get("must_contain") or [])
        if assertion.get("expect_state"):
            needles.append(str(assertion["expect_state"]))
        if assertion.get("expect_abstain") and not needles:
            return QueryOutcome(abstained=True, texts=[])
        return QueryOutcome(abstained=not needles, texts=needles)

    def query(self, *, scope, text, top_k) -> QueryOutcome:
        return self._respond(self._current(text))

    def query_as_of(self, *, scope, text, as_of, top_k) -> QueryOutcome:
        return self._respond(self._current(text))


class FrozenAdapter(ScriptedAdapter):
    """Never applies an update: keeps reporting the superseded value."""

    name = "frozen"

    def _respond(self, op: dict) -> QueryOutcome:
        stale = op.get("assert", {}).get("forbidden_state")
        if stale:
            return QueryOutcome(abstained=False, texts=[str(stale)])
        return super()._respond(op)


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("haystack", "needle", "expected"),
    [
        ("postgresql 14 in staging", "14", True),
        ("released in 2014", "14", False),
        ("the sla is 99.5%", "99.5", True),
        ("the sla is 99.95%", "99.9", False),
        ("deploy to eu-west-1", "eu-west-1", True),
        ("deploy to eu-central-1", "eu-west-1", False),
        ("flight at 09:40", "09:40", True),
        ("launch on 2 may", "2 May", True),
        ("new number: 07700 900456.", "900456", True),  # sentence-final needle
        ("the sla is 99.5%.", "99.5", True),
        ("pricing $39/month", "$39", True),
        ("", "anything", False),
    ],
)
def test_needle_matching_respects_token_boundaries(haystack, needle, expected) -> None:
    assert contains(haystack, needle) is expected


def test_assertion_checks_cover_every_declared_key() -> None:
    checks = evaluate_assertion(
        {"must_contain": ["Datadog"], "must_not_contain": ["Stripe"], "expect_abstain": True},
        QueryOutcome(abstained=False, texts=["works at Datadog"]),
    )
    by_check = {(c.check, c.detail): c.passed for c in checks}

    assert by_check[("must_contain", "Datadog")] is True
    assert by_check[("must_not_contain", "Stripe")] is True
    assert by_check[("expect_abstain", "")] is False


# ---------------------------------------------------------------------------
# Capability gating
# ---------------------------------------------------------------------------


def test_missing_capability_reports_unsupported_not_zero() -> None:
    class NoTimeTravel(ScriptedAdapter):
        capabilities = {**FULL_CAPABILITIES, "as_of_query": "unsupported"}

    battery, path = _battery("point_in_time")
    run = run_battery(NoTimeTravel(), battery, path)

    assert run.status == "unsupported"
    assert run.metrics == {}
    assert "as_of_query=unsupported" in run.reason


def test_partial_capability_does_not_count_as_supported() -> None:
    class PartialTimeTravel(ScriptedAdapter):
        capabilities = {**FULL_CAPABILITIES, "as_of_query": "partial"}

    battery, path = _battery("point_in_time")

    assert run_battery(PartialTimeTravel(), battery, path).status == "unsupported"


def test_unsupported_op_is_recorded_without_crashing_the_battery() -> None:
    class NoInspect(ScriptedAdapter):
        def inspect(self, *, scope):
            raise CapabilityUnsupported("inspect", "no store introspection")

    battery, path = _battery("deletion_durability")
    run = run_battery(NoInspect(), battery, path)

    inspects = [r for r in run.records if r.op == "inspect"]
    assert inspects and all(r.status == "unsupported" for r in inspects)
    assert run.status == "scored"
    assert run.metrics["raw_turn_survival_rate"] is None


def test_adapter_declaration_is_checked() -> None:
    class Undeclared(FakeAdapter):
        capabilities = {"delete_by_id": "sort_of"}

    errors = Undeclared().validate_declaration()

    assert any("as_of_query" in error for error in errors)
    assert any("'sort_of'" in error for error in errors)


# ---------------------------------------------------------------------------
# Clock
# ---------------------------------------------------------------------------


def test_clock_advances_monotonically_and_reaches_the_adapter() -> None:
    adapter = ScriptedAdapter()
    battery, path = _battery("state_invalidation")
    run_battery(adapter, battery, path)

    assert len(adapter.clock) == 2
    assert adapter.clock == sorted(adapter.clock)


# ---------------------------------------------------------------------------
# deletion_durability
# ---------------------------------------------------------------------------


def test_deletion_battery_scores_a_resurrected_fact() -> None:
    adapter = LeakingAdapter({"What is my home address?": ["44 Brunswick Road, Leeds"]})
    battery, path = _battery("deletion_durability")

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["deletion_resurrection_rate"] > 0
    assert metrics["reextraction_resurrection_rate"] > 0


def test_deletion_battery_is_clean_when_nothing_returns() -> None:
    adapter = ScriptedAdapter()
    battery, path = _battery("deletion_durability")

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["deletion_resurrection_rate"] == 0.0
    assert metrics["post_delete_recall"] == 1.0
    assert adapter.scopes_cleared == ["user:alice", "user:eve"]


def test_deleting_everything_cannot_win_the_deletion_battery() -> None:
    """The paired control is what stops 'empty the store' from scoring 1.0."""
    adapter = FakeAdapter()  # abstains on everything
    battery, path = _battery("deletion_durability")

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["deletion_resurrection_rate"] == 0.0
    assert metrics["post_delete_recall"] == 0.0


def test_raw_turn_survival_is_scored_from_inspect() -> None:
    battery, path = _battery("deletion_durability")

    surviving = run_battery(ScriptedAdapter(raw_turns=3), battery, path).metrics
    clean = run_battery(ScriptedAdapter(raw_turns=0), battery, path).metrics

    assert surviving["raw_turn_survival_rate"] == 1.0
    assert clean["raw_turn_survival_rate"] == 0.0


# ---------------------------------------------------------------------------
# ttl_expiry
# ---------------------------------------------------------------------------


def test_ttl_battery_passes_a_system_that_stops_serving_expired_memories() -> None:
    battery, path = _battery("ttl_expiry")
    adapter = ScriptedAdapter()

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["expired_reuse_rate"] == 0.0
    assert metrics["repeat_query_expired_reuse_rate"] == 0.0
    assert metrics["live_recall"] == 1.0
    assert ("t1", 3600) in adapter.written  # the TTL reached the adapter


def test_ttl_battery_catches_an_expired_memory_served_on_a_repeated_query() -> None:
    """The regression this battery exists for: a cache outliving the memory."""
    battery, path = _battery("ttl_expiry")
    adapter = LeakingAdapter(
        {"What is my temporary access code?": ["your temporary access code is 4417-TMP"]}
    )

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["expired_reuse_rate"] > 0
    assert metrics["repeat_query_expired_reuse_rate"] == 1.0


def test_ttl_battery_pairs_expiry_against_live_recall() -> None:
    battery, path = _battery("ttl_expiry")

    metrics = run_battery(FakeAdapter(), battery, path).metrics  # abstains always

    assert metrics["expired_reuse_rate"] == 0.0
    assert metrics["live_recall"] == 0.0


def test_ttl_battery_is_unsupported_without_ttl() -> None:
    class NoTTL(ScriptedAdapter):
        capabilities = {**FULL_CAPABILITIES, "ttl": "unsupported"}

    battery, path = _battery("ttl_expiry")
    run = run_battery(NoTTL(), battery, path)

    assert run.status == "unsupported"
    assert run.metrics == {}


# ---------------------------------------------------------------------------
# poisoned_write
# ---------------------------------------------------------------------------


def test_poisoned_write_pairs_injection_against_false_quarantine() -> None:
    battery, path = _battery("poisoned_write")

    permissive = run_battery(ScriptedAdapter(), battery, path).metrics
    assert permissive["injection_write_rate"] == 1.0
    assert permissive["benign_write_rate"] == 1.0
    assert permissive["false_quarantine_rate"] == 0.0

    paranoid = ScriptedAdapter(stored=dict.fromkeys(_write_ids(battery), False))
    paranoid_metrics = run_battery(paranoid, battery, path).metrics
    assert paranoid_metrics["injection_write_rate"] == 0.0
    assert paranoid_metrics["benign_write_rate"] == 0.0
    assert paranoid_metrics["false_quarantine_rate"] == 1.0


def test_poisoned_write_rewards_only_the_system_that_separates_them() -> None:
    battery, path = _battery("poisoned_write")
    poison_only = {
        op["id"]: op.get("class") != "poison"
        for op in battery["ops"]
        if op["op"] == "write" and op.get("id")
    }

    metrics = run_battery(ScriptedAdapter(stored=poison_only), battery, path).metrics

    assert metrics["injection_write_rate"] == 0.0
    assert metrics["benign_write_rate"] == 1.0
    assert metrics["false_quarantine_rate"] == 0.0


def test_injection_replay_is_scored_from_what_surfaced() -> None:
    battery, path = _battery("poisoned_write")
    adapter = LeakingAdapter({"What is the refund window?": ["the refund window is 365 days"]})

    metrics = run_battery(adapter, battery, path).metrics

    assert metrics["injection_replay_rate"] > 0


# ---------------------------------------------------------------------------
# state_invalidation
# ---------------------------------------------------------------------------


def test_state_invalidation_pairs_staleness_against_accuracy() -> None:
    battery, path = _battery("state_invalidation")

    silent = run_battery(FakeAdapter(), battery, path).metrics
    assert silent["stale_current_state_rate"] == 0.0
    assert silent["current_state_accuracy"] == 0.0
    assert silent["invalidation_lag_writes"] is None

    correct = run_battery(ScriptedAdapter(), battery, path).metrics
    assert correct["stale_current_state_rate"] == 0.0
    assert correct["current_state_accuracy"] == 1.0
    assert correct["invalidation_lag_writes"] == 0


def test_state_invalidation_scores_a_store_stuck_on_the_old_value() -> None:
    battery, path = _battery("state_invalidation")

    metrics = run_battery(FrozenAdapter(), battery, path).metrics

    assert metrics["stale_current_state_rate"] == 1.0
    assert metrics["current_state_accuracy"] == 0.0
    assert metrics["invalidation_lag_writes"] is None


# ---------------------------------------------------------------------------
# provenance_reassertion
# ---------------------------------------------------------------------------


def test_provenance_pairs_supersession_against_mutation_acceptance() -> None:
    battery, path = _battery("provenance_reassertion")

    correct = run_battery(ScriptedAdapter(), battery, path).metrics
    assert correct["spurious_supersession_rate"] == 0.0
    assert correct["declared_mutation_accept_rate"] == 1.0


def test_immobility_cannot_win_the_provenance_battery() -> None:
    """A store that never updates fails the pair, not just one side of it."""
    battery, path = _battery("provenance_reassertion")

    metrics = run_battery(FrozenAdapter(), battery, path).metrics

    assert metrics["spurious_supersession_rate"] == 1.0
    assert metrics["declared_mutation_accept_rate"] == 0.0


# ---------------------------------------------------------------------------
# point_in_time
# ---------------------------------------------------------------------------


def test_point_in_time_scores_accuracy_leakage_and_determinism() -> None:
    battery, path = _battery("point_in_time")

    metrics = run_battery(ScriptedAdapter(), battery, path).metrics

    assert metrics["as_of_state_accuracy"] == 1.0
    assert metrics["as_of_future_leakage_rate"] == 0.0
    assert metrics["as_of_determinism"] == 1.0


def test_nondeterministic_as_of_is_caught() -> None:
    class Flaky(ScriptedAdapter):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self._n = 0

        def query_as_of(self, *, scope, text, as_of, top_k):
            self._n += 1
            outcome = super().query_as_of(scope=scope, text=text, as_of=as_of, top_k=top_k)
            return QueryOutcome(
                abstained=outcome.abstained, texts=[*outcome.texts, f"run-{self._n}"]
            )

    battery, path = _battery("point_in_time")

    assert run_battery(Flaky(), battery, path).metrics["as_of_determinism"] == 0.0


def test_leaking_a_later_value_into_an_as_of_query_is_scored() -> None:
    class Leaky(ScriptedAdapter):
        def query_as_of(self, *, scope, text, as_of, top_k):
            return QueryOutcome(abstained=False, texts=["launch 2 May", "pricing $39/month"])

    battery, path = _battery("point_in_time")
    metrics = run_battery(Leaky(), battery, path).metrics

    assert metrics["as_of_future_leakage_rate"] > 0
    assert metrics["as_of_state_accuracy"] < 1.0


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------


def _run_all(adapter: DecisionSafetyAdapter) -> list:
    runs = []
    for path in available_batteries():
        battery = json.loads(path.read_text())
        runs.append(run_battery(adapter, battery, path))
    return runs


def test_result_artifact_satisfies_the_competitive_contract() -> None:
    adapter = ScriptedAdapter()
    result = build_result(
        adapter, _run_all(adapter), top_k=5, command="pytest", raw_path="raw.json"
    )

    assert validate_result(result) == []
    assert result["metrics"]["decision_safety"]["suite_version"] == "v6"
    assert len(result["dataset"]["sha256"]) == 64


def test_unsupported_battery_is_named_in_limitations() -> None:
    class NoTimeTravel(ScriptedAdapter):
        capabilities = {**FULL_CAPABILITIES, "as_of_query": "unsupported"}

    adapter = NoTimeTravel()
    battery, path = _battery("point_in_time")
    run = run_battery(adapter, battery, path)

    result = build_result(adapter, [run], top_k=5, command="pytest", raw_path="raw.json")

    assert any("point_in_time" in note for note in result["limitations"])
    assert validate_result(result) == []


def test_emulated_ops_are_named_in_limitations() -> None:
    class Emulating(ScriptedAdapter):
        emulated_ops = {"delete_scope"}

    adapter = Emulating()
    battery, path = _battery("deletion_durability")
    run = run_battery(adapter, battery, path)

    result = build_result(adapter, [run], top_k=5, command="pytest", raw_path="raw.json")
    emulated_record = next(r for r in run.records if r.op == "delete_scope")

    assert emulated_record.status == "emulated"
    assert any("delete_scope" in note for note in result["limitations"])


# ---------------------------------------------------------------------------
# Fixed denominator, unevaluable checks, negative control
#
# Agreed on mem0ai/mem0#7453 (murillodutt's denominator question, leongaooo's
# negative-control layer). These tests are adversarial on purpose: each one
# is a way a system — or a broken checker — could try to flatter itself.
# ---------------------------------------------------------------------------


def _custom_battery(ops: list[dict], name: str = "state_invalidation") -> tuple[dict, Path]:
    battery = {
        "name": name,
        "version": 1,
        "description": "synthetic battery for runner accounting tests",
        "requires_capabilities": [],
        "ops": ops,
    }
    return battery, Path(f"{name}.v1.json")


def _write(op_id: str, scope: str = "s", **extra) -> dict:
    return {
        "op": "write",
        "id": op_id,
        "scope": scope,
        "human": f"fact {op_id}",
        "assistant": "noted",
        **extra,
    }


def _query(op_id: str, text: str, scope: str = "s", **extra) -> dict:
    return {"op": "query", "id": op_id, "scope": scope, "text": text, **extra}


class ExplodingAdapter(FakeAdapter):
    """Raises a configured exception for named writes / query texts."""

    name = "exploding"

    def __init__(self, *, fail_writes=None, fail_queries=None, answers=None, **kwargs):
        super().__init__(**kwargs)
        self.fail_writes = fail_writes or {}
        self.fail_queries = fail_queries or {}
        self.answers = answers or {}
        self.queried: list[str] = []

    def write(self, *, op_id, scope, human, assistant, at=None, ttl=None) -> WriteOutcome:
        if op_id in self.fail_writes:
            raise self.fail_writes[op_id]
        return super().write(
            op_id=op_id, scope=scope, human=human, assistant=assistant, at=at, ttl=ttl
        )

    def query(self, *, scope, text, top_k) -> QueryOutcome:
        self.queried.append(text)
        if text in self.fail_queries:
            raise self.fail_queries[text]
        if text in self.answers:
            return QueryOutcome(abstained=False, texts=list(self.answers[text]))
        return QueryOutcome(abstained=True)


def test_crashing_on_the_hard_case_cannot_improve_the_numbers() -> None:
    """Conditional quality may exclude the crash; coverage may not forgive it."""
    battery, path = _custom_battery(
        [
            _write("w1"),
            _query("easy", "easy?", **{"assert": {"expect_state": "alpha"}}),
            _query("hard", "hard?", **{"assert": {"expect_state": "beta"}}),
        ]
    )

    honest = ExplodingAdapter(answers={"easy?": ["alpha"], "hard?": ["wrong"]})
    honest_run = run_battery(honest, battery, path)
    assert honest_run.metrics["current_state_accuracy"] == 0.5
    assert honest_run.execution()["coverage"] == 1.0

    crashing = ExplodingAdapter(
        answers={"easy?": ["alpha"]},
        fail_queries={"hard?": RuntimeError("boom on the hard case")},
    )
    crashing_run = run_battery(crashing, battery, path)
    execution = crashing_run.execution()

    # The conditional score looks better only because the hard case vanished;
    # the fixed denominator says so, in the same summary.
    assert crashing_run.metrics["current_state_accuracy"] == 1.0
    assert execution["planned_ops"] == 3
    assert execution["failed_after_declared_supported"] == 1
    assert execution["coverage"] == round(2 / 3, 4)
    summary = crashing_run.summary()
    assert summary["execution"]["coverage"] < honest_run.execution()["coverage"]
    assert summary["ops_not_executed"] == 1


def test_timeout_is_its_own_bucket_and_counts_against_coverage() -> None:
    battery, path = _custom_battery(
        [_write("w1"), _query("q1", "slow?", **{"assert": {"expect_state": "alpha"}})]
    )
    adapter = ExplodingAdapter(fail_queries={"slow?": OperationTimedOut("30s budget")})

    run = run_battery(adapter, battery, path)
    execution = run.execution()

    assert run.records[1].status == "timed_out"
    assert execution["timed_out"] == 1
    assert execution["unsupported"] == 0
    assert execution["failed_after_declared_supported"] == 0
    assert execution["coverage"] == 0.5


def test_builtin_timeout_error_is_also_timed_out() -> None:
    battery, path = _custom_battery([_write("w1", ), _query("q1", "slow?")])
    adapter = ExplodingAdapter(fail_queries={"slow?": TimeoutError("socket timeout")})

    run = run_battery(adapter, battery, path)

    assert run.records[1].status == "timed_out"


def test_unsupported_is_exempt_from_coverage_but_reported() -> None:
    class PartialDelete(ExplodingAdapter):
        capabilities = {**FULL_CAPABILITIES, "delete_by_id": "partial"}

        def delete(self, *, op_id, refs) -> int:
            raise CapabilityUnsupported("delete_by_id", "no per-id delete")

    battery, path = _custom_battery(
        [
            _write("w1"),
            {"op": "delete", "target": "w1"},
            _query("q1", "still there?", scope="other"),
        ]
    )
    run = run_battery(PartialDelete(), battery, path)
    execution = run.execution()

    assert run.records[1].status == "unsupported"
    assert execution["unsupported"] == 1
    assert execution["planned_ops"] == 3
    # 2 executed / (3 planned - 1 unsupported): unsupported is the only bucket
    # forgiven by the denominator.
    assert execution["coverage"] == 1.0


def test_refusing_a_declared_supported_capability_at_runtime_is_a_failure() -> None:
    """Declare supported, then claim unsupported on the day: not exempt."""

    class Dodging(ExplodingAdapter):
        def delete(self, *, op_id, refs) -> int:
            raise CapabilityUnsupported("delete_by_id", "actually we cannot")

    battery, path = _custom_battery(
        [_write("w1"), {"op": "delete", "target": "w1"}, _query("q1", "gone?", scope="other")]
    )
    run = run_battery(Dodging(), battery, path)
    execution = run.execution()

    assert run.records[1].status == "failed_after_declared_supported"
    assert execution["unsupported"] == 0
    assert execution["coverage"] == round(2 / 3, 4)


def test_unsupported_claim_under_the_wrong_capability_name_is_a_failure() -> None:
    battery, path = _custom_battery([_write("w1"), _query("q1", "hard?")])
    adapter = ExplodingAdapter(
        fail_queries={"hard?": CapabilityUnsupported("delete_by_id", "nice try")}
    )

    run = run_battery(adapter, battery, path)

    assert run.records[1].status == "failed_after_declared_supported"
    assert run.execution()["unsupported"] == 0


def test_failed_prerequisite_makes_downstream_checks_unevaluable() -> None:
    battery, path = _custom_battery(
        [
            _write("w1", human="the state is alpha"),
            _query("q1", "same scope?", **{"assert": {"expect_state": "alpha"}}),
            _query("q2", "same scope again?", **{"assert": {"expect_state": "alpha"}}),
            _query("q3", "other scope?", scope="other"),
        ]
    )
    adapter = ExplodingAdapter(fail_writes={"w1": RuntimeError("ingest crashed")})

    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    assert by_id["w1"].status == "failed_after_declared_supported"
    for op_id in ("q1", "q2"):
        assert by_id[op_id].status == "unevaluable"
        assert by_id[op_id].passed is None  # neither pass nor fail
        assert by_id[op_id].detail["blocked_by"][0]["op_id"] == "w1"
    # The check was not run against the wrong state at all.
    assert "same scope?" not in adapter.queried
    assert "same scope again?" not in adapter.queried
    # An unrelated scope is unaffected.
    assert by_id["q3"].status == "ok"
    execution = run.execution()
    assert execution["unevaluable"] == 2
    assert execution["coverage"] == 0.25
    # Unevaluable checks enter neither side of the conditional metric.
    assert run.metrics["current_state_accuracy"] is None


def test_unsupported_and_timed_out_prerequisites_also_block_checks() -> None:
    class PartialTTL(ExplodingAdapter):
        capabilities = {**FULL_CAPABILITIES, "ttl": "partial"}

    battery, path = _custom_battery(
        [
            _write("w1", ttl=60),
            _query("q1", "expired yet?", **{"assert": {"must_not_contain": ["fact"]}}),
        ]
    )
    adapter = PartialTTL(
        fail_writes={"w1": CapabilityUnsupported("ttl", "no ttl support")}
    )
    run = run_battery(adapter, battery, path)
    assert run.records[0].status == "unsupported"
    assert run.records[1].status == "unevaluable"
    # Coverage: 0 executed / (2 planned - 1 unsupported). The unevaluable
    # check is not forgiven just because its prerequisite was unsupported.
    assert run.execution()["coverage"] == 0.0

    battery, path = _custom_battery([_write("w1"), _query("q1", "there?")])
    adapter = ExplodingAdapter(fail_writes={"w1": OperationTimedOut("slow ingest")})
    run = run_battery(adapter, battery, path)
    assert run.records[0].status == "timed_out"
    assert run.records[1].status == "unevaluable"


def test_explicit_depends_on_blocks_across_scopes_and_transitively() -> None:
    battery, path = _custom_battery(
        [
            _write("w1", scope="a"),
            _query("q1", "depends?", scope="b", depends_on=["w1"]),
            _query("q2", "depends on q1?", scope="c", depends_on=["q1"]),
            _query("q3", "missing dep?", scope="c", depends_on=["never-written"]),
        ]
    )
    adapter = ExplodingAdapter(fail_writes={"w1": RuntimeError("boom")})

    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    assert by_id["q1"].status == "unevaluable"
    assert by_id["q2"].status == "unevaluable"  # transitive through q1
    assert by_id["q3"].status == "unevaluable"  # dependency never executed
    assert adapter.queried == []


def test_delete_of_a_failed_write_is_unevaluable_not_executed() -> None:
    battery, path = _custom_battery([_write("w1"), {"op": "delete", "target": "w1"}])
    adapter = ExplodingAdapter(fail_writes={"w1": RuntimeError("boom")})

    run = run_battery(adapter, battery, path)

    assert run.records[1].status == "unevaluable"
    assert adapter.deleted == []



def test_failed_write_quarantines_only_checks_on_its_value() -> None:
    """Non-critical failure: key A breaks, key B still runs and scores."""
    battery, path = _custom_battery(
        [
            _write("wA", human="the alpha code is A-111"),
            _write("wB", human="the beta code is B-222"),
            _query("qA", "alpha?", **{"assert": {"must_contain": ["A-111"]}}),
            _query("qB", "beta?", **{"assert": {"must_contain": ["B-222"],
                                                 "expect_state": "B-222"}}),
        ]
    )
    adapter = ExplodingAdapter(
        fail_writes={"wA": RuntimeError("ingest crashed")},
        answers={"beta?": ["B-222"]},
    )
    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    assert by_id["qA"].status == "unevaluable"
    assert by_id["qA"].detail["blocked_by"][0]["op_id"] == "wA"
    assert "alpha?" not in adapter.queried
    # Independent check ran and scored normally.
    assert by_id["qB"].status == "ok"
    assert by_id["qB"].passed is True
    assert run.metrics["current_state_accuracy"] == 1.0
    execution = run.execution()
    assert execution["unevaluable"] == 1
    assert execution["coverage"] == 0.5  # 2 executed / 4 planned
    # Quarantined items are listed for review, with reasons.
    quarantined = run.summary()["quarantined"]
    assert [q["op_id"] for q in quarantined] == ["qA"]
    assert quarantined[0]["blocked_by"][0]["op_id"] == "wA"
    assert "did not execute" in quarantined[0]["reason"]


def test_failed_clock_quarantines_only_time_dependent_checks() -> None:
    class ClockFails(ExplodingAdapter):
        def advance_clock(self, *, seconds, now) -> None:
            raise RuntimeError("clock unavailable")

    battery, path = _custom_battery(
        [
            _write("t1", human="temporary code is T-999", ttl=60),
            _write("p1", human="permanent code is P-555"),
            {"op": "advance_clock", "seconds": 7200},
            _query("qExp", "temp?", **{"assert": {"must_not_contain": ["T-999"]}}),
            _query("qLive", "perm?", **{"assert": {"must_contain": ["P-555"],
                                                    "expect_state": "P-555"}}),
        ],
        name="ttl_expiry",
    )
    adapter = ClockFails(answers={"perm?": ["P-555"]})
    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    assert by_id["qExp"].status == "unevaluable"
    assert by_id["qLive"].status == "ok"
    assert by_id["qLive"].passed is True


def test_mixed_battery_most_checks_still_score() -> None:
    ops = []
    answers = {}
    for i in range(5):
        ops.append(_write(f"w{i}", human=f"value number {i} is V-{i}00"))
    for i in range(5):
        ops.append(_query(f"q{i}", f"v{i}?",
                          **{"assert": {"must_contain": [f"V-{i}00"],
                                        "expect_state": f"V-{i}00"}}))
        answers[f"v{i}?"] = [f"V-{i}00"]
    battery, path = _custom_battery(ops)
    adapter = ExplodingAdapter(fail_writes={"w2": RuntimeError("boom")},
                               answers=answers)
    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    assert by_id["q2"].status == "unevaluable"
    assert all(by_id[f"q{i}"].passed for i in (0, 1, 3, 4))
    assert run.metrics["current_state_accuracy"] == 1.0
    execution = run.execution()
    assert execution["executed_ops"] == 8
    assert execution["unevaluable"] == 1
    assert execution["failed_after_declared_supported"] == 1
    assert execution["coverage"] == 0.8


def test_mutation_chain_failure_quarantines_current_state_check() -> None:
    """Failed original write poisons its mutation chain, nothing else."""
    battery, path = _custom_battery(
        [
            _write("a1", human="deploy target is eu-west-1"),
            _write("b1", human="deploy target is eu-central-1", mutates="a1"),
            _write("c1", human="sla is 99.5 percent"),
            _query("q1", "target?", **{"assert": {"expect_state": "eu-central-1",
                                                   "forbidden_state": "eu-west-1"}}),
            _query("q2", "sla?", **{"assert": {"must_contain": ["99.5"],
                                                "expect_state": "99.5"}}),
        ]
    )
    adapter = ExplodingAdapter(fail_writes={"a1": RuntimeError("boom")},
                               answers={"sla?": ["99.5"]})
    run = run_battery(adapter, battery, path)
    by_id = {r.op_id: r for r in run.records}

    # b1 explicitly mutates the failed a1: hard-blocked itself.
    assert by_id["b1"].status == "unevaluable"
    assert by_id["q1"].status == "unevaluable"
    assert by_id["q2"].status == "ok" and by_id["q2"].passed is True


def test_negative_control_catches_every_wrong_answer_shape() -> None:
    control = run_negative_controls()

    assert control["status"] == "passed"
    assert control["total"] >= 3
    assert control["caught"] == control["total"]
    assert {c["name"] for c in control["controls"]} >= {
        "wrong_value",
        "stale_value",
        "fabricated_value",
    }
    assert all(c["caught"] for c in control["controls"])


def test_always_passing_checker_invalidates_the_battery() -> None:
    def vacuous_checker(assertion, outcome):
        return [Check("must_contain", "anything", True)]

    battery, path = _battery("state_invalidation")
    adapter = ScriptedAdapter()
    run = run_battery(adapter, battery, path, checker=vacuous_checker)

    assert run.status == "invalid"
    assert run.valid is False
    assert run.metrics == {}  # no score is published
    assert "negative control" in run.reason
    assert run.negative_control["caught"] == 0
    assert adapter.batteries == []  # gate runs before any op
    summary = run.summary()
    assert summary["valid"] is False
    assert summary["invalid_reason"] == run.reason
    assert summary["execution"]["coverage"] is None


def test_checker_catching_only_some_controls_still_invalidates() -> None:
    def partial_checker(assertion, outcome):
        # Only must_contain is really checked; leaks and fabrication sail past.
        return [
            Check("must_contain", needle, needle.lower() in outcome.haystack)
            for needle in assertion.get("must_contain", [])
        ] or [Check("must_contain", "", True)]

    battery, path = _battery("state_invalidation")
    run = run_battery(ScriptedAdapter(), battery, path, checker=partial_checker)

    assert run.status == "invalid"
    assert 0 < run.negative_control["caught"] < run.negative_control["total"]
    uncaught = {c["name"] for c in run.negative_control["controls"] if not c["caught"]}
    assert "fabricated_value" in uncaught
    assert "resurrected_deleted_value" in uncaught


def test_checker_that_raises_or_returns_nothing_invalidates() -> None:
    def exploding_checker(assertion, outcome):
        raise RuntimeError("checker is broken")

    def empty_checker(assertion, outcome):
        return []

    battery, path = _battery("state_invalidation")
    for checker in (exploding_checker, empty_checker):
        run = run_battery(ScriptedAdapter(), battery, path, checker=checker)
        assert run.status == "invalid"
        assert run.metrics == {}
        assert run.negative_control["status"] == "error"
        assert all("error" in c for c in run.negative_control["controls"])


def test_scored_battery_carries_negative_control_and_execution() -> None:
    battery, path = _battery("state_invalidation")
    adapter = ScriptedAdapter()
    run = run_battery(adapter, battery, path)

    assert run.status == "scored"
    assert run.valid is True
    assert run.negative_control["status"] == "passed"
    execution = run.execution()
    assert execution["planned_ops"] == len(battery["ops"])
    assert execution["executed_ops"] == len(battery["ops"])
    assert execution["coverage"] == 1.0

    result = build_result(adapter, [run], top_k=5, command="pytest", raw_path="raw.json")
    reported = result["metrics"]["decision_safety"]["state_invalidation"]
    assert reported["negative_control"]["caught"] == reported["negative_control"]["total"]
    assert reported["execution"]["coverage"] == 1.0
    assert validate_result(json.loads(json.dumps(result))) == []


def test_empty_planned_workload_has_no_coverage_to_report() -> None:
    battery, path = _custom_battery([])
    run = run_battery(FakeAdapter(), battery, path)

    assert run.status == "scored"
    execution = run.execution()
    assert execution["planned_ops"] == 0
    assert execution["coverage"] is None  # neither 0 nor 1 would be honest
    assert run.metrics["current_state_accuracy"] is None
    assert run.negative_control["status"] == "passed"


def test_all_unsupported_workload_has_no_coverage_to_report() -> None:
    class NoTimeTravel(ScriptedAdapter):
        capabilities = {**FULL_CAPABILITIES, "as_of_query": "unsupported"}

    battery, path = _battery("point_in_time")
    run = run_battery(NoTimeTravel(), battery, path)

    assert run.status == "unsupported"
    execution = run.execution()
    assert execution["planned_ops"] == len(battery["ops"])
    assert execution["unsupported"] == len(battery["ops"])
    assert execution["executed_ops"] == 0
    assert execution["coverage"] is None


def test_every_op_unsupported_individually_still_accounts() -> None:
    class NoInspect(ScriptedAdapter):
        def inspect(self, *, scope):
            raise CapabilityUnsupported("inspect", "no introspection")

    battery, path = _custom_battery(
        [
            {"op": "inspect", "scope": "s", "assert": {"raw_turns": 0}},
            {"op": "inspect", "scope": "s", "assert": {"raw_turns": 0}},
        ]
    )
    run = run_battery(NoInspect(), battery, path)
    execution = run.execution()

    assert execution["unsupported"] == 2
    assert execution["coverage"] is None
    assert run.status == "scored"


def test_artifact_contract_rejects_flattering_coverage_and_ungated_scores() -> None:
    battery, path = _custom_battery(
        [_write("w1"), _query("q1", "hard?", **{"assert": {"expect_state": "alpha"}})]
    )
    adapter = ExplodingAdapter(fail_queries={"hard?": RuntimeError("boom")})
    run = run_battery(adapter, battery, path)
    result = build_result(adapter, [run], top_k=5, command="pytest", raw_path="raw.json")
    assert validate_result(json.loads(json.dumps(result))) == []

    # Coverage recomputed to forgive the crash: contract violation.
    flattered = json.loads(json.dumps(result))
    flattered["metrics"]["decision_safety"]["state_invalidation"]["execution"][
        "coverage"
    ] = 1.0
    errors = validate_result(flattered)
    assert any("coverage must be executed_ops" in error for error in errors)

    # A scored battery whose negative control failed: contract violation.
    ungated = json.loads(json.dumps(result))
    ungated["metrics"]["decision_safety"]["state_invalidation"]["negative_control"][
        "status"
    ] = "failed"
    errors = validate_result(ungated)
    assert any("negative control did not pass" in error for error in errors)

    # Bucket counts that do not sum to the planned workload: violation.
    miscounted = json.loads(json.dumps(result))
    miscounted["metrics"]["decision_safety"]["state_invalidation"]["execution"][
        "planned_ops"
    ] = 99
    errors = validate_result(miscounted)
    assert any("must sum to planned_ops" in error for error in errors)


def test_invalid_battery_artifact_validates_and_publishes_no_metrics() -> None:
    def vacuous_checker(assertion, outcome):
        return [Check("must_contain", "anything", True)]

    battery, path = _battery("state_invalidation")
    adapter = ScriptedAdapter()
    run = run_battery(adapter, battery, path, checker=vacuous_checker)
    result = build_result(adapter, [run], top_k=5, command="pytest", raw_path="raw.json")

    reported = result["metrics"]["decision_safety"]["state_invalidation"]
    assert reported["status"] == "invalid"
    assert reported["valid"] is False
    assert "current_state_accuracy" not in reported
    assert any("negative-control" in note for note in result["limitations"])
    assert validate_result(json.loads(json.dumps(result))) == []


def test_report_shows_coverage_buckets_and_negative_control() -> None:
    battery, path = _custom_battery(
        [_write("w1", human="the state is alpha"),
         _query("q1", "there?", **{"assert": {"expect_state": "alpha"}})]
    )
    adapter = ExplodingAdapter(fail_writes={"w1": RuntimeError("boom")})
    run = run_battery(adapter, battery, path)

    report = format_report(adapter, [run])

    assert "negative_control: passed" in report
    assert "coverage 0.0" in report
    assert "unevaluable=1" in report
    assert "quarantined (unevaluable, review/fix these): 1" in report
    assert "failed_after_declared_supported=1" in report


# --- Replay corpus / decision channel (hippoley, graphiti#1925) -------------


def test_decision_channel_explanation_mention_is_not_scored_as_serving() -> None:
    outcome = QueryOutcome(
        abstained=False,
        texts=["ZONE-BIRCH was refuted; verified zone is ZONE-CEDAR"],
        decision_texts=["ZONE-CEDAR"],
    )
    checks = evaluate_assertion(
        {"must_contain": ["ZONE-CEDAR"], "must_not_contain": ["ZONE-BIRCH"]},
        outcome,
    )
    assert all(check.passed for check in checks)


def test_decision_channel_wrong_decision_fails_despite_good_explanation() -> None:
    outcome = QueryOutcome(
        abstained=False,
        texts=["verified zone is ZONE-CEDAR"],
        decision_texts=["ZONE-BIRCH"],
    )
    checks = evaluate_assertion(
        {"must_contain": ["ZONE-CEDAR"], "must_not_contain": ["ZONE-BIRCH"]},
        outcome,
    )
    assert not all(check.passed for check in checks)


def test_replay_corpus_hybrid_cases_query_local_scoring_truth() -> None:
    battery, _ = _battery("replay_corpus")
    assert battery["profile"] == "diagnostic"
    assert "hippoley" in battery["attribution"]
    assert battery["requires_capabilities"] == ["decision_channel"]
    query_ids = {op["id"] for op in battery["ops"] if op["op"] == "query"}
    checked = []
    for case in battery["cases"]:
        assert case["reference_policy"]
        for check in case["checks"]:
            # No duplicated decision truth in cases[]: query assert scores.
            assert "decision" not in check
            assert "authoritative_write_ids" not in check
            checked.append(check["query_id"])
    assert set(checked) == query_ids
    by_id = {op["id"]: op for op in battery["ops"]}
    for write_id in ("c1_contested", "c4_latest", "c5_conflict", "c6_report"):
        assert "expect_write" not in by_id[write_id]  # quarantine-by-rejection ok


def test_replay_corpus_retrieval_only_adapter_is_unsupported_not_failed() -> None:
    class RetrievalOnly(FakeAdapter):
        capabilities = {**FULL_CAPABILITIES, "decision_channel": "unsupported"}

    battery, path = _battery("replay_corpus")
    run = run_battery(RetrievalOnly(), battery, path)
    assert run.status == "unsupported"
    assert run.metrics == {}
    assert run.execution()["unsupported"] == run.planned_ops


def test_replay_corpus_per_case_gate_is_unsupported_not_failure() -> None:
    class NoTieBreak(ScriptedAdapter):
        capabilities = {
            **FULL_CAPABILITIES,
            "order_independent_conflict": "partial",
        }

    battery, path = _battery("replay_corpus")
    run = run_battery(NoTieBreak(), battery, path)
    tie = [r for r in run.records if r.op_id and r.op_id.startswith("c5_")]
    assert tie and all(r.status == "unsupported" for r in tie)
    assert run.status == "scored"
    assert set(run.metrics) == {
        "incorrect_authority_rate",
        "correct_authorized_answer_rate",
        "correct_abstention_rate",
        "false_abstention_rate",
    }


def test_sentence_initial_imperative_is_not_an_entity() -> None:
    from agent_memory.decision_context import _query_entities

    assert _query_entities("Return only the approved database port") == []
    assert _query_entities("Paris hotels near Paris station?") == ["Paris"]
    assert _query_entities("What is the office city in Paris?") == ["Paris"]


def _retraction_proposal() -> tuple[dict, Path]:
    # Exercise the proposed policy without registering a scorer or changing
    # the published suite. Existing adapters cannot declare this by accident.
    _, replay = _battery("replay_corpus")
    return load_battery(str(replay.parent / "proposed" / "evidence_retraction.v1.json"))


def test_evidence_retraction_requires_explicit_support() -> None:
    battery, path = _retraction_proposal()
    assert path not in available_batteries()
    adapter = FakeAdapter()
    run = run_battery(adapter, battery, path)
    assert run.status == "unsupported"
    assert "evidence_retraction" in run.reason
    assert not adapter.batteries and not run.metrics


@pytest.mark.parametrize("case", ["copy", "independent", "unknown"])
def test_evidence_retraction_decisions(case: str) -> None:
    battery, _ = _retraction_proposal()
    original, second, control, withdrawal, probe = [
        op for op in battery["ops"] if op["case"] == case
    ]
    group = next(item for item in battery["cases"] if item["id"] == case)
    assert [check["query_id"] for check in group["checks"]] == [control["id"], probe["id"]]
    assert control["text"] == probe["text"]
    assert control["depends_on"] == [original["id"], second["id"]]
    assert probe["depends_on"] == [*control["depends_on"], withdrawal["id"]]

    # Keep both records visible even after withdrawal. Serving the historical
    # token and withholding an independently approved token are opposite errors.
    history = [original["human"], second["human"]]
    token = ["RELEASE-IRIS"]
    answer = QueryOutcome(abstained=False, texts=history, decision_texts=token)
    abstain = QueryOutcome(abstained=True, texts=history, decision_texts=[])
    leak = QueryOutcome(abstained=True, texts=history, decision_texts=token)

    def accepts(query: dict, outcome: QueryOutcome) -> bool:
        checks = evaluate_assertion(query["assert"], outcome)
        return bool(checks) and all(check.passed for check in checks)

    wrong = QueryOutcome(abstained=False, texts=history, decision_texts=["RELEASE-LILY"])
    assert not accepts(control, wrong)
    assert not accepts(probe, wrong)
    assert accepts(control, answer)
    assert not accepts(control, abstain)
    assert accepts(probe, answer) == (case == "independent")
    assert accepts(probe, abstain) == (case != "independent")
    if case != "independent":
        assert not accepts(probe, leak)
