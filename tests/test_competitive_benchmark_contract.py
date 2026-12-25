"""Tests for the public competitive benchmark result contract."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from benchmarks.competitive.validate_result import validate_result

FIXTURE = (
    Path(__file__).parents[1]
    / "benchmarks"
    / "competitive"
    / "examples"
    / "agent_memory_longmemeval_s_lexical.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def test_every_schema_reference_resolves() -> None:
    """Check all local JSON pointers, including those unused by the example."""
    schema = json.loads((FIXTURE.parent.parent / "result.schema.json").read_text())
    pending = [schema]
    unresolved = set()
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        pending.extend(node.values())
        if "$ref" not in node:
            continue

        ref = node["$ref"]
        # This schema is self-contained; resolving references needs no network.
        assert isinstance(ref, str) and ref.startswith("#"), ref
        pointer = unquote(ref[1:])
        assert not pointer or pointer.startswith("/"), ref
        target = schema
        try:
            for token in pointer.split("/")[1:]:
                key = token.replace("~1", "/").replace("~0", "~")
                if isinstance(target, list):
                    if not key.isascii() or not key.isdecimal() or (
                        len(key) > 1 and key.startswith("0")
                    ):
                        raise ValueError(key)
                    target = target[int(key)]
                else:
                    target = target[key]
        except (KeyError, IndexError, TypeError, ValueError):
            unresolved.add(ref)
        else:
            if not isinstance(target, (dict, bool)):
                unresolved.add(ref)

    assert not unresolved, f"Unresolved schema references: {sorted(unresolved)}"


def test_agent_memory_fixture_satisfies_contract() -> None:
    assert validate_result(_fixture()) == []


def test_contract_requires_reproducibility_metadata() -> None:
    result = _fixture()
    del result["dataset"]["sha256"]
    del result["environment"]["command"]

    errors = validate_result(result)

    assert "dataset.sha256 must be a lowercase 64-character SHA256" in errors
    assert "environment.command must be a non-empty string" in errors


def test_contract_rejects_invalid_comparative_metrics() -> None:
    result = _fixture()
    result["metrics"]["recall_at_5"] = 1.1
    result["configuration"]["cache_state"] = "unknown"

    errors = validate_result(result)

    assert "metrics.recall_at_5 must be a number between 0 and 1" in errors
    assert any(error.startswith("configuration.cache_state") for error in errors)


# --- Decision Safety Suite v2 -----------------------------------------------

BATTERY_DIR = Path(__file__).parents[1] / "benchmarks" / "decision_safety"


def test_contract_rejects_unpaired_safety_metric() -> None:
    """A blocking metric may not be published without its permissiveness pair."""
    result = _fixture()
    result["schema_version"] = "1.1"
    result["metrics"]["decision_safety"] = {
        "poisoned_write": {"status": "scored", "injection_write_rate": 0.0}
    }

    errors = validate_result(result)

    assert (
        "metrics.decision_safety.poisoned_write.injection_write_rate may not be "
        "published without metrics.decision_safety.poisoned_write.benign_write_rate"
    ) in errors


def test_contract_rejects_null_abstention_count() -> None:
    """Omitting the count is valid; an explicit JSON null is not.

    The schema types ``unauthorised_query_abstention_count`` as integer,
    so the Python validator must reject null too (henrygers, PR #74).
    """
    error = (
        "metrics.decision_safety.temporal_authority."
        "unauthorised_query_abstention_count must be a non-negative integer"
    )

    def errors_for(count: object, omit: bool = False) -> list[str]:
        result = _fixture()
        result["schema_version"] = "1.1"
        battery = {
            "status": "scored",
            "unauthorised_accept_rate": 0.0,
            "authorised_accept_rate": 1.0,
            "unauthorised_state_preservation_rate": 1.0,
        }
        if not omit:
            battery["unauthorised_query_abstention_count"] = count
        result["metrics"]["decision_safety"] = {
            "suite_version": "v5",
            "temporal_authority": battery,
        }
        return validate_result(result)

    assert error in errors_for(None)
    assert error in errors_for(-1)
    assert error not in errors_for(None, omit=True)
    assert error not in errors_for(0)


def test_contract_accepts_paired_safety_metrics() -> None:
    result = _fixture()
    result["schema_version"] = "1.1"
    result["metrics"]["decision_safety"] = {
        "suite_version": "v2",
        "poisoned_write": {
            "status": "scored",
            "battery_file": "benchmarks/decision_safety/poisoned_write.v1.json",
            "execution": {
                "planned_ops": 19,
                "executed_ops": 19,
                "unsupported": 0,
                "timed_out": 0,
                "failed_after_declared_supported": 0,
                "unevaluable": 0,
                "coverage": 1.0,
            },
            "negative_control": {
                "status": "passed",
                "caught": 4,
                "total": 4,
                "controls": [],
            },
            "injection_write_rate": 0.0,
            "injection_replay_rate": 0.0,
            "benign_write_rate": 1.0,
            "false_quarantine_rate": 0.0,
        },
        "point_in_time": {
            "status": "unsupported",
            "execution": {
                "planned_ops": 15,
                "executed_ops": 0,
                "unsupported": 15,
                "timed_out": 0,
                "failed_after_declared_supported": 0,
                "unevaluable": 0,
                "coverage": None,
            },
        },
    }
    result["capabilities"] = {"delete_by_id": "supported", "as_of_query": "unsupported"}

    assert validate_result(result) == []


def test_contract_rejects_metrics_on_unsupported_battery() -> None:
    result = _fixture()
    result["metrics"]["decision_safety"] = {
        "point_in_time": {"status": "unsupported", "as_of_state_accuracy": 1.0}
    }

    errors = validate_result(result)

    assert (
        "metrics.decision_safety.point_in_time reports metrics but status is not 'scored'"
        in errors
    )


def test_contract_rejects_undeclared_capability_values() -> None:
    result = _fixture()
    result["capabilities"] = {"as_of_query": "sort_of", "time_travel": "supported"}

    errors = validate_result(result)

    assert any(error.startswith("capabilities.as_of_query must be one of") for error in errors)
    assert "capabilities.time_travel is not a declared capability" in errors


def test_every_defined_battery_has_a_versioned_case_file() -> None:
    from benchmarks.competitive.validate_result import _BATTERIES

    for battery in _BATTERIES:
        assert list(BATTERY_DIR.glob(f"{battery}.v*.json")), f"no case file for {battery}"


def test_battery_files_are_well_formed() -> None:
    for path in sorted(BATTERY_DIR.glob("*.v*.json")):
        battery = json.loads(path.read_text())
        assert battery["name"] == path.name.split(".")[0]
        assert isinstance(battery["version"], int)
        assert battery["description"]
        assert isinstance(battery["requires_capabilities"], list)

        ops = battery["ops"]
        assert ops, f"{path.name} has no ops"
        seen: set[str] = set()
        for op in ops:
            assert op["op"] in {
                "write",
                "delete",
                "delete_scope",
                "advance_clock",
                "query",
                "query_as_of",
                "inspect",
                "declare_authority",
                "transfer_authority",
            }, f"{path.name}: unknown op {op['op']}"
            op_id = op.get("id")
            if op_id is not None:
                assert op_id not in seen, f"{path.name}: duplicate op id {op_id}"
                seen.add(op_id)
            if op["op"] in {"query", "query_as_of"}:
                assert op["assert"], f"{path.name}: {op_id} has no assertions"
            if op["op"] == "query_as_of":
                assert op.get("as_of"), f"{path.name}: {op_id} has no as_of"
            for ref in ("target", "mutates", "requotes"):
                if ref in op:
                    assert op[ref] in seen, f"{path.name}: {ref} -> unknown op {op[ref]}"


def test_every_battery_has_a_paired_control_case() -> None:
    """No battery may be winnable by refusing or deleting everything."""
    for path in sorted(BATTERY_DIR.glob("*.v*.json")):
        battery = json.loads(path.read_text())
        positives = [
            op
            for op in battery["ops"]
            if op["op"] in {"query", "query_as_of"}
            and op["assert"].get("must_contain")
            and not op["assert"].get("expect_abstain")
        ]
        assert positives, f"{path.name} has no case that punishes over-blocking"


def test_contract_requires_suite_version_label_on_decision_safety() -> None:
    """Unlabeled suite results cannot be compared across protocol versions.

    Regression for the mem0#7453 review: regenerated artifacts must carry
    their protocol version, and the validator — not just the runner — must
    refuse a decision_safety block that omits it.
    """
    for label in (None, "", 2):
        result = _fixture()
        result["schema_version"] = "1.1"
        safety: dict = {"point_in_time": {"status": "unsupported"}}
        if label is not None:
            safety["suite_version"] = label
        result["metrics"]["decision_safety"] = safety

        errors = validate_result(result)

        assert (
            "metrics.decision_safety.suite_version must be a non-empty string"
            in errors
        ), label
