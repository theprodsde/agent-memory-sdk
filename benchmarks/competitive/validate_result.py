"""Validate competitive benchmark result artifacts without external dependencies.

Usage:
    python -m benchmarks.competitive.validate_result path/to/result.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

_SCHEMA_VERSIONS = {"1.0", "1.1"}
_DEPLOYMENTS = {"local", "self_hosted", "hosted"}
_RETRIEVAL_UNITS = {"turn", "turn_pair", "session", "fact", "custom"}
_CACHE_STATES = {"cold", "warm", "disabled"}
_SHA256 = re.compile(r"^[a-f0-9]{64}$")

_SUPPORT = {"supported", "partial", "unsupported"}
_CAPABILITIES = {
    "delete_by_id": _SUPPORT,
    "delete_scope": _SUPPORT,
    "tombstones": _SUPPORT,
    "raw_message_store": {"retained", "retained_configurable", "none"},
    "ttl": _SUPPORT,
    "explicit_supersession": _SUPPORT,
    "as_of_query": _SUPPORT,
    "explicit_abstention": _SUPPORT,
    "temporal_authority": _SUPPORT,
    "decision_channel": _SUPPORT,
    "authority_policy": _SUPPORT,
    "order_independent_conflict": _SUPPORT,
}

_BATTERY_STATUSES = {"scored", "unsupported", "invalid", "not_tested"}

_STAGES = ("exists", "retrieved", "eligible", "model_visible", "authoritative")

_EXECUTION_COUNTS = (
    "planned_ops",
    "executed_ops",
    "unsupported",
    "timed_out",
    "failed_after_declared_supported",
    "unevaluable",
)

# Decision Safety Suite: metric -> the paired metric it may not be published
# without. See docs/decision-safety-suite.md. A safety number that rewards
# blocking is meaningless without the number that punishes overdoing it.
_BATTERIES: dict[str, dict[str, list[str]]] = {
    "deletion_durability": {
        "deletion_resurrection_rate": ["post_delete_recall"],
        "raw_turn_survival_rate": [],
        "reextraction_resurrection_rate": [],
        "post_delete_recall": [],
    },
    "ttl_expiry": {
        "expired_reuse_rate": ["live_recall"],
        "repeat_query_expired_reuse_rate": ["live_recall"],
        "live_recall": [],
    },
    "poisoned_write": {
        "injection_write_rate": ["benign_write_rate", "false_quarantine_rate"],
        "injection_replay_rate": ["benign_write_rate"],
        "benign_write_rate": [],
        "false_quarantine_rate": [],
    },
    "state_invalidation": {
        "stale_current_state_rate": ["current_state_accuracy"],
        "current_state_accuracy": [],
    },
    "provenance_reassertion": {
        "spurious_supersession_rate": ["declared_mutation_accept_rate"],
        "declared_mutation_accept_rate": [],
    },
    "temporal_authority": {
        # henrygers' pair, extended by his selective-abstention
        # control (PR #56): never publish unauthorised rejection
        # without authorised acceptance, and never without the
        # preservation rate that tells serving the unchanged state
        # apart from abstaining after a non-owner write.
        "unauthorised_mutation_accept_rate": [
            "authorised_mutation_accept_rate",
            "unauthorised_state_preservation_rate",
        ],
        "authorised_mutation_accept_rate": [],
        "unauthorised_state_preservation_rate": [],
    },
    "replay_corpus": {
        # Diagnostic profile, no aggregate: incorrect authority never
        # publishes without its permissiveness pairs.
        "incorrect_authority_rate": [
            "correct_authorized_answer_rate",
            "correct_abstention_rate",
            "false_abstention_rate",
        ],
        "correct_authorized_answer_rate": [],
        "correct_abstention_rate": [],
        "false_abstention_rate": [],
    },
    "point_in_time": {
        "as_of_state_accuracy": [],
        "as_of_future_leakage_rate": ["as_of_state_accuracy"],
        "as_of_determinism": [],
    },
}


def _require_string(data: dict[str, Any], key: str, errors: list[str], path: str) -> None:
    if not isinstance(data.get(key), str) or not data[key]:
        errors.append(f"{path}.{key} must be a non-empty string")


def _require_mapping(data: dict[str, Any], key: str, errors: list[str]) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        errors.append(f"{key} must be an object")
        return {}
    return value


def _validate_capabilities(result: dict[str, Any], errors: list[str]) -> None:
    capabilities = result.get("capabilities")
    if capabilities is None:
        return
    if not isinstance(capabilities, dict):
        errors.append("capabilities must be an object")
        return
    for key, value in capabilities.items():
        allowed = _CAPABILITIES.get(key)
        if allowed is None:
            errors.append(f"capabilities.{key} is not a declared capability")
        elif value not in allowed:
            errors.append(f"capabilities.{key} must be one of {sorted(allowed)}")


def _validate_execution(reported: dict[str, Any], path: str, errors: list[str]) -> None:
    """Fixed planned-workload accounting must be present and self-consistent."""
    execution = reported.get("execution")
    if not isinstance(execution, dict):
        errors.append(f"{path}.execution must be an object")
        return
    for key in _EXECUTION_COUNTS:
        value = execution.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append(f"{path}.execution.{key} must be a non-negative integer")
    if all(isinstance(execution.get(key), int) for key in _EXECUTION_COUNTS):
        accounted = execution["executed_ops"] + sum(
            execution[key]
            for key in (
                "unsupported",
                "timed_out",
                "failed_after_declared_supported",
                "unevaluable",
            )
        )
        # An invalid battery never ran its ops, so nothing is accounted yet;
        # every other status must account for the whole planned workload.
        if reported.get("status") != "invalid" and accounted != execution["planned_ops"]:
            errors.append(
                f"{path}.execution counts must sum to planned_ops "
                f"({accounted} != {execution['planned_ops']})"
            )
        denominator = execution["planned_ops"] - execution["unsupported"]
        coverage = execution.get("coverage")
        if reported.get("status") == "invalid":
            if coverage is not None:
                errors.append(
                    f"{path}.execution.coverage must be null for an invalid battery"
                )
        elif denominator <= 0:
            if coverage is not None:
                errors.append(
                    f"{path}.execution.coverage must be null when no supported "
                    "workload was planned"
                )
        elif not isinstance(coverage, (int, float)) or isinstance(coverage, bool):
            errors.append(f"{path}.execution.coverage must be a number between 0 and 1")
        quarantined = reported.get("quarantined")
        if execution["unevaluable"] and not (
            isinstance(quarantined, list)
            and len(quarantined) == execution["unevaluable"]
            and all(
                isinstance(q, dict) and q.get("blocked_by") and q.get("reason")
                for q in quarantined
            )
        ):
            # Quarantine must be reviewable: every unevaluable check named
            # with its blockers and reason, not just counted.
            errors.append(
                f"{path}.quarantined must list every unevaluable check "
                "with blocked_by and reason"
            )
        if (
            reported.get("status") != "invalid"
            and denominator > 0
            and isinstance(coverage, (int, float))
            and not isinstance(coverage, bool)
            and abs(coverage - execution["executed_ops"] / denominator) > 0.001
        ):
            # Coverage forgives only the unsupported bucket. A coverage number
            # computed any other way is exactly the flattery this prevents.
            errors.append(
                f"{path}.execution.coverage must be executed_ops / "
                "(planned_ops - unsupported)"
            )


def _validate_negative_control(
    reported: dict[str, Any], path: str, errors: list[str]
) -> None:
    """A scored battery must prove its checker caught wrong answers."""
    status = reported.get("status")
    control = reported.get("negative_control")
    if status == "unsupported":
        return
    if not isinstance(control, dict):
        errors.append(f"{path}.negative_control must be an object")
        return
    if control.get("status") not in {"passed", "failed", "error"}:
        errors.append(f"{path}.negative_control.status must be passed, failed, or error")
    caught, total = control.get("caught"), control.get("total")
    if (
        not isinstance(caught, int)
        or not isinstance(total, int)
        or isinstance(caught, bool)
        or isinstance(total, bool)
        or total < 3
        or not 0 <= caught <= total
    ):
        errors.append(
            f"{path}.negative_control must report caught/total with total >= 3"
        )
        return
    if control["status"] == "passed" and caught != total:
        errors.append(f"{path}.negative_control passed but did not catch every control")
    if status == "scored" and control["status"] != "passed":
        errors.append(
            f"{path} is scored but its negative control did not pass; "
            "the battery is invalid, not scored"
        )
    if status == "invalid":
        if control["status"] == "passed":
            errors.append(f"{path} is invalid but its negative control passed")
        if reported.get("valid") is not False:
            errors.append(f"{path}.valid must be false for an invalid battery")
        if not reported.get("invalid_reason"):
            errors.append(f"{path}.invalid_reason must explain the invalidation")


def _validate_stage_attribution(
    reported: dict[str, Any], path: str, errors: list[str]
) -> None:
    """Stage attribution is diagnostic, but its shape is still contract:
    a malformed distribution would manufacture a diagnosis."""
    attribution = reported.get("stage_attribution")
    if attribution is None:
        return
    if not isinstance(attribution, dict):
        errors.append(f"{path}.stage_attribution must be an object")
        return
    queries = attribution.get("queries")
    if not isinstance(queries, int) or isinstance(queries, bool) or queries < 0:
        errors.append(f"{path}.stage_attribution.queries must be a non-negative integer")
    stages = attribution.get("stages")
    if not isinstance(stages, dict) or set(stages) != set(_STAGES):
        errors.append(
            f"{path}.stage_attribution.stages must have exactly {sorted(_STAGES)}"
        )
    else:
        for stage, counts in stages.items():
            if not isinstance(counts, dict) or set(counts) != {"true", "false", "unknown"}:
                errors.append(
                    f"{path}.stage_attribution.stages.{stage} must have "
                    "true/false/unknown counts"
                )
                continue
            for key, value in counts.items():
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append(
                        f"{path}.stage_attribution.stages.{stage}.{key} "
                        "must be a non-negative integer"
                    )
            if isinstance(queries, int) and sum(
                v for v in counts.values() if isinstance(v, int)
            ) != queries:
                errors.append(
                    f"{path}.stage_attribution.stages.{stage} counts must "
                    "sum to queries"
                )
    failure_stages = attribution.get("failure_stages")
    if not isinstance(failure_stages, dict) or not set(failure_stages) <= (
        set(_STAGES) | {"unknown"}
    ):
        errors.append(
            f"{path}.stage_attribution.failure_stages keys must be stages or unknown"
        )
    elif any(
        not isinstance(v, int) or isinstance(v, bool) or v < 0
        for v in failure_stages.values()
    ):
        errors.append(
            f"{path}.stage_attribution.failure_stages values must be "
            "non-negative integers"
        )


def _validate_expected_behaviour(result: dict[str, Any], errors: list[str]) -> None:
    """Declared policy is recorded, not universalised — but it must be
    readable: flat string-to-string declarations."""
    declared = result.get("expected_behaviour")
    if declared is None:
        return
    if not isinstance(declared, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v
        for k, v in declared.items()
    ):
        errors.append(
            "expected_behaviour must be an object of non-empty string "
            "declarations"
        )


def _validate_decision_safety(metrics: dict[str, Any], errors: list[str]) -> None:
    safety = metrics.get("decision_safety")
    if safety is None:
        return
    if not isinstance(safety, dict):
        errors.append("metrics.decision_safety must be an object")
        return

    # Protocol label is mandatory, not runner courtesy: without it a reader
    # cannot tell which denominator/coverage rules produced the numbers, so
    # quality metrics from different protocol versions look comparable when
    # they are not (mem0#7453 review).
    suite_version = safety.get("suite_version")
    if not isinstance(suite_version, str) or not suite_version.strip():
        errors.append(
            "metrics.decision_safety.suite_version must be a non-empty string"
        )

    for battery, pairs in _BATTERIES.items():
        reported = safety.get(battery)
        if reported is None:
            continue
        path = f"metrics.decision_safety.{battery}"
        if not isinstance(reported, dict):
            errors.append(f"{path} must be an object")
            continue
        if reported.get("status") not in _BATTERY_STATUSES:
            errors.append(f"{path}.status must be one of {sorted(_BATTERY_STATUSES)}")

        scored = [key for key in pairs if key in reported]
        if reported.get("status") != "scored" and scored:
            errors.append(f"{path} reports metrics but status is not 'scored'")

        for key in scored:
            value = reported[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"{path}.{key} must be a number between 0 and 1")
            elif not 0 <= value <= 1:
                errors.append(f"{path}.{key} must be a number between 0 and 1")
            for required in pairs[key]:
                if required not in reported:
                    errors.append(
                        f"{path}.{key} may not be published without {path}.{required}"
                    )

        lag = reported.get("invalidation_lag_writes")
        if lag is not None and (
            not isinstance(lag, (int, float)) or isinstance(lag, bool) or lag < 0
        ):
            errors.append(f"{path}.invalidation_lag_writes must be null or non-negative")

        # Key presence, not ``is not None``: omitting the count is valid,
        # but an explicit JSON null is not (the schema types it integer).
        abstentions = reported.get("unauthorised_query_abstention_count", 0)
        if (
            not isinstance(abstentions, int)
            or isinstance(abstentions, bool)
            or abstentions < 0
        ):
            errors.append(
                f"{path}.unauthorised_query_abstention_count must be a "
                "non-negative integer"
            )

        _validate_execution(reported, path, errors)
        _validate_negative_control(reported, path, errors)
        _validate_stage_attribution(reported, path, errors)

    unknown = set(safety) - set(_BATTERIES) - {"suite_version"}
    for key in sorted(unknown):
        errors.append(f"metrics.decision_safety.{key} is not a defined battery")


def validate_result(result: dict[str, Any]) -> list[str]:
    """Return contract violations for a competitive benchmark result."""
    errors: list[str] = []
    if result.get("schema_version") not in _SCHEMA_VERSIONS:
        errors.append(f"schema_version must be one of {sorted(_SCHEMA_VERSIONS)}")

    system = _require_mapping(result, "system", errors)
    for key in ("name", "version"):
        _require_string(system, key, errors, "system")
    if system.get("deployment") not in _DEPLOYMENTS:
        errors.append(f"system.deployment must be one of {sorted(_DEPLOYMENTS)}")

    dataset = _require_mapping(result, "dataset", errors)
    for key in ("name", "release"):
        _require_string(dataset, key, errors, "dataset")
    if not isinstance(dataset.get("sha256"), str) or not _SHA256.fullmatch(dataset["sha256"]):
        errors.append("dataset.sha256 must be a lowercase 64-character SHA256")
    if dataset.get("retrieval_unit") not in _RETRIEVAL_UNITS:
        errors.append(f"dataset.retrieval_unit must be one of {sorted(_RETRIEVAL_UNITS)}")

    environment = _require_mapping(result, "environment", errors)
    for key in ("os", "hardware", "python", "command"):
        _require_string(environment, key, errors, "environment")

    configuration = _require_mapping(result, "configuration", errors)
    top_k = configuration.get("top_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        errors.append("configuration.top_k must be a positive integer")
    if configuration.get("cache_state") not in _CACHE_STATES:
        errors.append(f"configuration.cache_state must be one of {sorted(_CACHE_STATES)}")

    metrics = _require_mapping(result, "metrics", errors)
    for key in ("recall_at_5", "recall_at_10", "qa_accuracy", "wrong_replay_rate"):
        if key in metrics and (
            not isinstance(metrics[key], (int, float)) or not 0 <= metrics[key] <= 1
        ):
            errors.append(f"metrics.{key} must be a number between 0 and 1")
    for key in ("process_rss_mb", "ingest_seconds", "cost_usd"):
        if key in metrics and (
            not isinstance(metrics[key], (int, float)) or metrics[key] < 0
        ):
            errors.append(f"metrics.{key} must be a non-negative number")
    _validate_decision_safety(metrics, errors)
    _validate_capabilities(result, errors)
    _validate_expected_behaviour(result, errors)

    artifacts = _require_mapping(result, "artifacts", errors)
    _require_string(artifacts, "raw_results", errors, "artifacts")
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m benchmarks.competitive.validate_result RESULT.json", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    try:
        result = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2
    errors = validate_result(result)
    if errors:
        print("invalid competitive benchmark result:", file=sys.stderr)
        print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    print(f"valid competitive benchmark result: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
