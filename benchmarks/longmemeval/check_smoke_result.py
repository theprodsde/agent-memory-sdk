"""Validate a LongMemEval smoke-run artifact's output contract (#43).

Checks successful execution shape only — latency, CPU, and positive process
RSS telemetry present. Deliberately no accuracy or wall-time threshold: the
Windows/macOS smoke job proves the runner works there, not how fast or how
well it retrieves on a two-question fixture.

Usage:
    python benchmarks/longmemeval/check_smoke_result.py smoke-result.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def check_artifact(artifact: dict) -> list[str]:
    """Return contract violations (empty list means the artifact is valid)."""
    problems: list[str] = []
    summary = artifact.get("summary")
    if not isinstance(summary, dict):
        return ["summary is missing or not an object"]

    n_questions = summary.get("n_questions")
    if not isinstance(n_questions, int) or n_questions < 1:
        problems.append(f"n_questions must be a positive integer, got {n_questions!r}")
    rows = artifact.get("rows")
    if not isinstance(rows, list) or (isinstance(n_questions, int) and len(rows) != n_questions):
        problems.append("rows must be a list with one entry per question")

    latency = summary.get("latency_ms")
    p50 = latency.get("p50") if isinstance(latency, dict) else None
    if not _is_finite_number(p50) or p50 < 0:
        problems.append(f"latency_ms.p50 must be a non-negative number, got {p50!r}")

    execution = summary.get("execution")
    if not isinstance(execution, dict):
        problems.append("execution telemetry is missing or not an object")
        return problems
    for field in ("run_wall_seconds", "run_cpu_user_seconds", "run_cpu_system_seconds"):
        value = execution.get(field)
        if not _is_finite_number(value) or value < 0:
            problems.append(f"{field} must be a non-negative number, got {value!r}")
    rss = execution.get("process_peak_rss_mb")
    if not _is_finite_number(rss) or rss <= 0:
        problems.append(f"process_peak_rss_mb must be positive, got {rss!r}")
    return problems


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="smoke-run output JSON to validate")
    args = parser.parse_args(argv)

    try:
        artifact = json.loads(Path(args.result).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"smoke check failed: cannot read {args.result}: {exc}", file=sys.stderr)
        return 1

    problems = check_artifact(artifact)
    if problems:
        for problem in problems:
            print(f"smoke check failed: {problem}", file=sys.stderr)
        return 1
    execution = artifact["summary"]["execution"]
    print(
        "smoke check passed: "
        f"n_questions={artifact['summary']['n_questions']} "
        f"p50_ms={artifact['summary']['latency_ms']['p50']} "
        f"cpu_user_s={execution['run_cpu_user_seconds']} "
        f"process_peak_rss_mb={execution['process_peak_rss_mb']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
