"""Cross-platform smoke test for the LongMemEval retrieval CLI (#43).

Runs the real CLI against the tiny committed fixture via ``--data`` — no
network download, no semantic extras, no full benchmark — and checks the
output artifact contract: latency, CPU, and positive process RSS telemetry.
There is deliberately no accuracy or wall-time threshold.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "benchmarks" / "longmemeval" / "run_retrieval.py"
FIXTURE = REPO_ROOT / "benchmarks" / "longmemeval" / "fixtures" / "smoke_fixture.json"
CHECKER = REPO_ROOT / "benchmarks" / "longmemeval" / "check_smoke_result.py"


def run_cli(out_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--data",
            str(FIXTURE),
            "--out",
            str(out_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )


def test_fixture_is_tiny_and_non_ascii() -> None:
    # Non-ASCII content guards the UTF-8 read path: on Windows the locale
    # default encoding is not UTF-8, so a regression would break the smoke.
    raw = FIXTURE.read_text(encoding="utf-8")
    questions = json.loads(raw)

    assert 1 <= len(questions) <= 5
    assert any(ord(char) > 127 for char in raw)


def test_cli_smoke_artifact_has_latency_cpu_and_positive_rss(tmp_path: Path) -> None:
    out_path = tmp_path / "smoke-result.json"

    completed = run_cli(out_path)

    assert completed.returncode == 0, completed.stderr
    artifact = json.loads(out_path.read_text(encoding="utf-8"))
    summary = artifact["summary"]
    assert summary["n_questions"] == 2
    assert len(artifact["rows"]) == 2
    for row in artifact["rows"]:
        evidence = set(row["evidence_session_ids"])
        ranked = row["ranked_session_ids"]
        assert len(evidence) == row["n_evidence"]
        for k in (5, 10):
            hits = evidence & set(ranked[:k])
            assert row[f"any_hit@{k}"] == (bool(hits) if evidence else None)
            assert row[f"coverage@{k}"] == (len(hits) / len(evidence) if evidence else None)
    assert summary["latency_ms"]["p50"] is not None
    execution = summary["execution"]
    assert execution["run_wall_seconds"] >= 0
    assert execution["run_cpu_user_seconds"] >= 0
    assert execution["run_cpu_system_seconds"] >= 0
    assert execution["process_peak_rss_mb"] > 0

    checked = subprocess.run(
        [sys.executable, str(CHECKER), str(out_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr


def test_checker_rejects_non_positive_rss(tmp_path: Path) -> None:
    artifact = {
        "summary": {
            "n_questions": 1,
            "latency_ms": {"p50": 1.0},
            "execution": {
                "run_wall_seconds": 1.0,
                "run_cpu_user_seconds": 1.0,
                "run_cpu_system_seconds": 0.0,
                "process_peak_rss_mb": 0.0,
            },
        },
        "rows": [{}],
    }
    bad_path = tmp_path / "bad-result.json"
    bad_path.write_text(json.dumps(artifact), encoding="utf-8")

    checked = subprocess.run(
        [sys.executable, str(CHECKER), str(bad_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )

    assert checked.returncode != 0
    assert "process_peak_rss_mb" in checked.stderr
