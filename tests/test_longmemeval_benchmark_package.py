"""Unit tests for the reproducible benchmark package plumbing.

These test selection, hashing, statistics, plot data extraction and
the semantic runner's equivalence to the harness on a hand-built
fixture. They are not benchmark evidence; external claims come only
from runs on the pinned LongMemEval dataset.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "longmemeval"))

import bench_common  # noqa: E402
import compare_naive_rag as harness  # noqa: E402
import perf  # noqa: E402
import plots  # noqa: E402
import run_benchmark  # noqa: E402


def _question(qid, qtype):
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": f"Question {qid}?",
        "question_date": "2023/06/25 (Sun) 13:22",
        "answer": "25:50",
        "answer_session_ids": ["old_sess", "new_sess"],
        "haystack_dates": ["2023/05/23 (Tue) 13:01", "2023/05/30 (Tue) 13:53"],
        "haystack_session_ids": ["old_sess", "new_sess"],
        "haystack_sessions": [
            [{"role": "user", "content": "My charity 5K best was 27:12."},
             {"role": "assistant", "content": "Great running!"}],
            [{"role": "user", "content": "I beat my charity 5K best: 25:50."},
             {"role": "assistant", "content": "Well done!"}],
        ],
    }


def _dataset():
    data = []
    for i in range(24):
        data.append(_question(f"ss{i}", "single-session-user"))
    for i in range(6):
        data.append(_question(f"ku{i}", "knowledge-update"))
    for i in range(3):
        data.append(_question(f"abs{i}_abs", "abstention"))
    return data


def test_selection_is_deterministic_and_stratified():
    data = _dataset()
    first, _ = bench_common.select_questions(data, "quick", quick_n=11)
    second, _ = bench_common.select_questions(data, "quick", quick_n=11)
    assert [q["question_id"] for q in first] == [q["question_id"] for q in second]
    types = {bench_common.question_type(q) for q in first}
    assert types == {"single-session-user", "knowledge-update", "abstention"}

    semantic, _ = bench_common.select_questions(data, "semantic")
    ids = [q["question_id"] for q in semantic]
    # All KU + all abstention kept; other types thinned to every 12th.
    assert sum(i.startswith("ku") for i in ids) == 6
    assert sum(i.endswith("_abs") for i in ids) == 3
    assert sum(i.startswith("ss") for i in ids) == 2

    full, _ = bench_common.select_questions(data, "full", limit=5)
    assert [q["question_id"] for q in full] == [q["question_id"] for q in data[:5]]


def test_control_rotation_is_deterministic():
    controls = bench_common.control_questions(_dataset())
    assert controls["ku0"] == "Question ku1?"
    assert controls["ku5"] == "Question ku0?"  # wraps around


def test_hash_verification_refuses_unpinned(tmp_path):
    path = tmp_path / "longmemeval_s_cleaned.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        bench_common.verify_dataset(path)
    info = bench_common.verify_dataset(path, allow_unpinned=True)
    assert info["sha256_verified"] is False
    assert info["sha256_actual"] == hashlib.sha256(b"[]").hexdigest()
    assert info["revision"] == bench_common.DATASET_REVISION


def test_percentile_and_latency_stats():
    samples = [float(i) for i in range(1, 101)]
    assert bench_common.percentile(samples, 50) == 50.0
    assert bench_common.percentile(samples, 95) == 95.0
    assert bench_common.percentile([], 50) is None
    stats = bench_common.latency_stats(samples)
    assert stats["n"] == 100 and stats["p9999_ms"] == 100.0
    assert stats["p99_ms"] == 99.0 and stats["p999_ms"] == 100.0
    assert stats["max_ms"] == 100.0
    # Small-n tails must flag themselves as near-max, not estimates.
    assert stats["p99_reliable"] is False
    assert stats["p999_reliable"] is False
    assert stats["p9999_reliable"] is False
    big = bench_common.latency_stats([float(i) for i in range(10000)])
    assert big["p99_reliable"] is True and big["p999_reliable"] is True
    # n=10,000 gives p99.99 ~1 exceedance: still near-max, not reliable.
    assert big["p9999_reliable"] is False
    assert big["tail_exceedances"]["p999"] <= 10


def test_environment_capture_shape():
    env = bench_common.capture_environment()
    for key in ("python_version", "os", "cpu_logical_cores", "git",
                "captured_at_utc"):
        assert key in env
    assert env["cpu_logical_cores"] >= 1


def _fake_result(retrieval="lexical"):
    return {
        "config": {"retrieval": retrieval},
        "summary": {
            "n_questions": 500,
            "answerable": {
                "naive_est_tokens_mean": 2817.0,
                "decision_est_tokens_blind_mean": 781.0,
                "naive_entries_mean": 4.96,
                "decision_entries_blind_mean": 1.42,
                "naive_any_evidence": 0.917,
                "decision_any_evidence_blind": 0.838,
            },
            "answer_aware_ku": {
                "n": 72,
                "naive": {"correct": 0.958, "wrong": 0.917,
                          "both": 0.944, "neither": 0.0},
                "decision_blind": {"correct": 0.917, "wrong": 0.069,
                                   "both": 0.083, "neither": 0.028},
                "by_intent": {
                    "current": {"n": 59,
                                "naive": {"correct": 0.966, "wrong": 0.983},
                                "decision_blind": {"correct": 0.932, "wrong": 0.051}},
                },
            },
        },
    }


def test_tradeoff_rows_and_pareto():
    rows = plots.tradeoff_rows([_fake_result()])
    assert [r["arm"] for r in rows] == ["naive RAG", "decision", "no memory"]
    assert rows[2]["mean_est_tokens_answerable"] == 0.0
    points = [(r["mean_est_tokens_answerable"], r["correct_rate"] * 100)
              for r in rows]
    frontier = plots.pareto_frontier(points)
    # No-memory (0 tok, 0%), decision (781, 91.7), naive (2817, 95.8):
    # all three are non-dominated on tokens-vs-correct.
    assert len(frontier) == 3
    table = plots.format_tradeoff_table(rows)
    assert "91.7%" in table and "781" in table


def test_svg_generation_is_self_contained(tmp_path):
    outcome = plots.generate_plots([_fake_result()], [], tmp_path)
    assert outcome["svg"], "SVG must be written with or without matplotlib"
    for path in outcome["svg"]:
        content = Path(path).read_text(encoding="utf-8")
        assert content.startswith("<svg")
        assert "http" not in content.replace(
            "http://www.w3.org/2000/svg", ""), "no external assets"
    names = {Path(p).stem for p in outcome["svg"]}
    assert {"correct_wrong_tokens_by_arm", "correct_wrong_by_intent",
            "pareto_tokens_vs_correct", "pareto_wrong_vs_correct"} <= names


def test_perf_selection_and_cached_embedder():
    selected = perf.select_perf_questions(_dataset(), per_type=2)
    types = [bench_common.question_type(q) for q in selected]
    assert types.count("knowledge-update") == 2
    assert types.count("abstention") == 2

    calls = []

    def real(texts):
        calls.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    embedder = perf.CachedEmbedder(real, {"known": [0.0, 1.0]})
    assert embedder(["known"]) == [[0.0, 1.0]] and embedder.misses == 0
    assert embedder(["new"]) == [[1.0, 0.0]] and embedder.misses == 1
    assert embedder(["new"]) == [[1.0, 0.0]] and embedder.misses == 1


def test_semantic_runner_matches_harness_when_lexical():
    """run_question_with_embedder must not drift from the harness."""
    q = _question("ku1", "knowledge-update")
    expected = harness.run_question(
        q, dated=True, control_query="What is my hamster's name?",
        semantic=False, auto_supersede=True)
    actual = run_benchmark.run_question_with_embedder(
        q, control_query="What is my hamster's name?",
        semantic=False, embedder=None, auto_supersede=True)
    assert actual == expected


def test_results_schema_constants():
    assert bench_common.SCHEMA_VERSION == "1.0"
    assert bench_common.HEADLINE_CONFIG["top_k"] == harness.TOP_K
    # The pin is a full HF revision + full SHA-256, never a branch name.
    assert len(bench_common.DATASET_REVISION) == 40
    assert len(bench_common.DATASET_SHA256) == 64
    json.dumps(bench_common.HEADLINE_CONFIG)  # must stay JSON-serialisable
