"""Regression coverage for paired LongMemEval comparisons."""

import json
import sys
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "longmemeval"
sys.path.insert(0, str(BENCHMARK))
from paired_compare import compare_rows  # noqa: E402


def row(qid, evidence, ranked, kind="single-session-user"):
    r = {
        "question_id": qid,
        "question_type": kind,
        "n_evidence": len(evidence),
        "n_entries": 48,
        "evidence_session_ids": evidence,
        "ranked_session_ids": ranked,
    }
    for k in (5, 10):
        hits = set(evidence) & set(ranked[:k])
        r[f"any_hit@{k}"] = bool(hits) if evidence else None
        r[f"coverage@{k}"] = len(hits) / len(evidence) if evidence else None
    return r


def test_equal_aggregate_reports_both_sides_and_exclusions():
    a = [
        row("lost", ["x"], ["x"]),
        row("gained", ["x"], ["y"]),
        row("abs", [], ["y"], "abstention"),
        row("none", [], []),
    ]
    b = [
        row("gained", ["x"], ["x"]),
        row("lost", ["x"], ["y"]),
        row("none", [], []),
        row("abs", [], ["y"], "abstention"),
    ]
    r = compare_rows(a, b)
    assert r["excluded_abstentions"] == ["abs"]
    assert r["excluded_no_evidence"] == ["none"]
    for k in ("5", "10"):
        assert r["by_k"][k]["gained"] == ["gained"]
        assert r["by_k"][k]["lost"] == ["lost"]
        assert r["by_k"][k]["hits_before"] == r["by_k"][k]["hits_after"] == 1
        assert r["by_k"][k]["scored"] == 2
        assert not r["by_k"][k]["without_paired_rank_evidence"]


def test_entry_positions_duplicate_and_missing_sessions():
    a = row("q", ["x", "e"], ["x", None, "x", "x", "x", "e"])
    b = row("q", ["x", "e"], ["x", "e", None, "x", "x", "x"])
    r = compare_rows([a], [b])["by_k"]
    assert r["5"]["coverage_gained"] == ["q"]
    assert not r["5"]["gained"]
    assert not r["10"]["coverage_gained"]


def test_legacy_rows_remain_comparable_but_not_rank_evidence():
    a = row("q", ["x"], ["x"])
    b = row("q", ["x"], ["y"])
    for r in (a, b):
        del r["ranked_session_ids"], r["evidence_session_ids"]
    r = compare_rows([a], [b])["by_k"]["5"]
    assert r["lost"] == ["q"]
    assert r["without_paired_rank_evidence"] == ["q"]


def test_mismatched_and_duplicate_questions_fail():
    a, b = row("a", ["x"], ["x"]), row("b", ["x"], ["x"])
    with pytest.raises(ValueError, match="mismatched"):
        compare_rows([a], [b])
    with pytest.raises(ValueError, match="duplicate"):
        compare_rows([a, a], [a])


def test_changed_labels_and_inconsistent_metrics_fail():
    a = row("q", ["x"], ["x"])
    b = row("q", ["y"], ["x"])
    with pytest.raises(ValueError, match="changed evidence labels"):
        compare_rows([a], [b])
    b = row("q", ["x"], ["x"])
    b["any_hit@5"], b["coverage@5"] = False, 0
    with pytest.raises(ValueError, match="rank evidence disagrees"):
        compare_rows([a], [b])


def test_same_questions_on_another_haystack_fail():
    small, large = (
        json.loads((BENCHMARK / name).read_text(encoding="utf-8"))["rows"]
        for name in ("results_lexical_500q_final.json", "results_lexical_M_500q.json")
    )
    assert {r["question_id"] for r in small} == {r["question_id"] for r in large}
    with pytest.raises(ValueError, match="different haystack size"):
        compare_rows(small, large)


def test_missing_n_entries_in_both_refused():
    a, b = row("q", ["x"], ["x"]), row("q", ["x"], ["x"])
    del a["n_entries"], b["n_entries"]
    with pytest.raises(ValueError, match="n_entries"):
        compare_rows([a], [b])


def test_same_size_different_haystack_fingerprint_refused():
    a, b = row("q", ["x"], ["x"]), row("q", ["x"], ["x"])
    a["haystack_fingerprint"], b["haystack_fingerprint"] = "aaa", "bbb"
    with pytest.raises(ValueError, match="fingerprint"):
        compare_rows([a], [b])


def test_fingerprint_in_one_run_only_refused():
    a, b = row("q", ["x"], ["x"]), row("q", ["x"], ["x"])
    a["haystack_fingerprint"] = "aaa"
    with pytest.raises(ValueError, match="fingerprint"):
        compare_rows([a], [b])


def test_by_type_and_rank_movement_surface_temporal_loss():
    a = [row("t1", ["x"], ["x", "y"], "temporal-reasoning"),
         row("u1", ["x"], ["y", "x"], "single-session-user")]
    b = [row("t1", ["x"], ["y"] * 6, "temporal-reasoning"),
         row("u1", ["x"], ["x", "y"], "single-session-user")]
    for r in a + b:
        r["haystack_fingerprint"] = "same"
    by_k = compare_rows(a, b)["by_k"]["5"]
    assert by_k["by_type"]["temporal-reasoning"]["lost"] == ["t1"]
    assert by_k["rank_movement"]["t1"] == {
        "first_evidence_rank_before": 1,
        "first_evidence_rank_after": None,
    }
