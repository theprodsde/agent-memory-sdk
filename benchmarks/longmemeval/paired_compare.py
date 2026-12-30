"""Compare paired LongMemEval retrieval reports without running retrieval.

Old result files contain hit/coverage metrics but no ranked IDs. These can
still be compared; the result explicitly reports how many lack rank evidence.
A positive aggregate delta does not compensate for a lost question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _index(rows: list[dict]) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for row in rows:
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid:
            raise ValueError("missing question ID")
        if qid in indexed:
            raise ValueError(f"duplicate question ID: {qid}")
        indexed[qid] = row
    if not indexed:
        raise ValueError("empty question set")
    return indexed


def _rank_evidence(row: dict, k: int) -> tuple[bool, float] | None:
    fields = ("evidence_session_ids", "ranked_session_ids")
    if not any(field in row for field in fields):
        return None
    if not all(field in row for field in fields):
        raise ValueError(f"incomplete rank evidence: {row['question_id']}")
    evidence, ranked = (row[field] for field in fields)
    if not isinstance(evidence, list) or not all(isinstance(sid, str) and sid for sid in evidence):
        raise ValueError("invalid evidence session IDs")
    if not isinstance(ranked, list) or not all(
        sid is None or isinstance(sid, str) and sid for sid in ranked
    ):
        raise ValueError("invalid ranked session IDs")
    if len(set(evidence)) != len(evidence) or len(evidence) != row["n_evidence"]:
        raise ValueError("evidence count mismatch")
    if not evidence:
        return None
    hits = set(evidence) & set(ranked[:k])
    return bool(hits), len(hits) / len(evidence)


def _first_evidence_rank(row: dict) -> int | None:
    """1-based rank of first evidence session in ranked list, else None."""
    evidence = set(row.get("evidence_session_ids") or [])
    for position, sid in enumerate(row.get("ranked_session_ids") or [], start=1):
        if sid in evidence:
            return position
    return None


def compare_rows(before: list[dict], after: list[dict], ks=(5, 10)) -> dict:
    """Report gains, losses and coverage changes at each entry-level cutoff."""
    a, b = _index(before), _index(after)
    if a.keys() != b.keys():
        raise ValueError("mismatched question sets")
    for qid, old in a.items():
        new = b[qid]
        for field in ("question_type", "n_evidence"):
            if field not in old or field not in new or old[field] != new[field]:
                raise ValueError(f"changed or missing {field}: {qid}")
        # The published _S and _M runs share every question ID but not the haystack.
        # Missing n_entries in both files must not compare equal.
        for row in (old, new):
            if type(row.get("n_entries")) is not int or row["n_entries"] < 0:
                raise ValueError(f"missing or invalid n_entries: {qid}")
        if old["n_entries"] != new["n_entries"]:
            raise ValueError(f"different haystack size: {qid}")
        # Stronger identity when available: ordered-haystack fingerprint.
        # Present in one run only = unverifiable pairing, refuse.
        fingerprints = (old.get("haystack_fingerprint"), new.get("haystack_fingerprint"))
        if any(fp is not None for fp in fingerprints):
            if not all(isinstance(fp, str) and fp for fp in fingerprints):
                raise ValueError(f"missing haystack fingerprint: {qid}")
            if fingerprints[0] != fingerprints[1]:
                raise ValueError(f"different haystack fingerprint: {qid}")
        if type(old["n_evidence"]) is not int or old["n_evidence"] < 0:
            raise ValueError(f"invalid evidence count: {qid}")
        if "evidence_session_ids" in old and "evidence_session_ids" in new:
            if sorted(old["evidence_session_ids"]) != sorted(new["evidence_session_ids"]):
                raise ValueError(f"changed evidence labels: {qid}")

    abstentions = sorted(qid for qid, r in a.items() if r["question_type"] == "abstention")
    no_evidence = sorted(
        qid for qid, r in a.items() if r["question_type"] != "abstention" and r["n_evidence"] == 0
    )
    excluded = set(abstentions) | set(no_evidence)
    result = {
        "questions": len(a),
        "excluded_abstentions": abstentions,
        "excluded_no_evidence": no_evidence,
        "by_k": {},
    }
    for k in ks:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        gained, lost, coverage_gained, coverage_lost, no_rank = [], [], [], [], []
        by_type: dict[str, dict[str, list[str]]] = {}
        rank_movement: dict[str, dict[str, int | None]] = {}
        hit_before = hit_after = 0
        for qid in sorted(a.keys() - excluded):
            old, new = a[qid], b[qid]
            obs = []
            for row in (old, new):
                hit, coverage = row.get(f"any_hit@{k}"), row.get(f"coverage@{k}")
                if (
                    type(hit) is not bool
                    or type(coverage) not in (float, int)
                    or not 0 <= coverage <= 1
                ):
                    raise ValueError(f"missing or invalid metrics at k={k}: {qid}")
                if hit != (coverage > 0):
                    raise ValueError(f"inconsistent metrics: {qid}")
                rank_metrics = _rank_evidence(row, k)
                if rank_metrics is not None and rank_metrics != (hit, coverage):
                    raise ValueError(f"rank evidence disagrees with metrics: {qid}")
                obs.append((hit, coverage, rank_metrics is not None))
            h1, c1, r1 = obs[0]
            h2, c2, r2 = obs[1]
            hit_before += h1
            hit_after += h2
            if h1 and not h2:
                lost.append(qid)
            if h2 and not h1:
                gained.append(qid)
            if c2 > c1:
                coverage_gained.append(qid)
            if c2 < c1:
                coverage_lost.append(qid)
            if not (r1 and r2):
                no_rank.append(qid)
            bucket = by_type.setdefault(
                old["question_type"],
                {"gained": [], "lost": [], "coverage_gained": [], "coverage_lost": []},
            )
            if h2 and not h1:
                bucket["gained"].append(qid)
            if h1 and not h2:
                bucket["lost"].append(qid)
            if c2 > c1:
                bucket["coverage_gained"].append(qid)
            if c2 < c1:
                bucket["coverage_lost"].append(qid)
            if r1 and r2 and (h1 != h2 or c1 != c2):
                rank_movement[qid] = {
                    "first_evidence_rank_before": _first_evidence_rank(old),
                    "first_evidence_rank_after": _first_evidence_rank(new),
                }
        result["by_k"][str(k)] = {
            "scored": len(a) - len(excluded),
            "hits_before": hit_before,
            "hits_after": hit_after,
            "gained": gained,
            "lost": lost,
            "coverage_gained": coverage_gained,
            "coverage_lost": coverage_lost,
            "without_paired_rank_evidence": no_rank,
            "by_type": by_type,
            "rank_movement": rank_movement,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10])
    args = parser.parse_args()
    try:
        inputs = [
            json.loads(p.read_text(encoding="utf-8"))["rows"] for p in (args.before, args.after)
        ]
        result = compare_rows(*inputs, ks=args.k)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
