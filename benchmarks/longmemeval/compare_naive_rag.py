"""LongMemEval_S: naive RAG injection vs agent-memory-sdk decision layer.

Pre-registered design (written before the first run, 2026-12-28):

Question: given the *same* store, *same* lexical retrieval, and *same*
top-k=5 candidate budget, what changes when retrieved memories pass through
the SDK decision layer (REPLAY / RESTORE / VERIFY / NONE) instead of being
injected into the prompt as-is?

Arms (paired, per question, one fresh store per question):
  A  naive RAG   -- inject all top-5 retrieved entries as context, always.
                    No abstention mechanism exists in this arm by
                    construction; that definitional fact is reported, not
                    dressed up as a discovery.
  B  decision    -- resolve(question, top_k=5); blind-served context is
                    decision.context for REPLAY/RESTORE. VERIFY context is
                    flagged-for-validation, counted separately, never as
                    blind-served. NONE serves nothing.

Ingestion (primary): turn pairs as in run_retrieval.py, plus the dataset's
own session timestamps via valid_from=session date and an injected
ManualClock at question_date (clock.py documents benchmark harnesses as the
intended use). Both arms share the identical store, so dating cannot favour
one arm. Sensitivity run: --undated reproduces the existing harness
ingestion (no timestamps) on knowledge-update + abstention questions.

Metrics (fixed denominator = all questions run; no LLM judge):
  * knowledge-update (n=72): current-evidence session served, stale-evidence
    session served, both present (ambiguous context), stale-only (worst
    case), top-1 candidate is the stale session. Current vs stale is defined
    by haystack session date, not by id suffix.
  * answerable questions: any evidence served, evidence coverage of served
    context, B false-abstention (NONE) and VERIFY rates, action mix.
  * abstention questions (_abs, n=30): B NONE rate, B wrong-REPLAY rate.
  * negative control: each knowledge-update store is also queried with the
    *next* knowledge-update question (deterministic rotation, unrelated
    topic); A injects anyway, B should abstain.
  * context cost: entries served and estimated tokens served per query
    (chars/4 estimate over query+response text), paired per question.
  * Recall@5 of the shared candidate pool (parity check; note this pool is
    not session-diversified, unlike run_retrieval.py's published number).
  * Paired discordant counts (A-only vs B-only) for headline metrics.
  * Answer-aware KU scoring (added 2026-12-29, reported alongside, never
    replacing, the session metric above): question intent classified by
    closed-class temporal grammar (current / previous / comparative);
    desired evidence is current session, stale session, or both
    respectively. Serving the previous value on a previous-value
    question is correct, not contamination; comparative questions need
    both values. Gold-answer text presence in served context is a
    secondary check on checkable answers only.

Limits stated up front: lexical retrieval only (semantic ingest is ~2h and
its decision thresholds are known-miscalibrated, see REPORT.md); served
context is measured, not generated answers -- an LLM given both stale and
current values with dates might still answer correctly, so "stale present"
is context contamination, not a proven wrong answer. Dataset:
xiaowu0162/longmemeval-cleaned (MIT), longmemeval_s_cleaned.json; download
it yourself, it is never vendored (data/ is gitignored).

Usage:
    python benchmarks/longmemeval/compare_naive_rag.py --data /path/to/longmemeval_s_cleaned.json
    python benchmarks/longmemeval/compare_naive_rag.py --data ... --undated --types knowledge-update,abstention
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))

from run_retrieval import _close_store, pair_turns  # noqa: E402

from agent_memory import IngestionConfig, Memory  # noqa: E402
from agent_memory.clock import ManualClock  # noqa: E402
from agent_memory.decision_context import _temporal_intent  # noqa: E402

TOP_K = 5
DATE_FMT = "%Y/%m/%d (%a) %H:%M"


def parse_date(text: str) -> datetime:
    return datetime.strptime(text, DATE_FMT).replace(tzinfo=timezone.utc)


def est_tokens(text: str) -> float:
    """Chars/4 token estimate; labelled an estimate wherever reported."""
    return len(text) / 4.0


def entry_text(entry) -> str:
    return f"{entry.query}\n{entry.response}"


def current_and_stale(q: dict) -> tuple[str, str] | None:
    """For knowledge-update: (current, stale) evidence session by date."""
    if len(q["answer_session_ids"]) != 2:
        return None
    dates = dict(zip(q["haystack_session_ids"], q["haystack_dates"]))
    a, b = q["answer_session_ids"]
    if a not in dates or b not in dates:
        return None
    return (a, b) if parse_date(dates[a]) >= parse_date(dates[b]) else (b, a)


# --- Answer-aware scoring -------------------------------------------------
# Intent classification is shared with the decision layer
# (decision_context._temporal_intent, closed-class temporal grammar in
# injected DecisionConfig) so serving and scoring cannot drift apart.
def classify_intent(question: str) -> tuple[str, str]:
    """(intent, basis): current | previous | comparative. See
    decision_context._temporal_intent for the grammar and default."""
    return _temporal_intent(question)


def answer_aware_metrics(served_sessions, *, current: str, stale: str, intent: str) -> dict:
    """Score served sessions against the value(s) the question asks for."""
    served = set(served_sessions)
    has_current, has_stale = current in served, stale in served
    if intent == "previous":
        correct, wrong = has_stale, has_current
    elif intent == "comparative":
        correct, wrong = has_current and has_stale, False
    else:  # current
        correct, wrong = has_current, has_stale
    return {
        "correct": correct,
        "wrong": wrong,
        "both": has_current and has_stale,
        "neither": not has_current and not has_stale,
    }


def _answer_text_checkable(answer) -> bool:
    """Gold answers too generic to string-match (Yes, four) are excluded."""
    text = str(answer).strip().lower()
    if text in {"yes", "no", "yes.", "no."} or len(text) < 3:
        return False
    return any(ch.isdigit() for ch in text) or len(text.split()) >= 2 or len(text) >= 5


def _answer_text_present(answer, served_texts: list[str]) -> bool | None:
    if not _answer_text_checkable(answer):
        return None
    needle = re.sub(r"[^a-z0-9]+", " ", str(answer).lower()).strip()
    haystack = re.sub(r"[^a-z0-9]+", " ", " ".join(served_texts).lower())
    return needle in haystack


def served_metrics(served_sessions: list[str], evidence: set[str]) -> dict:
    hits = evidence & set(served_sessions)
    return {
        "any_evidence": bool(hits) if evidence else None,
        "coverage": (len(hits) / len(evidence)) if evidence else None,
    }


def run_question(q: dict, *, dated: bool, control_query: str | None, semantic: bool = False, auto_supersede: bool = False, statement_jaccard: float = 0.4, declared_gate: bool = True) -> dict:
    is_abs = q["question_id"].endswith("_abs")
    evidence = set() if is_abs else set(q["answer_session_ids"])
    clock = ManualClock(parse_date(q["question_date"])) if dated else None

    with tempfile.TemporaryDirectory() as tmp:
        memory = Memory(persist_dir=tmp, enable_embeddings=semantic, clock=clock, auto_supersede=auto_supersede,
            ingestion_config=IngestionConfig(statement_jaccard=statement_jaccard, require_declared_change=declared_gate))
        try:
            for sid, session, sdate in zip(
                q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]
            ):
                for user_text, assistant_text in pair_turns(session):
                    memory.remember(
                        user_text,
                        assistant_text,
                        metadata={"session_id": sid},
                        valid_from=parse_date(sdate) if dated else None,
                    )
            # Arm A candidate pool == the pool resolve() draws from.
            pool = memory.retriever.retrieve(q["question"], top_k=TOP_K)
            decision = memory.resolve(q["question"], top_k=TOP_K)
            control = None
            if control_query:
                c_pool = memory.retriever.retrieve(control_query, top_k=TOP_K)
                c_decision = memory.resolve(control_query, top_k=TOP_K)
                control = {
                    "naive_entries_served": len(c_pool),
                    "action": c_decision.action.value,
                    "blind_entries_served": (
                        len(c_decision.context)
                        if c_decision.action.value in ("replay", "restore")
                        else 0
                    ),
                }
        finally:
            _close_store(memory)

    pool_sessions = [(r.entry.metadata or {}).get("session_id") for r in pool]
    action = decision.action.value
    blind = decision.context if action in ("replay", "restore") else []
    verify_ctx = decision.context if action == "verify" else []
    blind_sessions = [(r.entry.metadata or {}).get("session_id") for r in blind]
    verify_sessions = [(r.entry.metadata or {}).get("session_id") for r in verify_ctx]

    row: dict = {
        "question_id": q["question_id"],
        "question_type": "abstention" if is_abs else q["question_type"],
        "action": action,
        "pool_sessions": pool_sessions,
        "blind_sessions": blind_sessions,
        "verify_sessions": verify_sessions,
        "naive": {
            "entries_served": len(pool),
            "est_tokens": round(sum(est_tokens(entry_text(r.entry)) for r in pool), 1),
            **served_metrics(pool_sessions, evidence),
        },
        "decision": {
            "entries_served_blind": len(blind),
            "entries_flagged_verify": len(verify_ctx),
            "est_tokens_blind": round(
                sum(est_tokens(entry_text(r.entry)) for r in blind), 1
            ),
            **served_metrics(blind_sessions, evidence),
            "any_evidence_incl_verify": served_metrics(
                blind_sessions + verify_sessions, evidence
            )["any_evidence"],
        },
        "control": control,
    }
    cs = current_and_stale(q) if q["question_type"] == "knowledge-update" and not is_abs else None
    if cs:
        current, stale = cs
        row["ku"] = {
            "current_session": current,
            "stale_session": stale,
            "naive_current": current in pool_sessions,
            "naive_stale": stale in pool_sessions,
            "naive_both": current in pool_sessions and stale in pool_sessions,
            "naive_stale_only": stale in pool_sessions and current not in pool_sessions,
            "pool_top1_is_stale": bool(pool_sessions) and pool_sessions[0] == stale,
            "decision_current_blind": current in blind_sessions,
            "decision_stale_blind": stale in blind_sessions,
            "decision_both_blind": current in blind_sessions and stale in blind_sessions,
            "decision_stale_only_blind": stale in blind_sessions
            and current not in blind_sessions,
            "decision_current_incl_verify": current in blind_sessions + verify_sessions,
            "decision_stale_incl_verify": stale in blind_sessions + verify_sessions,
        }
        intent, basis = classify_intent(q["question"])
        row["answer_aware"] = {
            "intent": intent,
            "basis": basis,
            "naive": answer_aware_metrics(pool_sessions, current=current, stale=stale, intent=intent),
            "decision_blind": answer_aware_metrics(blind_sessions, current=current, stale=stale, intent=intent),
            "decision_incl_verify": answer_aware_metrics(blind_sessions + verify_sessions, current=current, stale=stale, intent=intent),
            "answer_text_in_naive": _answer_text_present(q.get("answer", ""), [entry_text(r.entry) for r in pool]),
            "answer_text_in_decision_blind": _answer_text_present(q.get("answer", ""), [entry_text(r.entry) for r in blind]),
        }
    return row


def _rate(rows: list[dict], key_path: tuple[str, ...]) -> float | None:
    vals = []
    for r in rows:
        v = r
        for k in key_path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(v)
    return round(sum(vals) / len(vals), 4) if vals else None


def _mean(rows: list[dict], key_path: tuple[str, ...]) -> float | None:
    vals = []
    for r in rows:
        v = r
        for k in key_path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(v)
    return round(statistics.mean(vals), 2) if vals else None


def _discordant(rows: list[dict], a_path: tuple[str, ...], b_path: tuple[str, ...]) -> dict:
    def get(r, path):
        v = r
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        return v

    a_only = sum(1 for r in rows if get(r, a_path) and not get(r, b_path))
    b_only = sum(1 for r in rows if get(r, b_path) and not get(r, a_path))
    both = sum(1 for r in rows if get(r, a_path) and get(r, b_path))
    neither = sum(1 for r in rows if not get(r, a_path) and not get(r, b_path))
    return {"a_only": a_only, "b_only": b_only, "both": both, "neither": neither}


def _answer_aware_summary(ku: list[dict]) -> dict:
    rows = [r for r in ku if "answer_aware" in r]
    out: dict = {"n": len(rows),
                 "intent_mix": dict(Counter(r["answer_aware"]["intent"] for r in rows))}
    for arm in ("naive", "decision_blind", "decision_incl_verify"):
        out[arm] = {k: _rate(rows, ("answer_aware", arm, k))
                    for k in ("correct", "wrong", "both", "neither")}
    out["correct_discordant"] = _discordant(
        rows, ("answer_aware", "naive", "correct"),
        ("answer_aware", "decision_blind", "correct"))
    out["wrong_discordant"] = _discordant(
        rows, ("answer_aware", "naive", "wrong"),
        ("answer_aware", "decision_blind", "wrong"))
    out["answer_text_checkable_n"] = sum(
        1 for r in rows if r["answer_aware"]["answer_text_in_naive"] is not None)
    out["answer_text_in_naive_rate"] = _rate(rows, ("answer_aware", "answer_text_in_naive"))
    out["answer_text_in_decision_blind_rate"] = _rate(
        rows, ("answer_aware", "answer_text_in_decision_blind"))
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_intent[r["answer_aware"]["intent"]].append(r)
    out["by_intent"] = {
        intent: {"n": len(sub),
                 **{arm: {k: _rate(sub, ("answer_aware", arm, k))
                          for k in ("correct", "wrong", "both", "neither")}
                    for arm in ("naive", "decision_blind")}}
        for intent, sub in sorted(by_intent.items())}
    return out


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["question_type"] != "abstention"]
    abst = [r for r in rows if r["question_type"] == "abstention"]
    ku = [r for r in rows if "ku" in r]
    controls = [r["control"] for r in rows if r.get("control")]

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)

    summary: dict = {
        "n_questions": len(rows),
        "action_mix_all": dict(Counter(r["action"] for r in rows)),
        "pool_recall_at_5_answerable": _rate(answerable, ("naive", "any_evidence")),
        "answerable": {
            "n": len(answerable),
            "naive_any_evidence": _rate(answerable, ("naive", "any_evidence")),
            "decision_any_evidence_blind": _rate(answerable, ("decision", "any_evidence")),
            "decision_any_evidence_incl_verify": _rate(
                answerable, ("decision", "any_evidence_incl_verify")
            ),
            "naive_coverage": _rate(answerable, ("naive", "coverage")),
            "decision_coverage_blind": _rate(answerable, ("decision", "coverage")),
            "decision_none_rate": _rate(
                [{**r, "_x": r["action"] == "none"} for r in answerable], ("_x",)
            ),
            "decision_verify_rate": _rate(
                [{**r, "_x": r["action"] == "verify"} for r in answerable], ("_x",)
            ),
            "decision_replay_rate": _rate(
                [{**r, "_x": r["action"] == "replay"} for r in answerable], ("_x",)
            ),
            "naive_est_tokens_mean": _mean(answerable, ("naive", "est_tokens")),
            "decision_est_tokens_blind_mean": _mean(
                answerable, ("decision", "est_tokens_blind")
            ),
            "naive_entries_mean": _mean(answerable, ("naive", "entries_served")),
            "decision_entries_blind_mean": _mean(
                answerable, ("decision", "entries_served_blind")
            ),
            "evidence_discordant": _discordant(
                answerable, ("naive", "any_evidence"), ("decision", "any_evidence")
            ),
        },
        "knowledge_update": {
            "n": len(ku),
            **{
                k: _rate(ku, ("ku", k))
                for k in (
                    "naive_current", "naive_stale", "naive_both", "naive_stale_only",
                    "pool_top1_is_stale", "decision_current_blind",
                    "decision_stale_blind", "decision_both_blind",
                    "decision_stale_only_blind", "decision_current_incl_verify",
                    "decision_stale_incl_verify",
                )
            },
            "stale_discordant": _discordant(
                ku, ("ku", "naive_stale"), ("ku", "decision_stale_blind")
            ),
            "current_discordant": _discordant(
                ku, ("ku", "naive_current"), ("ku", "decision_current_blind")
            ),
            "action_mix": dict(Counter(r["action"] for r in ku)),
        },
        "answer_aware_ku": _answer_aware_summary(ku),
        "abstention": {
            "n": len(abst),
            "naive_entries_served_mean": _mean(abst, ("naive", "entries_served")),
            "decision_none_rate": _rate(
                [{**r, "_x": r["action"] == "none"} for r in abst], ("_x",)
            ),
            "decision_replay_rate": _rate(
                [{**r, "_x": r["action"] == "replay"} for r in abst], ("_x",)
            ),
            "action_mix": dict(Counter(r["action"] for r in abst)),
        },
        "negative_control": {
            "n": len(controls),
            "naive_entries_served_mean": _mean(controls, ("naive_entries_served",)),
            "decision_none_rate": _rate(
                [{**c, "_x": c["action"] == "none"} for c in controls], ("_x",)
            ),
            "decision_replay_rate": _rate(
                [{**c, "_x": c["action"] == "replay"} for c in controls], ("_x",)
            ),
            "action_mix": dict(Counter(c["action"] for c in controls)),
        },
        "per_type": {
            t: {
                "n": len(sub),
                "naive_any_evidence": _rate(sub, ("naive", "any_evidence")),
                "decision_any_evidence_blind": _rate(sub, ("decision", "any_evidence")),
                "naive_coverage": _rate(sub, ("naive", "coverage")),
                "decision_coverage_blind": _rate(sub, ("decision", "coverage")),
                "action_mix": dict(Counter(r["action"] for r in sub)),
            }
            for t, sub in sorted(by_type.items())
        },
    }
    return summary


def _run_job(job: tuple) -> dict:
    q, dated, control_query, semantic, auto_supersede, statement_jaccard, declared_gate = job
    return run_question(
        q, dated=dated, control_query=control_query, semantic=semantic,
        auto_supersede=auto_supersede, statement_jaccard=statement_jaccard, declared_gate=declared_gate,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="longmemeval_s_cleaned.json path")
    ap.add_argument("--undated", action="store_true", help="existing-harness ingestion")
    ap.add_argument(
        "--types",
        default=None,
        help="comma list of question types to run (abstention = _abs); default all",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel worker processes (row order preserved)")
    ap.add_argument("--semantic", action="store_true",
                    help="enable embeddings for both arms (same store)")
    ap.add_argument("--statement-jaccard", type=float, default=0.4,
                    help="ingestion restatement similarity bar")
    ap.add_argument("--no-declared-gate", action="store_true",
                    help="link restatements on similarity alone")
    ap.add_argument("--auto-supersede", action="store_true",
                    help="ingestion-time statement supersession (same store, "
                         "so the naive pool benefits too; disclosed)")
    args = ap.parse_args()

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    # Negative control: deterministic rotation over knowledge-update questions.
    ku_questions = [
        q["question"]
        for q in data
        if q["question_type"] == "knowledge-update"
        and not q["question_id"].endswith("_abs")
    ]
    control_for: dict[str, str] = {}
    ku_ids = [
        q["question_id"]
        for q in data
        if q["question_type"] == "knowledge-update"
        and not q["question_id"].endswith("_abs")
    ]
    for i, qid in enumerate(ku_ids):
        control_for[qid] = ku_questions[(i + 1) % len(ku_questions)]

    wanted = set(args.types.split(",")) if args.types else None
    selected = []
    for q in data:
        qtype = "abstention" if q["question_id"].endswith("_abs") else q["question_type"]
        if wanted is None or qtype in wanted:
            selected.append(q)

    jobs = [
        (q, not args.undated, control_for.get(q["question_id"]), args.semantic, args.auto_supersede, args.statement_jaccard, not args.no_declared_gate)
        for q in selected
    ]
    if args.jobs > 1:
        from multiprocessing import Pool

        with Pool(args.jobs) as pool:
            rows = []
            for i, row in enumerate(pool.imap(_run_job, jobs), 1):
                rows.append(row)
                if i % 25 == 0 or i == len(jobs):
                    print(f"[{i}/{len(jobs)}]", flush=True)
    else:
        rows = []
        for i, job in enumerate(jobs, 1):
            rows.append(_run_job(job))
            if i % 25 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]", flush=True)

    out = {
        "config": {
            "dated_ingestion": not args.undated,
            "top_k": TOP_K,
            "retrieval": (
                "semantic (enable_embeddings=True)"
                if args.semantic
                else "lexical (enable_embeddings=False)"
            ),
            "types": sorted(wanted) if wanted else "all",
            "auto_supersede": args.auto_supersede,
            "statement_jaccard": args.statement_jaccard,
        },
        "summary": summarise(rows),
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))
    print(f"Full results: {args.out}")


if __name__ == "__main__":
    main()
