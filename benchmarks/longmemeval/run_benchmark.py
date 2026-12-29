"""One-command reproducible LongMemEval_S benchmark for agent-memory-sdk.

    python benchmarks/longmemeval/run_benchmark.py            # lexical, full 500
    python benchmarks/longmemeval/run_benchmark.py --quick    # ~25q smoke
    python benchmarks/longmemeval/run_benchmark.py --semantic # 138q subset
    python benchmarks/longmemeval/run_benchmark.py --semantic --full
    python benchmarks/longmemeval/run_benchmark.py --with-perf  # + 10k-sample tail perf

What it does, in order:
  1. Downloads the pinned dataset (xiaowu0162/longmemeval-cleaned, MIT,
     fixed HF revision) into a cache directory outside the repo and
     verifies its SHA-256. The dataset is never vendored; a hash
     mismatch aborts the run. --data points at an existing copy
     (still hash-verified).
  2. Runs the paired naive-RAG vs decision-layer comparison
     (compare_naive_rag.py, the pre-registered harness) with the
     headline configuration: dated ingestion, auto-supersede on,
     declared-change gate on, top_k=5 both arms. Selection is
     deterministic (dataset order, no randomness anywhere).
  3. Writes results.json (schema_version recorded, environment +
     dataset pin + full config embedded), generates plots (SVG
     always, PNG when matplotlib is installed), and optionally runs
     perf.py measurements into perf.json in the same output directory.

Semantic mode batch-embeds all documents up front and injects a
cache embedder (see perf.py docstring for why, and how embedding cost
is accounted); retrieval, decision and scoring are the harness's own.
It needs the semantic extra: pip install 'agent-memory-sdk[semantic]'.

Methodology, metric definitions and limits: README-benchmark.md and
the compare_naive_rag.py docstring (pre-registered design).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))

import compare_naive_rag as harness  # noqa: E402
from bench_common import (  # noqa: E402
    HEADLINE_CONFIG,
    SCHEMA_VERSION,
    capture_environment,
    control_questions,
    ensure_dataset,
    load_dataset,
    select_questions,
    write_json,
)
from plots import format_tradeoff_table, generate_plots, tradeoff_rows  # noqa: E402
from run_retrieval import _close_store, pair_turns  # noqa: E402

from agent_memory import IngestionConfig, Memory  # noqa: E402
from agent_memory.clock import ManualClock  # noqa: E402


def run_question_with_embedder(q: dict, *, control_query: str | None,
                               semantic: bool, embedder,
                               dated: bool = True, auto_supersede: bool = True,
                               statement_jaccard: float = 0.4,
                               declared_gate: bool = True) -> dict:
    """harness.run_question with an injected embedder.

    Identical ingestion, arms and scoring (all helpers imported from
    compare_naive_rag); the only difference is Memory(embedder=...)
    so semantic documents can be batch-embedded up front. With
    semantic=False/embedder=None it reproduces harness.run_question
    exactly -- a unit test pins that equivalence.
    """
    is_abs = q["question_id"].endswith("_abs")
    evidence = set() if is_abs else set(q["answer_session_ids"])
    clock = ManualClock(harness.parse_date(q["question_date"])) if dated else None
    with tempfile.TemporaryDirectory() as tmp:
        memory = Memory(
            persist_dir=tmp, enable_embeddings=semantic, embedder=embedder,
            clock=clock, auto_supersede=auto_supersede,
            ingestion_config=IngestionConfig(
                statement_jaccard=statement_jaccard,
                require_declared_change=declared_gate,
            ),
        )
        try:
            if semantic and not memory.store.semantic_search_enabled:
                raise RuntimeError("semantic search not enabled in store")
            for sid, session, sdate in zip(
                q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]
            ):
                for user_text, assistant_text in pair_turns(session):
                    memory.remember(
                        user_text, assistant_text,
                        metadata={"session_id": sid},
                        valid_from=harness.parse_date(sdate) if dated else None,
                    )
            pool = memory.retriever.retrieve(q["question"], top_k=harness.TOP_K)
            decision = memory.resolve(q["question"], top_k=harness.TOP_K)
            control = None
            if control_query:
                c_pool = memory.retriever.retrieve(control_query, top_k=harness.TOP_K)
                c_decision = memory.resolve(control_query, top_k=harness.TOP_K)
                control = {
                    "naive_entries_served": len(c_pool),
                    "action": c_decision.action.value,
                    "blind_entries_served": (
                        len(c_decision.context)
                        if c_decision.action.value in ("replay", "restore") else 0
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
            "est_tokens": round(
                sum(harness.est_tokens(harness.entry_text(r.entry)) for r in pool), 1),
            **harness.served_metrics(pool_sessions, evidence),
        },
        "decision": {
            "entries_served_blind": len(blind),
            "entries_flagged_verify": len(verify_ctx),
            "est_tokens_blind": round(
                sum(harness.est_tokens(harness.entry_text(r.entry)) for r in blind), 1),
            **harness.served_metrics(blind_sessions, evidence),
            "any_evidence_incl_verify": harness.served_metrics(
                blind_sessions + verify_sessions, evidence)["any_evidence"],
        },
        "control": control,
    }
    cs = (harness.current_and_stale(q)
          if q["question_type"] == "knowledge-update" and not is_abs else None)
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
            "decision_stale_only_blind": (
                stale in blind_sessions and current not in blind_sessions),
            "decision_current_incl_verify": current in blind_sessions + verify_sessions,
            "decision_stale_incl_verify": stale in blind_sessions + verify_sessions,
        }
        intent, basis = harness.classify_intent(q["question"])
        row["answer_aware"] = {
            "intent": intent,
            "basis": basis,
            "naive": harness.answer_aware_metrics(
                pool_sessions, current=current, stale=stale, intent=intent),
            "decision_blind": harness.answer_aware_metrics(
                blind_sessions, current=current, stale=stale, intent=intent),
            "decision_incl_verify": harness.answer_aware_metrics(
                blind_sessions + verify_sessions, current=current, stale=stale,
                intent=intent),
            "answer_text_in_naive": harness._answer_text_present(
                q.get("answer", ""), [harness.entry_text(r.entry) for r in pool]),
            "answer_text_in_decision_blind": harness._answer_text_present(
                q.get("answer", ""), [harness.entry_text(r.entry) for r in blind]),
        }
    return row


def run_accuracy(data: list[dict], selected: list[dict], *, semantic: bool,
                 jobs: int, dated: bool, auto_supersede: bool,
                 statement_jaccard: float, declared_gate: bool,
                 embed_cache: Path | None = None) -> tuple[list[dict], dict]:
    """Run the paired comparison; returns (rows, run_info)."""
    controls = control_questions(data)
    info: dict = {}
    t0 = time.perf_counter()
    if semantic:
        from perf import prefill_embeddings

        extra = [controls[q["question_id"]] for q in selected
                 if q["question_id"] in controls]
        embedder, embedding_info = prefill_embeddings(
            selected, cache_path=embed_cache, extra_texts=extra)
        info["embedding"] = embedding_info
        rows = []
        for i, q in enumerate(selected, 1):
            rows.append(run_question_with_embedder(
                q, control_query=controls.get(q["question_id"]),
                semantic=True, embedder=embedder, dated=dated,
                auto_supersede=auto_supersede,
                statement_jaccard=statement_jaccard, declared_gate=declared_gate,
            ))
            if i % 10 == 0 or i == len(selected):
                print(f"[{i}/{len(selected)}]", flush=True)
        info["embedder_cache_misses"] = embedder.misses
    else:
        jobs_list = [
            (q, dated, controls.get(q["question_id"]), False,
             auto_supersede, statement_jaccard, declared_gate)
            for q in selected
        ]
        if jobs > 1:
            from multiprocessing import Pool

            with Pool(jobs) as pool:
                rows = []
                for i, row in enumerate(pool.imap(harness._run_job, jobs_list), 1):
                    rows.append(row)
                    if i % 25 == 0 or i == len(jobs_list):
                        print(f"[{i}/{len(jobs_list)}]", flush=True)
        else:
            rows = []
            for i, job in enumerate(jobs_list, 1):
                rows.append(harness._run_job(job))
                if i % 25 == 0 or i == len(jobs_list):
                    print(f"[{i}/{len(jobs_list)}]", flush=True)
    info["accuracy_wall_s"] = round(time.perf_counter() - t0, 3)
    return rows, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semantic", action="store_true",
                    help="semantic retrieval (138q subset unless --full/--quick)")
    ap.add_argument("--full", action="store_true",
                    help="all 500 questions (default for lexical)")
    ap.add_argument("--quick", nargs="?", const=25, type=int, default=None,
                    metavar="N", help="stratified smoke subset (default N=25)")
    ap.add_argument("--types", default=None,
                    help="comma list of question types to run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=None,
                    help="lexical worker processes (default min(4, cores); "
                         "semantic is serial, shared embedding cache)")
    ap.add_argument("--data", default=None, help="existing dataset copy (hash-verified)")
    ap.add_argument("--cache-dir", default=None, help="dataset cache directory")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="run on a dataset whose hash differs from the pin "
                         "(recorded in results)")
    ap.add_argument("--no-download", action="store_true",
                    help="fail instead of downloading the pinned dataset")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default results/run-<utc>-<mode>)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--with-perf", action="store_true",
                    help="also run perf measurements into perf.json")
    ap.add_argument("--perf-per-type", type=int, default=None)
    ap.add_argument("--perf-tail-samples", type=int, default=10000, metavar="N",
                    help="warm-uncached samples per perf arm (default "
                         "10000 so p99/p99.9 are meaningful; p99.99 is "
                         "near-max until ~100000; 0 = small 10-rep perf)")
    ap.add_argument("--embed-cache", default=None,
                    help="optional .npz embedding cache (semantic only)")
    ap.add_argument("--undated", action="store_true",
                    help="sensitivity: ingest without session timestamps")
    ap.add_argument("--no-auto-supersede", action="store_true")
    ap.add_argument("--statement-jaccard", type=float,
                    default=HEADLINE_CONFIG["statement_jaccard"])
    ap.add_argument("--no-declared-gate", action="store_true")
    args = ap.parse_args()

    path, dataset_info = ensure_dataset(
        args.data, args.cache_dir, allow_unpinned=args.allow_unpinned,
        download=not args.no_download,
    )
    data = load_dataset(path)
    mode = "quick" if args.quick else (
        "full" if args.full or not args.semantic else "semantic")
    types = set(args.types.split(",")) if args.types else None
    selected, selection_desc = select_questions(
        data, mode, quick_n=args.quick or 25, types=types, limit=args.limit)
    jobs = 1 if args.semantic else (
        args.jobs if args.jobs is not None else min(4, os.cpu_count() or 1))
    config = {
        "retrieval": "semantic" if args.semantic else "lexical",
        "embedding_model": (
            "BAAI/bge-small-en-v1.5 via fastembed, batch-prefilled cache "
            "embedder injected" if args.semantic else None),
        "selection_mode": mode,
        "selection": selection_desc,
        "types": sorted(types) if types else "all",
        "n_questions": len(selected),
        "question_ids": [q["question_id"] for q in selected],
        "jobs": jobs,
        "dated_ingestion": not args.undated,
        "top_k": HEADLINE_CONFIG["top_k"],
        "auto_supersede": not args.no_auto_supersede,
        "statement_jaccard": args.statement_jaccard,
        "declared_gate": not args.no_declared_gate,
        "randomness": "none (deterministic selection and rotation control)",
    }
    print(f"{config['retrieval']} run: {len(selected)} questions "
          f"({selection_desc}), jobs={jobs}")
    rows, run_info = run_accuracy(
        data, selected, semantic=args.semantic, jobs=jobs,
        dated=config["dated_ingestion"],
        auto_supersede=config["auto_supersede"],
        statement_jaccard=config["statement_jaccard"],
        declared_gate=config["declared_gate"],
        embed_cache=Path(args.embed_cache) if args.embed_cache else None,
    )
    summary = harness.summarise(rows)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(__file__).parent / "results"
        / f"run-{stamp}-{config['retrieval']}-{mode}")
    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": "longmemeval_accuracy",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": capture_environment(),
        "dataset": dataset_info,
        "config": config,
        "run_info": run_info,
        "summary": summary,
        "rows": rows,
    }

    perf_result = None
    if args.with_perf:
        from perf import run_perf

        perf_result = run_perf(
            data, semantic=args.semantic,
            per_type=args.perf_per_type or (1 if args.semantic else 4),
            tail_samples=args.perf_tail_samples or None,
            embed_cache=Path(args.embed_cache) if args.embed_cache else None,
            dataset_info=dataset_info,
        )
        write_json(out_dir / "perf.json", perf_result)
        result["perf_file"] = "perf.json"

    if not args.no_plots:
        outcome = generate_plots(
            [result], [perf_result] if perf_result else [], out_dir / "plots")
        result["plots"] = {
            "svg": [Path(p).name for p in outcome["svg"]],
            "png": [Path(p).name for p in outcome["png"]],
            "png_note": outcome["png_note"],
        }
    write_json(out_dir / "results.json", result)

    aa = summary["answer_aware_ku"]
    print(f"\nresults: {out_dir / 'results.json'}")
    print(f"answer-aware KU (n={aa['n']}): naive correct "
          f"{aa['naive']['correct']:.1%} wrong {aa['naive']['wrong']:.1%}; "
          f"decision correct {aa['decision_blind']['correct']:.1%} "
          f"wrong {aa['decision_blind']['wrong']:.1%}")
    print(format_tradeoff_table(tradeoff_rows([result])))


if __name__ == "__main__":
    main()
