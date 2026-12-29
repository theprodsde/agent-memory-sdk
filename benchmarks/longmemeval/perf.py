"""Performance measurements for the LongMemEval benchmark package.

What is measured, per question store (fresh store, dated ingestion,
headline config -- see bench_common.HEADLINE_CONFIG):

  Arms (same store, same top_k=5):
    decision          -- memory.resolve(question, top_k=5): retrieval +
                         decision layer, the shipped serving path.
    naive_retrieval   -- memory.retriever.retrieve(question, top_k=5):
                         retrieval only, what naive RAG injection pays.
    no_memory         -- resolve/retrieve against an empty store: the
                         floor cost of the call itself, zero context.

  Cache states (the retriever has an in-process LRU query cache):
    cold          -- first call on a freshly ingested store, query
                     cache invalidated before each arm.
    warm_uncached -- repetitions with invalidate_cache() before each
                     call: real retrieval+decision cost, warm OS/SQLite.
    warm_cached   -- repetitions without invalidation: identical-query
                     serving, retrieval served from the LRU cache.

  Plus: ingestion latency per remember() and throughput
  (entries/s, chars/s), store disk size (bytes and bytes/entry),
  process RSS (baseline / peak / added) and CPU time + utilisation
  per phase and per query. Stdlib only (time, resource, /proc).

Semantic mode: documents are embedded in batches up front and injected
through a cache embedder (Memory(embedder=...) is the documented
injection point), because the store otherwise embeds one text per
remember() call. Embedding cost is therefore reported separately --
model load, batched document throughput, single-query embedding
latency -- and store/decision timings use cached vectors. End-to-end
semantic resolve on a fresh query is approximately
query-embedding latency + warm_uncached decision latency; both parts
are in the output, never silently merged or dropped.

Tail percentiles p99/p99.9/p99.99/max are reported by default with
sample counts, exceedance counts and reliability flags. Use
--tail-samples 10000 for >=10,000 warm-uncached samples per arm:
p99 (~100 exceedances) and p99.9 (~10) are then meaningful, while
p99.99 (~1 exceedance) remains a near-max estimate, flagged as such;
a reliable p99.99 needs ~100,000 samples.

Usage:
    python benchmarks/longmemeval/perf.py                 # lexical, 28q
    python benchmarks/longmemeval/perf.py --semantic      # semantic, 7q
    python benchmarks/longmemeval/perf.py --tail-samples 10000  # tail run
    python benchmarks/longmemeval/perf.py --per-type 2 --reps 5 --out /tmp/perf.json
"""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).parent))

from bench_common import (  # noqa: E402
    HEADLINE_CONFIG,
    SCHEMA_VERSION,
    capture_environment,
    ensure_dataset,
    latency_stats,
    load_dataset,
    question_type,
    write_json,
)
from compare_naive_rag import parse_date  # noqa: E402
from run_retrieval import _close_store, pair_turns  # noqa: E402

from agent_memory import IngestionConfig, Memory  # noqa: E402
from agent_memory.clock import ManualClock  # noqa: E402

TOP_K = HEADLINE_CONFIG["top_k"]


# --- resource probes (stdlib only) ------------------------------------------


def current_rss_mb() -> float | None:
    """Current resident set size in MiB (Linux /proc; else peak RSS)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 2)
    except (OSError, ValueError, IndexError):
        pass
    return peak_rss_mb()


def peak_rss_mb() -> float | None:
    """Peak RSS in MiB via getrusage (KiB on Linux, bytes on macOS)."""
    try:
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, OSError, ValueError):
        return None
    if sys.platform == "darwin":
        return round(raw / (1024 * 1024), 2)
    return round(raw / 1024, 2)


def dir_size_bytes(path: Path) -> int:
    return sum(
        f.stat().st_size for f in path.rglob("*") if f.is_file()
    )


# --- semantic embedding cache ------------------------------------------------


def search_document(user_text: str, assistant_text: str) -> str:
    """The text the SQLite store embeds for a turn-pair entry
    (sqlite_store._search_document: query + content + tags; tags empty)."""
    return f"{user_text}\n{assistant_text}\n"


def collect_embed_texts(questions: list[dict]) -> list[str]:
    texts: dict[str, None] = {}
    for q in questions:
        texts[q["question"]] = None
        for session in q["haystack_sessions"]:
            for user_text, assistant_text in pair_turns(session):
                texts[search_document(user_text, assistant_text)] = None
    texts["dimension probe"] = None
    return list(texts)


class CachedEmbedder:
    """Exact-text vector cache in front of a real embedder.

    Prefilled in batches before ingestion; a miss falls back to the
    real embedder (counted, so a silent semantic change in what the
    store embeds shows up in the report instead of corrupting it).
    """

    def __init__(self, real_embedder, vectors: dict[str, list[float]]):
        self._real = real_embedder
        self._vectors = vectors
        self.misses = 0

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = self._vectors.get(text)
            if vec is None:
                self.misses += 1
                vec = self._real([text])[0]
                self._vectors[text] = vec
            out.append(vec)
        return out


def load_embed_cache(path: Path | None) -> dict[str, list[float]]:
    """Load an .npz vector cache keyed by sha256(text), if present."""
    if path is None or not path.exists():
        return {}
    import numpy as np

    with np.load(path) as archive:
        return {key: archive[key].tolist() for key in archive.files}


def save_embed_cache(path: Path, vectors_by_hash: dict[str, list[float]]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **{k: np.asarray(v, dtype=np.float32) for k, v in vectors_by_hash.items()},
    )


def prefill_embeddings(
    questions: list[dict],
    *,
    cache_path: Path | None = None,
    batch_size: int = 64,
    sample_texts: int = 32,
    extra_texts: list[str] | None = None,
) -> tuple[CachedEmbedder, dict]:
    """Batch-embed every text the run will need; measure embedding cost."""
    from agent_memory.embeddings import get_default_embedder

    t0 = time.perf_counter()
    real = get_default_embedder()
    load_s = time.perf_counter() - t0
    if real is None:
        raise RuntimeError(
            "semantic mode needs the embedding extra: "
            "pip install 'agent-memory-sdk[semantic]' (fastembed + sqlite-vec)"
        )
    texts = collect_embed_texts(questions)
    for text in extra_texts or []:
        if text not in texts:
            texts.append(text)
    by_hash = load_embed_cache(cache_path)
    vectors: dict[str, list[float]] = {}
    missing = []
    for text in texts:
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in by_hash:
            vectors[text] = by_hash[key]
        else:
            missing.append(text)
    cache_hits = len(vectors)

    # Raw embedding throughput on a fixed sample, measured even when the
    # cache covers everything, so the machine number is always present.
    sample = texts[:sample_texts]
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    if sample:
        real(sample)
    sample_wall = time.perf_counter() - t0
    sample_cpu = time.process_time() - cpu0

    t0 = time.perf_counter()
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        for text, vec in zip(batch, real(batch)):
            vectors[text] = vec
            by_hash[hashlib.sha256(text.encode()).hexdigest()] = vec
    embed_wall = time.perf_counter() - t0
    if cache_path is not None and missing:
        save_embed_cache(cache_path, by_hash)

    # Single-query embedding latency (what a fresh semantic query pays).
    query_samples_ms = []
    for q in questions:
        t0 = time.perf_counter()
        real([q["question"]])
        query_samples_ms.append((time.perf_counter() - t0) * 1000)

    info = {
        "model": "BAAI/bge-small-en-v1.5 via fastembed (SDK default embedder)",
        "model_load_s": round(load_s, 3),
        "texts_needed": len(texts),
        "cache_hits": cache_hits,
        "texts_embedded": len(missing),
        "batch_size": batch_size,
        "prefill_embed_wall_s": round(embed_wall, 3),
        "sample_throughput": {
            "texts": len(sample),
            "wall_s": round(sample_wall, 3),
            "texts_per_s": round(len(sample) / sample_wall, 2) if sample_wall else None,
            "cpu_utilisation": round(sample_cpu / sample_wall, 3) if sample_wall else None,
        },
        "single_query_embedding": latency_stats(query_samples_ms),
    }
    return CachedEmbedder(real, vectors), info


# --- per-question measurement -------------------------------------------------


def _timed(fn) -> tuple[float, float]:
    """(wall_ms, cpu_ms) for one call."""
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000, (time.process_time() - cpu0) * 1000


def _measure_arm(memory: Memory, question: str, arm: str, reps: int,
                 cached_reps: int) -> dict:
    def call():
        if arm == "decision":
            return memory.resolve(question, top_k=TOP_K)
        return memory.retriever.retrieve(question, top_k=TOP_K)

    memory.retriever.invalidate_cache()
    cold_wall, cold_cpu = _timed(call)
    warm, warm_cpu = [], []
    for _ in range(reps):
        memory.retriever.invalidate_cache()
        wall, cpu = _timed(call)
        warm.append(wall)
        warm_cpu.append(cpu)
    cached = []
    for _ in range(cached_reps):
        wall, _cpu = _timed(call)
        cached.append(wall)
    return {
        "cold_ms": round(cold_wall, 3),
        "cold_cpu_ms": round(cold_cpu, 3),
        "warm_uncached": latency_stats(warm),
        "warm_uncached_cpu_ms": latency_stats(warm_cpu),
        "warm_uncached_cpu_ms_mean": round(statistics.mean(warm_cpu), 3) if warm_cpu else None,
        "warm_uncached_cpu_utilisation": (
            round(sum(warm_cpu) / sum(warm), 3) if warm and sum(warm) else None
        ),
        "warm_cached": latency_stats(cached),
        "_warm_samples_ms": warm,
        "_warm_cpu_samples_ms": warm_cpu,
        "_cached_samples_ms": cached,
    }


def measure_question(q: dict, *, semantic: bool, embedder, reps: int,
                     cached_reps: int) -> dict:
    clock = ManualClock(parse_date(q["question_date"]))
    ingest_samples_ms: list[float] = []
    n_entries = 0
    n_chars = 0
    with tempfile.TemporaryDirectory() as tmp:
        memory = Memory(
            persist_dir=tmp,
            enable_embeddings=semantic,
            embedder=embedder,
            clock=clock,
            auto_supersede=HEADLINE_CONFIG["auto_supersede"],
            ingestion_config=IngestionConfig(
                statement_jaccard=HEADLINE_CONFIG["statement_jaccard"],
                require_declared_change=HEADLINE_CONFIG["declared_gate"],
            ),
        )
        try:
            if semantic and not memory.store.semantic_search_enabled:
                raise RuntimeError("semantic search not enabled in store")
            cpu0 = time.process_time()
            t0 = time.perf_counter()
            for sid, session, sdate in zip(
                q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]
            ):
                for user_text, assistant_text in pair_turns(session):
                    wall, _cpu = _timed(
                        lambda u=user_text, a=assistant_text, s=sid, d=sdate:
                        memory.remember(
                            u, a, metadata={"session_id": s},
                            valid_from=parse_date(d),
                        )
                    )
                    ingest_samples_ms.append(wall)
                    n_entries += 1
                    n_chars += len(user_text) + len(assistant_text)
            ingest_wall = time.perf_counter() - t0
            ingest_cpu = time.process_time() - cpu0
            arms = {
                arm: _measure_arm(memory, q["question"], arm, reps, cached_reps)
                for arm in ("naive_retrieval", "decision")
            }
            rss_after_mb = current_rss_mb()
        finally:
            _close_store(memory)
        disk_bytes = dir_size_bytes(Path(tmp))

    # No-memory floor: same question against an empty store.
    with tempfile.TemporaryDirectory() as tmp:
        empty = Memory(
            persist_dir=tmp, enable_embeddings=semantic, embedder=embedder,
            clock=ManualClock(parse_date(q["question_date"])),
        )
        try:
            no_memory = {
                arm: _measure_arm(empty, q["question"], arm, reps, cached_reps)
                for arm in ("naive_retrieval", "decision")
            }
        finally:
            _close_store(empty)

    return {
        "question_id": q["question_id"],
        "question_type": question_type(q),
        "entries_ingested": n_entries,
        "chars_ingested": n_chars,
        "ingestion": {
            "wall_s": round(ingest_wall, 3),
            "cpu_s": round(ingest_cpu, 3),
            "cpu_utilisation": round(ingest_cpu / ingest_wall, 3) if ingest_wall else None,
            "entries_per_s": round(n_entries / ingest_wall, 2) if ingest_wall else None,
            "chars_per_s": round(n_chars / ingest_wall, 1) if ingest_wall else None,
            "per_entry": latency_stats(ingest_samples_ms),
        },
        "store_disk_bytes": disk_bytes,
        "store_disk_mb": round(disk_bytes / 1e6, 3),
        "store_bytes_per_entry": round(disk_bytes / n_entries, 1) if n_entries else None,
        "rss_after_ingest_mb": rss_after_mb,
        "arms": arms,
        "no_memory": no_memory,
        "_ingest_samples_ms": ingest_samples_ms,
    }


def select_perf_questions(data: list[dict], per_type: int) -> list[dict]:
    """Evenly spaced per-type sample in dataset order (deterministic)."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in data:
        by_type[question_type(q)].append(q)
    selected = []
    for t in sorted(by_type):
        group = by_type[t]
        take = min(per_type, len(group))
        idx = sorted({(i * len(group)) // take for i in range(take)})
        selected.extend(group[i] for i in idx)
    order = {q["question_id"]: i for i, q in enumerate(data)}
    return sorted(selected, key=lambda q: order[q["question_id"]])


def _pool(rows: list[dict], getter) -> list[float]:
    samples: list[float] = []
    for row in rows:
        samples.extend(getter(row))
    return samples


def summarise_perf(rows: list[dict]) -> dict:
    summary: dict = {"n_questions": len(rows)}
    for section in ("arms", "no_memory"):
        summary[section] = {}
        for arm in ("naive_retrieval", "decision"):
            warm = _pool(rows, lambda r, s=section, a=arm: r[s][a]["_warm_samples_ms"])
            cached = _pool(rows, lambda r, s=section, a=arm: r[s][a]["_cached_samples_ms"])
            cold = [r[section][arm]["cold_ms"] for r in rows]
            cpu_means = [
                r[section][arm]["warm_uncached_cpu_ms_mean"] for r in rows
                if r[section][arm]["warm_uncached_cpu_ms_mean"] is not None
            ]
            utils = [
                r[section][arm]["warm_uncached_cpu_utilisation"] for r in rows
                if r[section][arm]["warm_uncached_cpu_utilisation"] is not None
            ]
            warm_cpu = _pool(
                rows, lambda r, s=section, a=arm: r[s][a]["_warm_cpu_samples_ms"])
            summary[section][arm] = {
                "cold": latency_stats(cold),
                "warm_uncached": latency_stats(warm),
                "warm_uncached_cpu_ms": latency_stats(warm_cpu),
                "warm_cached": latency_stats(cached),
                "warm_uncached_cpu_ms_per_query_mean": (
                    round(statistics.mean(cpu_means), 3) if cpu_means else None
                ),
                "warm_uncached_cpu_utilisation_mean": (
                    round(statistics.mean(utils), 3) if utils else None
                ),
            }
    # Decision-layer increment over retrieval-only, paired per question
    # on warm-uncached medians (resolve re-runs retrieval internally).
    increments = [
        r["arms"]["decision"]["warm_uncached"]["p50_ms"]
        - r["arms"]["naive_retrieval"]["warm_uncached"]["p50_ms"]
        for r in rows
    ]
    summary["decision_increment_over_retrieval_ms"] = latency_stats(increments)
    # Difference of pooled percentiles (not a percentile of paired
    # differences): how much tail the decision layer adds at each level.
    dec = summary["arms"]["decision"]["warm_uncached"]
    nai = summary["arms"]["naive_retrieval"]["warm_uncached"]
    summary["decision_tail_increment_over_naive_ms"] = {
        f"{k}_ms": round(dec[f"{k}_ms"] - nai[f"{k}_ms"], 3)
        for k in ("p50", "p95", "p99", "p999", "p9999", "max")
    }
    ingest = _pool(rows, lambda r: r["_ingest_samples_ms"])
    total_entries = sum(r["entries_ingested"] for r in rows)
    total_wall = sum(r["ingestion"]["wall_s"] for r in rows)
    total_chars = sum(r["chars_ingested"] for r in rows)
    summary["ingestion"] = {
        "total_entries": total_entries,
        "total_chars": total_chars,
        "total_wall_s": round(total_wall, 3),
        "entries_per_s": round(total_entries / total_wall, 2) if total_wall else None,
        "chars_per_s": round(total_chars / total_wall, 1) if total_wall else None,
        "per_entry": latency_stats(ingest),
        "per_question_wall_s": latency_stats(
            [r["ingestion"]["wall_s"] * 1000 for r in rows]
        ),
    }
    def dist(values: list[float]) -> dict:
        """Distribution stats with unit-neutral keys (not milliseconds)."""
        stats = latency_stats(values)
        return {
            k.replace("_ms", ""): v for k, v in stats.items()
            if k.endswith("_ms") or k == "n"
        }

    summary["store_disk"] = {
        "per_store_mb": dist([r["store_disk_mb"] for r in rows]),
        "bytes_per_entry": dist(
            [r["store_bytes_per_entry"] for r in rows if r["store_bytes_per_entry"]]
        ),
    }
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    summary["decision_warm_uncached_p50_by_type"] = {
        t: {
            "n_questions": len(sub),
            "p50_ms": latency_stats(
                _pool(sub, lambda r: r["arms"]["decision"]["_warm_samples_ms"])
            )["p50_ms"],
        }
        for t, sub in sorted(by_type.items())
    }
    return summary


def run_perf(
    data: list[dict],
    *,
    semantic: bool = False,
    per_type: int = 4,
    reps: int = 10,
    cached_reps: int = 10,
    tail_samples: int | None = None,
    embed_cache: Path | None = None,
    dataset_info: dict | None = None,
) -> dict:
    questions = select_perf_questions(data, per_type)
    if tail_samples:
        # Warm-uncached is the primary tail measurement; cached reps
        # stay small so a 10k tail run spends its time on the tail.
        reps = max(reps, math.ceil(tail_samples / len(questions)))
        cached_reps = min(cached_reps, 10)
    rss_baseline = current_rss_mb()
    embedder, embedding_info = None, None
    if semantic:
        embedder, embedding_info = prefill_embeddings(
            questions, cache_path=embed_cache
        )
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    rows = []
    for i, q in enumerate(questions, 1):
        rows.append(
            measure_question(
                q, semantic=semantic, embedder=embedder,
                reps=reps, cached_reps=cached_reps,
            )
        )
        print(f"[perf {i}/{len(questions)}] {q['question_id']} "
              f"({question_type(q)})", flush=True)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - cpu0
    rss_peak = peak_rss_mb()
    summary = summarise_perf(rows)
    for row in rows:  # strip raw sample pools from the written artifact
        row.pop("_ingest_samples_ms", None)
        for section in ("arms", "no_memory"):
            for arm in row[section].values():
                arm.pop("_warm_samples_ms", None)
                arm.pop("_warm_cpu_samples_ms", None)
                arm.pop("_cached_samples_ms", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "longmemeval_perf",
        "environment": capture_environment(),
        "dataset": dataset_info,
        "config": {
            **HEADLINE_CONFIG,
            "retrieval": "semantic" if semantic else "lexical",
            "per_type": per_type,
            "warm_uncached_reps_per_question": reps,
            "warm_cached_reps_per_question": cached_reps,
            "tail_samples_target_per_arm": tail_samples,
            "warm_uncached_samples_per_arm": reps * len(questions),
            "selection": "evenly spaced per question type in dataset order",
            "question_ids": [q["question_id"] for q in questions],
        },
        "methodology": {
            "cold": "first call on freshly ingested store, query cache "
                    "invalidated before each arm",
            "warm_uncached": "invalidate_cache() before every repetition",
            "warm_cached": "identical-query repetitions, LRU query cache live",
            "semantic_embedding": (
                "documents batch-embedded up front, injected via cache "
                "embedder; embedding cost reported separately"
                if semantic else None
            ),
            "embedder_cache_misses": embedder.misses if embedder else None,
        },
        "embedding": embedding_info,
        "resources": {
            "wall_s": round(wall, 3),
            "cpu_s": round(cpu, 3),
            "cpu_utilisation": round(cpu / wall, 3) if wall else None,
            "rss_baseline_mb": rss_baseline,
            "rss_peak_mb": rss_peak,
            "rss_added_mb": (
                round(rss_peak - rss_baseline, 2)
                if rss_peak is not None and rss_baseline is not None else None
            ),
        },
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="dataset path (default: pinned cache)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--allow-unpinned", action="store_true")
    ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--per-type", type=int, default=None,
                    help="questions per type (default 4 lexical, 1 semantic)")
    ap.add_argument("--reps", type=int, default=10, help="warm-uncached reps/question")
    ap.add_argument("--cached-reps", type=int, default=10)
    ap.add_argument("--tail-samples", type=int, default=None, metavar="N",
                    help="target >=N warm-uncached samples per arm "
                         "(10000 for p99/p99.9; p99.99 stays near-max "
                         "until ~100000). Overrides --reps upward.")
    ap.add_argument("--embed-cache", default=None,
                    help="optional .npz embedding cache (semantic only)")
    ap.add_argument("--out", default=None, help="results JSON path")
    args = ap.parse_args()

    path, info = ensure_dataset(
        args.data, args.cache_dir, allow_unpinned=args.allow_unpinned
    )
    data = load_dataset(path)
    per_type = args.per_type or (1 if args.semantic else 4)
    result = run_perf(
        data, semantic=args.semantic, per_type=per_type, reps=args.reps,
        cached_reps=args.cached_reps, tail_samples=args.tail_samples,
        embed_cache=Path(args.embed_cache) if args.embed_cache else None,
        dataset_info=info,
    )
    out = Path(args.out) if args.out else (
        Path(__file__).parent / "results"
        / f"perf-{'semantic' if args.semantic else 'lexical'}.json"
    )
    write_json(out, result)
    print(f"perf results: {out}")
    print(_format_summary(result))


def _format_summary(result: dict) -> str:
    s = result["summary"]
    lines = [
        f"n={s['n_questions']} questions, "
        f"{result['config']['retrieval']}, "
        f"reps={result['config']['warm_uncached_reps_per_question']}",
        f"{'arm':<28}{'n':>7}{'warm p50':>10}{'warm p95':>10}"
        f"{'warm p99':>10}{'p99.9':>10}{'p99.99':>10}{'max':>10}"
        f"{'cpu p99':>10}",
    ]
    for section, label in (("arms", ""), ("no_memory", "no-memory ")):
        for arm in ("naive_retrieval", "decision"):
            a = s[section][arm]
            w = a["warm_uncached"]
            lines.append(
                f"{label + arm:<28}{w['n']:>7}{w['p50_ms']:>10.2f}"
                f"{w['p95_ms']:>10.2f}{w['p99_ms']:>10.2f}"
                f"{w['p999_ms']:>10.2f}{w['p9999_ms']:>10.2f}"
                f"{w['max_ms']:>10.2f}"
                f"{a['warm_uncached_cpu_ms']['p99_ms']:>10.2f}  (ms)"
                + ("" if w["p9999_reliable"]
                   else "  [p99.99 near-max: n<100000]")
            )
    ing = s["ingestion"]
    lines.append(
        f"ingestion: {ing['entries_per_s']} entries/s, "
        f"{ing['chars_per_s']} chars/s, per-entry p50 "
        f"{ing['per_entry']['p50_ms']} ms"
    )
    lines.append(
        f"store disk: p50 {s['store_disk']['per_store_mb']['p50']} MB/store, "
        f"{s['store_disk']['bytes_per_entry']['p50']} bytes/entry"
    )
    r = result["resources"]
    lines.append(
        f"RSS baseline {r['rss_baseline_mb']} MB, peak {r['rss_peak_mb']} MB, "
        f"added {r['rss_added_mb']} MB; CPU utilisation {r['cpu_utilisation']}"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
