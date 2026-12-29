"""Shared plumbing for the LongMemEval benchmark package.

Used by run_benchmark.py (accuracy), perf.py (latency/resource) and
plots.py (figures). Stdlib only, so every entry point runs in a bare
checkout; the SDK itself is imported only by the accuracy/perf runners.

Dataset pin: xiaowu0162/longmemeval-cleaned (MIT), file
longmemeval_s_cleaned.json, Hugging Face revision
98d7416c24c778c2fee6e6f3006e7a073259d48f, SHA-256
d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
(matches the HF linked ETag; first recorded 2026-12-28). The dataset is
downloaded to a cache directory outside the repo and hash-verified on
every use; it is never vendored.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"

DATASET_REPO = "xiaowu0162/longmemeval-cleaned"
DATASET_FILE = "longmemeval_s_cleaned.json"
DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
DATASET_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DATASET_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}"
    f"/resolve/{DATASET_REVISION}/{DATASET_FILE}"
)
DATASET_LICENSE = "MIT"

# Headline configuration (the runs reported 2026-12-28/29): dated
# ingestion, ingestion-time soft supersession on, declared-change gate
# on, statement Jaccard bar 0.4, top_k=5 for both arms.
HEADLINE_CONFIG = {
    "dated_ingestion": True,
    "top_k": 5,
    "auto_supersede": True,
    "statement_jaccard": 0.4,
    "declared_gate": True,
}


def question_type(q: dict) -> str:
    return "abstention" if q["question_id"].endswith("_abs") else q["question_type"]


# --- dataset acquisition ---------------------------------------------------


def default_cache_dir() -> Path:
    env = os.environ.get("AGENT_MEMORY_BENCH_CACHE")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "agent-memory-sdk" / "longmemeval"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(path: Path, *, allow_unpinned: bool = False) -> dict:
    """Hash-check a dataset file against the pin; refuse on mismatch."""
    actual = sha256_file(path)
    info = {
        "repo": DATASET_REPO,
        "file": DATASET_FILE,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "sha256_expected": DATASET_SHA256,
        "sha256_actual": actual,
        "sha256_verified": actual == DATASET_SHA256,
        "path": str(path),
        "size_bytes": path.stat().st_size,
    }
    if actual != DATASET_SHA256 and not allow_unpinned:
        raise ValueError(
            f"dataset hash mismatch for {path}: got {actual}, "
            f"pinned {DATASET_SHA256} (revision {DATASET_REVISION}). "
            "Refusing to run on unpinned data; pass --allow-unpinned to "
            "override (recorded in the results)."
        )
    return info


def ensure_dataset(
    data_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    *,
    allow_unpinned: bool = False,
    download: bool = True,
) -> tuple[Path, dict]:
    """Return (path, dataset_info), downloading the pinned file if needed.

    An explicit ``data_path`` is used as-is (still hash-verified). The
    download goes to ``<cache_dir>/<file>`` via a ``.part`` temp file so
    an interrupted download never leaves a truncated dataset behind.
    """
    if data_path is not None:
        path = Path(data_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"--data file not found: {path}")
        return path, verify_dataset(path, allow_unpinned=allow_unpinned)

    cache = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    path = cache / DATASET_FILE
    if path.exists():
        try:
            return path, verify_dataset(path, allow_unpinned=allow_unpinned)
        except ValueError:
            if not download:
                raise
            print(f"cached dataset failed hash check, re-downloading: {path}")
            path.unlink()
    if not download:
        raise FileNotFoundError(
            f"dataset not in cache ({path}) and downloads disabled"
        )
    cache.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    print(f"downloading pinned dataset ({DATASET_REPO}@{DATASET_REVISION[:12]})")
    print(f"  {DATASET_URL}")
    print(f"  -> {path} (cache only, never vendored)")
    request = urllib.request.Request(
        DATASET_URL, headers={"User-Agent": "agent-memory-sdk-benchmark"}
    )
    with urllib.request.urlopen(request) as resp, open(part, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    part.replace(path)
    return path, verify_dataset(path, allow_unpinned=allow_unpinned)


def load_dataset(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"dataset {path} is not a non-empty JSON list")
    return data


# --- deterministic selection ------------------------------------------------
# Selection never uses randomness: dataset order is the order, strata are
# question types. Same dataset + same mode => same questions, always.


def select_questions(
    data: list[dict],
    mode: str = "full",
    *,
    quick_n: int = 25,
    types: set[str] | None = None,
    limit: int | None = None,
) -> tuple[list[dict], str]:
    """Return (selected, selection_description).

    Modes:
      full     -- every question (500).
      semantic -- all knowledge-update + all abstention + every 12th of
                  each other type in dataset order (138 questions; the
                  subset the 2026-12-28/29 semantic runs used, because
                  semantic ingestion is the expensive arm).
      quick    -- stratified evenly-spaced sample of ~quick_n questions
                  across all types (smoke / CI use; includes
                  knowledge-update and abstention proportionally).
    """
    pool = [q for q in data if types is None or question_type(q) in types]
    if mode == "full":
        selected, desc = list(pool), "all questions in dataset order"
    elif mode == "semantic":
        keep, seen = [], Counter()
        for q in pool:
            t = question_type(q)
            if t in ("knowledge-update", "abstention"):
                keep.append(q)
            else:
                seen[t] += 1
                if seen[t] % 12 == 1:
                    keep.append(q)
        selected = keep
        desc = (
            "all knowledge-update + all abstention + every 12th of each "
            "other type in dataset order (semantic subset)"
        )
    elif mode == "quick":
        by_type: dict[str, list[dict]] = defaultdict(list)
        for q in pool:
            by_type[question_type(q)].append(q)
        selected = []
        for t in sorted(by_type):
            group = by_type[t]
            take = max(1, round(quick_n * len(group) / len(pool))) if pool else 0
            take = min(take, len(group))
            # Evenly spaced indices, deterministic, spread over the group.
            idx = sorted({(i * len(group)) // take for i in range(take)})
            selected.extend(group[i] for i in idx)
        order = {q["question_id"]: i for i, q in enumerate(data)}
        selected.sort(key=lambda q: order[q["question_id"]])
        desc = f"stratified evenly-spaced sample, target n={quick_n}"
    else:
        raise ValueError(f"unknown selection mode: {mode!r}")
    if limit is not None:
        selected = selected[:limit]
        desc += f"; truncated to first {limit}"
    return selected, desc


def control_questions(data: list[dict]) -> dict[str, str]:
    """Negative control: each KU store is queried with the next KU
    question (deterministic rotation over the full dataset, so the
    control pairing does not depend on the selected subset)."""
    ku = [
        q for q in data
        if q["question_type"] == "knowledge-update"
        and not q["question_id"].endswith("_abs")
    ]
    return {
        q["question_id"]: ku[(i + 1) % len(ku)]["question"]
        for i, q in enumerate(ku)
    } if ku else {}


# --- statistics --------------------------------------------------------------


def percentile(samples: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (same definition as run_retrieval.py)."""
    if not samples:
        return None
    rank = max(1, math.ceil(len(samples) * pct / 100.0))
    return sorted(samples)[rank - 1]


def latency_stats(samples_ms: list[float]) -> dict:
    """Tail-first latency stats (ms): p50/p95/p99/p99.9/p99.99/max.

    Reliability flags encode expected exceedances, not vibes: at
    n=10,000, p99 has ~100 samples above it and p99.9 ~10, but
    p99.99 has ~1 -- it is a near-max estimate with a wide interval,
    so ``p9999_reliable`` requires n>=100,000 (~10 exceedances).
    ``tail_exceedances`` records the actual count above each tail
    percentile so readers can judge confidence themselves.
    """
    if not samples_ms:
        return {"n": 0}
    n = len(samples_ms)
    stats = {
        "n": n,
        "mean_ms": round(statistics.mean(samples_ms), 3),
        "min_ms": round(min(samples_ms), 3),
        "p50_ms": round(percentile(samples_ms, 50), 3),
        "p95_ms": round(percentile(samples_ms, 95), 3),
        "p99_ms": round(percentile(samples_ms, 99), 3),
        "p999_ms": round(percentile(samples_ms, 99.9), 3),
        "p9999_ms": round(percentile(samples_ms, 99.99), 3),
        "max_ms": round(max(samples_ms), 3),
        "p99_reliable": n >= 1000,
        "p999_reliable": n >= 10000,
        "p9999_reliable": n >= 100000,
    }
    stats["tail_exceedances"] = {
        key: sum(1 for v in samples_ms if v > stats[f"{key}_ms"])
        for key in ("p99", "p999", "p9999")
    }
    return stats


# --- environment capture -----------------------------------------------------


def _cpu_model() -> str | None:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


def _cpu_quota_cores() -> float | None:
    """cgroup CPU quota in cores (containers often show host cores via
    cpu_count while being throttled well below them). Best effort."""
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            text = Path(path).read_text().split()
        except OSError:
            continue
        try:
            if path.endswith("cpu.max"):
                if text[0] == "max":
                    return None
                return round(int(text[0]) / int(text[1]), 3)
            quota = int(text[0])
            period = int(
                Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().split()[0]
            )
            return round(quota / period, 3) if quota > 0 else None
        except (ValueError, IndexError, OSError):
            return None
    return None


def _ram_total_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                timeout=5,
            )
            return int(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _git_info(repo_root: Path) -> dict:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True, text=True, timeout=10,
            )
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - version probe must never fail a run
        return None


def capture_environment(repo_root: Path | None = None) -> dict:
    """Machine/runtime facts recorded with every result file, so a
    number can be judged against the hardware that produced it."""
    root = repo_root or Path(__file__).resolve().parents[2]
    ram = _ram_total_bytes()
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_affinity_cores": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "cpu_quota_cores": _cpu_quota_cores(),
        "ram_total_gb": round(ram / 1e9, 2) if ram else None,
        "agent_memory_sdk_version": _package_version("agent-memory-sdk"),
        "fastembed_version": _package_version("fastembed"),
        "matplotlib_version": _package_version("matplotlib"),
        "git": _git_info(root),
    }


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
