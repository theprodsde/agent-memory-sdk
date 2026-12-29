"""Plots for the LongMemEval benchmark package.

Reads accuracy results (run_benchmark.py output, or the legacy
{config, summary, rows} shape) and optional perf.py output, writes:

  correct_wrong_tokens_by_arm   answer-aware KU correct/wrong % and
                                mean estimated tokens served, per arm
  correct_wrong_by_intent       same rates split by question intent
                                (current / previous / comparative)
  latency_percentiles           cold / warm-uncached / warm-cached
                                p50/p95/p99/p99.9/p99.99/max per arm, log scale (needs --perf)
  pareto_tokens_vs_correct      tokens (lower better) vs correct %
  pareto_wrong_vs_correct       wrong-value-in-context % vs correct %

SVG is always written (pure-stdlib generator, deterministic). PNG is
written when matplotlib is importable (`pip install
'agent-memory-sdk[charts]'`); without it the run still succeeds and
says so. Correct/wrong are knowledge-update answer-aware rates;
tokens are the mean over answerable questions -- axis labels state
both denominators, because mixing them silently would be a lie.

Usage:
    python benchmarks/longmemeval/plots.py --results results.json \
        --results-semantic results-semantic.json --perf perf.json \
        --out-dir plots/
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

# Series colours match make_charts.py (the repo's existing chart style).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e5e4e0"
BLUE = "#2a78d6"    # decision arm
ORANGE = "#eb6834"  # naive arm
GREEN = "#1baf7a"   # correct
RED = "#d64545"     # wrong
GRAY = "#8a897f"    # no-memory / de-emphasised


# --- data extraction (pure, unit-tested) -------------------------------------


def arm_label(result: dict) -> str:
    retrieval = str(result.get("config", {}).get("retrieval", "lexical"))
    return "semantic" if "semantic" in retrieval else "lexical"


def tradeoff_rows(results: list[dict]) -> list[dict]:
    """One row per arm per run, plus the no-memory floor.

    No-memory serves nothing: 0 tokens, correct 0%, wrong 0% by
    construction. It anchors the Pareto plots; it is not a competitor.
    """
    rows = []
    for result in results:
        label = arm_label(result)
        summary = result["summary"]
        aa = summary["answer_aware_ku"]
        ans = summary["answerable"]
        for arm, key, tokens, entries in (
            ("naive RAG", "naive", ans["naive_est_tokens_mean"],
             ans["naive_entries_mean"]),
            ("decision", "decision_blind",
             ans["decision_est_tokens_blind_mean"],
             ans["decision_entries_blind_mean"]),
        ):
            rows.append({
                "run": label,
                "arm": arm,
                "n_questions": summary["n_questions"],
                "ku_n": aa["n"],
                "correct_rate": aa[key]["correct"],
                "wrong_rate": aa[key]["wrong"],
                "both_rate": aa[key]["both"],
                "neither_rate": aa[key]["neither"],
                "mean_est_tokens_answerable": tokens,
                "mean_entries_answerable": entries,
                "evidence_served_rate": (
                    ans["naive_any_evidence"] if key == "naive"
                    else ans["decision_any_evidence_blind"]
                ),
            })
    rows.append({
        "run": "—", "arm": "no memory", "n_questions": None, "ku_n": None,
        "correct_rate": 0.0, "wrong_rate": 0.0, "both_rate": 0.0,
        "neither_rate": 1.0, "mean_est_tokens_answerable": 0.0,
        "mean_entries_answerable": 0.0, "evidence_served_rate": 0.0,
    })
    return rows


def intent_rows(results: list[dict]) -> list[dict]:
    rows = []
    for result in results:
        label = arm_label(result)
        by_intent = result["summary"]["answer_aware_ku"]["by_intent"]
        for intent in ("current", "previous", "comparative"):
            if intent not in by_intent:
                continue
            sub = by_intent[intent]
            for arm, key in (("naive RAG", "naive"), ("decision", "decision_blind")):
                rows.append({
                    "run": label, "intent": intent, "arm": arm, "n": sub["n"],
                    "correct_rate": sub[key]["correct"],
                    "wrong_rate": sub[key]["wrong"],
                })
    return rows


def latency_rows(perf_results: list[dict]) -> list[dict]:
    rows = []
    for perf in perf_results:
        label = perf["config"]["retrieval"]
        for section, prefix in (("arms", ""), ("no_memory", "no-memory ")):
            for arm in ("naive_retrieval", "decision"):
                stats = perf["summary"][section][arm]
                for state in ("cold", "warm_uncached", "warm_cached"):
                    rows.append({
                        "run": label,
                        "arm": prefix + arm.replace("_", " "),
                        "state": state.replace("_", " "),
                        "p50_ms": stats[state]["p50_ms"],
                        "p95_ms": stats[state]["p95_ms"],
                        "p99_ms": stats[state]["p99_ms"],
                        # Older perf.json files lack p99.9; fall back to
                        # p99.99/max so they still plot, labelled by n.
                        "p999_ms": stats[state].get("p999_ms",
                                                    stats[state]["p9999_ms"]),
                        "p9999_ms": stats[state]["p9999_ms"],
                        "max_ms": stats[state]["max_ms"],
                        "n": stats[state]["n"],
                    })
    return rows


def pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated points for (lower x, higher y), sorted by x."""
    frontier = []
    best_y = -math.inf
    for x, y in sorted(points):
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier



def _latency_label(row: dict) -> str:
    arm = (row["arm"].replace("naive retrieval", "naive")
           .replace("no-memory", "no-mem"))
    state = row["state"].replace("warm uncached", "warm").replace(
        "warm cached", "cached")
    run = "lex" if row["run"] == "lexical" else "sem"
    return f"{arm}\n{state} · {run}"

# --- pure-stdlib SVG ----------------------------------------------------------


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


class SvgChart:
    """Minimal deterministic bar/scatter chart. No external assets."""

    def __init__(self, title: str, width: int = 880, height: int = 520):
        self.title, self.width, self.height = title, width, height
        self.parts: list[str] = []
        self.left, self.right = 78, width - 30
        self.top, self.bottom = 64, height - 92

    def _text(self, x, y, text, size=12, anchor="middle", fill=INK_2, weight=""):
        w = f' font-weight="{weight}"' if weight else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}"{w}>{_esc(text)}</text>'
        )

    def axes(self, x_label: str, y_label: str, y_ticks, y_fmt=lambda v: f"{v:g}",
             y_max: float | None = None, log_y: bool = False):
        self.y_max = y_max if y_max is not None else max(y_ticks)
        self.log_y = log_y
        self.y_min_log = math.log10(min(t for t in y_ticks if t > 0)) if log_y else 0
        for tick in y_ticks:
            y = self.y_pos(tick)
            self.parts.append(
                f'<line x1="{self.left}" y1="{y:.1f}" x2="{self.right}" '
                f'y2="{y:.1f}" stroke="{GRID}"/>'
            )
            self._text(self.left - 8, y + 4, y_fmt(tick), anchor="end")
        self.parts.append(
            f'<line x1="{self.left}" y1="{self.bottom}" x2="{self.right}" '
            f'y2="{self.bottom}" stroke="{GRID}"/>'
        )
        self._text((self.left + self.right) / 2, self.height - 18, x_label, size=13)
        mid = (self.top + self.bottom) / 2
        self.parts.append(
            f'<text x="20" y="{mid:.1f}" font-size="13" text-anchor="middle" '
            f'fill="{INK_2}" transform="rotate(-90 20 {mid:.1f})">'
            f'{_esc(y_label)}</text>'
        )

    def y_pos(self, value: float) -> float:
        if getattr(self, "log_y", False):
            lo, hi = self.y_min_log, math.log10(self.y_max)
            frac = (math.log10(max(value, 10 ** lo)) - lo) / (hi - lo)
        else:
            frac = value / self.y_max if self.y_max else 0
        return self.bottom - frac * (self.bottom - self.top)

    def x_pos(self, value: float, x_max: float) -> float:
        return self.left + (value / x_max if x_max else 0) * (self.right - self.left)

    def bar(self, cx: float, width: float, value: float, colour: str, label: str):
        y = self.y_pos(value)
        base = self.y_pos(10 ** self.y_min_log) if getattr(self, "log_y", False) \
            else self.bottom
        self.parts.append(
            f'<rect x="{cx - width / 2:.1f}" y="{y:.1f}" width="{width:.1f}" '
            f'height="{max(base - y, 0):.1f}" fill="{colour}"/>'
        )
        self._text(cx, y - 6, label, size=11, fill=INK)

    def group_label(self, cx: float, text: str):
        for i, line in enumerate(str(text).split("\n")):
            self._text(cx, self.bottom + 20 + i * 15, line, size=12)

    def legend(self, items: list[tuple[str, str]]):
        x = self.left
        for colour, label in items:
            self.parts.append(
                f'<rect x="{x}" y="38" width="14" height="14" fill="{colour}"/>'
            )
            self._text(x + 20, 50, label, anchor="start")
            x += 34 + len(label) * 7.5

    def point(self, x: float, y: float, colour: str, label: str):
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{colour}" '
            f'stroke="{SURFACE}" stroke-width="2"/>'
        )
        self._text(x + 12, y + 4, label, anchor="start", fill=INK)

    def polyline(self, coords: list[tuple[float, float]], colour: str = GRAY):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        self.parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" '
            f'stroke-dasharray="6 4" stroke-width="2"/>'
        )

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" '
            f'font-family="sans-serif">'
            f'<rect width="{self.width}" height="{self.height}" fill="{SURFACE}"/>'
            f'<text x="{self.left}" y="28" font-size="16" font-weight="bold" '
            f'fill="{INK}">{_esc(self.title)}</text>'
        )
        return head + "".join(self.parts) + "</svg>\n"


def _pct(value: float | None) -> float:
    return round((value or 0) * 100, 1)


def svg_correct_wrong_tokens(rows: list[dict]) -> str:
    chart = SvgChart("Correct vs wrong vs tokens by arm (LongMemEval_S, answer-aware KU)")
    chart.axes("arm (run)", "% of knowledge-update questions",
               [0, 25, 50, 75, 100], y_fmt=lambda v: f"{v:.0f}%", y_max=112)
    chart.legend([(GREEN, "correct value served"), (RED, "wrong value in context"),
                  (BLUE, "mean est. tokens (label)")])
    slot = (chart.right - chart.left) / len(rows)
    for i, row in enumerate(rows):
        cx = chart.left + slot * (i + 0.5)
        chart.bar(cx - 34, 60, _pct(row["correct_rate"]), GREEN,
                  f"{_pct(row['correct_rate']):.1f}%")
        chart.bar(cx + 34, 60, _pct(row["wrong_rate"]), RED,
                  f"{_pct(row['wrong_rate']):.1f}%")
        chart.group_label(
            cx, f"{row['arm']}\n{row['run']} · {row['mean_est_tokens_answerable']:.0f} tok"
        )
    return chart.render()


def svg_by_intent(rows: list[dict]) -> str:
    chart = SvgChart("Correct / wrong by question intent (knowledge-update)")
    chart.axes("intent · arm (run)", "% of questions with that intent",
               [0, 25, 50, 75, 100], y_fmt=lambda v: f"{v:.0f}%", y_max=112)
    chart.legend([(GREEN, "correct"), (RED, "wrong in context")])
    slot = (chart.right - chart.left) / max(len(rows), 1)
    for i, row in enumerate(rows):
        cx = chart.left + slot * (i + 0.5)
        w = min(34, slot / 2 - 4)
        chart.bar(cx - w / 2 - 2, w, _pct(row["correct_rate"]), GREEN,
                  f"{_pct(row['correct_rate']):.0f}")
        chart.bar(cx + w / 2 + 2, w, _pct(row["wrong_rate"]), RED,
                  f"{_pct(row['wrong_rate']):.0f}")
        chart.group_label(cx, f"{row['intent']}\n{row['arm']} {row['run']} n={row['n']}")
    return chart.render()


def svg_latency(rows: list[dict]) -> str:
    chart = SvgChart("Latency tail percentiles by arm and cache state (ms, log scale)", width=1180)
    ticks = [0.01, 0.1, 1, 10, 100, 1000]
    chart.axes("arm · cache state (run)", "ms per call (log)",
               ticks, y_fmt=lambda v: f"{v:g}", y_max=1000, log_y=True)
    series = (("p50_ms", BLUE), ("p95_ms", "#7fb3e8"), ("p99_ms", ORANGE),
              ("p999_ms", "#c7512c"), ("p9999_ms", RED), ("max_ms", INK))
    chart.legend([(c, k.replace("_ms", "").replace("p9999", "p99.99")
                   .replace("p999", "p99.9")) for k, c in series])
    slot = (chart.right - chart.left) / max(len(rows), 1)
    for i, row in enumerate(rows):
        cx = chart.left + slot * (i + 0.5)
        w = min(13, slot / 6 - 2)
        for j, (key, colour) in enumerate(series):
            value = max(row[key] or 0.01, 0.01)
            chart.bar(cx + (j - 2.5) * (w + 2), w, value, colour,
                      f"{value:.2g}" if key in ("p99_ms", "p9999_ms") else "")
        chart.group_label(cx, _latency_label(row))
    return chart.render()


def svg_pareto(rows: list[dict], *, x_key: str, x_label: str, title: str,
               x_fmt) -> str:
    chart = SvgChart(title)
    points = [(r[x_key], _pct(r["correct_rate"])) for r in rows]
    x_max = max(x for x, _ in points) * 1.18 or 1
    chart.axes(x_label, "correct value served % (KU, answer-aware)",
               [0, 25, 50, 75, 100], y_fmt=lambda v: f"{v:.0f}%", y_max=112)
    for tick in range(6):
        value = x_max * tick / 5
        chart._text(chart.x_pos(value, x_max), chart.bottom + 20, x_fmt(value))
    frontier = pareto_frontier(points)
    chart.polyline([(chart.x_pos(x, x_max), chart.y_pos(y)) for x, y in frontier])
    colours = {"naive RAG": ORANGE, "decision": BLUE, "no memory": GRAY}
    for row, (x, y) in zip(rows, points):
        chart.point(chart.x_pos(x, x_max), chart.y_pos(y),
                    colours.get(row["arm"], GRAY),
                    f"{row['arm']} ({row['run']})")
    chart.legend([(BLUE, "decision"), (ORANGE, "naive RAG"), (GRAY, "no memory"),
                  (GRAY, "dashed = Pareto frontier")])
    return chart.render()


# --- matplotlib PNG (when available) ------------------------------------------


def _mpl_style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def png_charts(tradeoff, intents, latencies, out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []

    def save(fig, name):
        path = out_dir / f"{name}.png"
        fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        written.append(str(path))

    labels = [f"{r['arm']}\n{r['run']}" for r in tradeoff]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160,
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        _mpl_style(ax)
    x = range(len(tradeoff))
    ax1.bar([i - 0.2 for i in x], [_pct(r["correct_rate"]) for r in tradeoff],
            width=0.4, color=GREEN, label="correct value served")
    ax1.bar([i + 0.2 for i in x], [_pct(r["wrong_rate"]) for r in tradeoff],
            width=0.4, color=RED, label="wrong value in context")
    ax1.set_xticks(list(x), labels)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("% of knowledge-update questions")
    ax1.legend(frameon=False, fontsize=9)
    ax2.bar(list(x), [r["mean_est_tokens_answerable"] for r in tradeoff],
            width=0.55, color=BLUE)
    ax2.set_xticks(list(x), labels)
    ax2.set_ylabel("mean est. tokens served (answerable)")
    fig.suptitle("Correct vs wrong vs tokens by arm (LongMemEval_S)",
                 fontsize=13, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "correct_wrong_tokens_by_arm")

    if intents:
        fig, ax = plt.subplots(figsize=(11, 4.8), dpi=160)
        fig.patch.set_facecolor(SURFACE)
        _mpl_style(ax)
        x = range(len(intents))
        ax.bar([i - 0.2 for i in x], [_pct(r["correct_rate"]) for r in intents],
               width=0.4, color=GREEN, label="correct")
        ax.bar([i + 0.2 for i in x], [_pct(r["wrong_rate"]) for r in intents],
               width=0.4, color=RED, label="wrong in context")
        ax.set_xticks(list(x), [f"{r['intent']}\n{r['arm']} {r['run']}\nn={r['n']}"
                                for r in intents], fontsize=8)
        ax.set_ylim(0, 112)
        ax.set_ylabel("% of questions with that intent")
        ax.legend(frameon=False, fontsize=9)
        fig.suptitle("Correct / wrong by question intent (knowledge-update)",
                     fontsize=13, color=INK, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, "correct_wrong_by_intent")

    if latencies:
        fig, ax = plt.subplots(figsize=(13, 5.6), dpi=160)
        fig.patch.set_facecolor(SURFACE)
        _mpl_style(ax)
        x = range(len(latencies))
        series = (("p50_ms", BLUE), ("p95_ms", "#7fb3e8"),
                  ("p99_ms", ORANGE), ("p999_ms", "#c7512c"),
                  ("p9999_ms", RED), ("max_ms", INK))
        for j, (key, colour) in enumerate(series):
            ax.bar([i + (j - 2.5) * 0.14 for i in x],
                   [max(r[key] or 0.01, 0.01) for r in latencies],
                   width=0.14, color=colour,
                   label=key.replace("_ms", "").replace("p9999", "p99.99")
                   .replace("p999", "p99.9"))
        ax.set_yscale("log")
        ax.set_xticks(list(x), [_latency_label(r) for r in latencies],
                      fontsize=7.5, rotation=28, ha="right")
        ax.set_ylabel("ms per call (log scale)")
        ax.legend(frameon=False, fontsize=9)
        fig.suptitle("Latency tail percentiles by arm and cache state (log scale)",
                     fontsize=13, color=INK, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, "latency_percentiles")

    for name, key, xlabel, title in (
        ("pareto_tokens_vs_correct", "mean_est_tokens_answerable",
         "mean est. tokens served, answerable (lower is better)",
         "Tradeoff: tokens vs correct"),
        ("pareto_wrong_vs_correct", "wrong_rate",
         "wrong value in context % of KU (lower is better)",
         "Tradeoff: wrong vs correct"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)
        fig.patch.set_facecolor(SURFACE)
        _mpl_style(ax)
        colours = {"naive RAG": ORANGE, "decision": BLUE, "no memory": GRAY}
        pts = []
        for r in tradeoff:
            xv = r[key] * 100 if key == "wrong_rate" else r[key]
            yv = _pct(r["correct_rate"])
            pts.append((xv, yv))
            ax.scatter([xv], [yv], s=110, color=colours.get(r["arm"], GRAY),
                       edgecolor=SURFACE, zorder=3)
            ax.annotate(f"{r['arm']} ({r['run']})", (xv, yv),
                        textcoords="offset points", xytext=(10, 4), fontsize=9,
                        color=INK)
        frontier = pareto_frontier(pts)
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier],
                color=GRAY, linestyle="--", linewidth=1.5, label="Pareto frontier")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("correct value served % (KU, answer-aware)")
        ax.set_ylim(-6, 112)
        ax.legend(frameon=False, fontsize=9)
        fig.suptitle(title, fontsize=13, color=INK, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        save(fig, name)
    return written


# --- entry point ---------------------------------------------------------------


def generate_plots(results: list[dict], perf_results: list[dict],
                   out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tradeoff = tradeoff_rows(results)
    intents = intent_rows(results)
    latencies = latency_rows(perf_results)
    svg = {
        "correct_wrong_tokens_by_arm": svg_correct_wrong_tokens(tradeoff),
        "pareto_tokens_vs_correct": svg_pareto(
            tradeoff, x_key="mean_est_tokens_answerable",
            x_label="mean est. tokens served, answerable (lower is better)",
            title="Tradeoff: tokens vs correct (LongMemEval_S)",
            x_fmt=lambda v: f"{v:.0f}"),
        "pareto_wrong_vs_correct": svg_pareto(
            [{**r, "wrong_pct": _pct(r["wrong_rate"])} for r in tradeoff],
            x_key="wrong_pct",
            x_label="wrong value in context % of KU (lower is better)",
            title="Tradeoff: wrong vs correct (LongMemEval_S)",
            x_fmt=lambda v: f"{v:.0f}%"),
    }
    if intents:
        svg["correct_wrong_by_intent"] = svg_by_intent(intents)
    if latencies:
        svg["latency_percentiles"] = svg_latency(latencies)
    written_svg = []
    for name, content in svg.items():
        path = out_dir / f"{name}.svg"
        path.write_text(content, encoding="utf-8")
        written_svg.append(str(path))
    written_png: list[str] = []
    png_note = None
    try:
        written_png = png_charts(tradeoff, intents, latencies, out_dir)
    except ImportError:
        png_note = ("matplotlib not installed; SVG only. "
                    "Install with: pip install 'agent-memory-sdk[charts]'")
    return {
        "out_dir": str(out_dir),
        "svg": written_svg,
        "png": written_png,
        "png_note": png_note,
        "tradeoff_rows": tradeoff,
    }


def format_tradeoff_table(rows: list[dict]) -> str:
    lines = [
        "| Run | Arm | KU correct | KU wrong in context | Both | Neither "
        "| Mean est. tokens (answerable) | Evidence served (answerable) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['arm']} | {_pct(r['correct_rate']):.1f}% "
            f"| {_pct(r['wrong_rate']):.1f}% | {_pct(r['both_rate']):.1f}% "
            f"| {_pct(r['neither_rate']):.1f}% "
            f"| {r['mean_est_tokens_answerable']:.0f} "
            f"| {_pct(r['evidence_served_rate']):.1f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="accuracy results JSON")
    ap.add_argument("--results-semantic", default=None)
    ap.add_argument("--perf", default=None, help="perf.py results JSON (lexical)")
    ap.add_argument("--perf-semantic", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8")) if path else None

    results = [r for r in (load(args.results), load(args.results_semantic)) if r]
    perfs = [p for p in (load(args.perf), load(args.perf_semantic)) if p]
    outcome = generate_plots(results, perfs, Path(args.out_dir))
    for path in outcome["svg"] + outcome["png"]:
        print(path)
    if outcome["png_note"]:
        print(outcome["png_note"])
    print()
    print(format_tradeoff_table(outcome["tradeoff_rows"]))


if __name__ == "__main__":
    main()
