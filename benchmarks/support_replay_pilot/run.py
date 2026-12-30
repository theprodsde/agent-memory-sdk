"""Paired replay and context cost exercise, not an end-to-end LLM benchmark."""

import json
import pathlib
import tempfile
from collections import Counter
from datetime import datetime

import tiktoken

from agent_memory import ManualClock, Memory, MemoryAction

ROOT = pathlib.Path(__file__).parent
CASES = json.loads((ROOT / "workload.json").read_text())
ENC = tiktoken.get_encoding("cl100k_base")
VOLATILE = {"release", "preferred_app", "phone", "web", "rc5", "final030", "rc4", "emulator"}
SOURCE = "https://github.com/OakcoderX/solopup-memory/issues/12"
COMMENT = SOURCE + "#issuecomment-7996931606"
BASE = "Answer the support question using currently valid public documentation. Report uncertainty rather than inventing evidence."


def prompt(q, hits, verify=False):
    s = BASE + "\nQuestion: " + q
    if verify:
        s += "\nVerify remembered facts against the current public source before answering."
    if hits:
        s += "\nPast memory (may be old):"
        for h in hits:
            e = h.entry
            s += "\nQ: " + e.query + "\nA: " + e.response
    return len(ENC.encode(s))


def outcome(answer, key, expected, seen):
    if answer == expected:
        return "exact_current"
    if key == "phone" and answer.startswith("No."):
        return "same_core_outdated_detail"
    if answer in seen.get(key, set()):
        return "stale"
    return "wrong_or_other_topic"


def trial(label):
    out = []
    seen = {}
    with tempfile.TemporaryDirectory(prefix="sdk83-") as d:
        t = ManualClock(datetime.fromisoformat(CASES[0][0].replace("Z", "+00:00")))
        m = Memory(persist_dir=d, enable_embeddings=False, clock=t)
        for n, (iso, key, q, gold) in enumerate(CASES, 1):
            now = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            t.set(now)
            naive = m.retriever.retrieve(q, top_k=3, as_of=now)
            decision = m.resolve(q, top_k=3, as_of=now)
            replay = decision.action == MemoryAction.REPLAY
            result = decision.response if replay else gold
            result = result if result is not None else ""
            # For a conservative, explicit paired call/count exercise, every routed fresh call
            # uses a deterministic fresh-source oracle, not an LLM. Only direct replay can be stale.
            # All three lanes share the same observed past support events: store after scoring.
            r = {
                "n": n,
                "date": iso,
                "key": key,
                "query": q,
                "expected": gold,
                "no_memory_calls": 1,
                "no_memory_prompt_tokens": prompt(q, []),
                "naive_calls": 1,
                "naive_prompt_tokens": prompt(q, naive),
                "naive_context": [
                    {"key": h.entry.metadata.get("topic"), "answer": h.entry.response}
                    for h in naive
                ],
                "naive_stale_same_topic": any(
                    h.entry.metadata.get("topic") == key and h.entry.response != gold for h in naive
                ),
                "sdk_action": decision.action.value,
                "sdk_calls": 0 if replay else 1,
                "sdk_prompt_tokens": 0
                if replay
                else prompt(q, decision.context, decision.action == MemoryAction.VERIFY),
                "sdk_reason": decision.reason,
                "sdk_answer": result,
                "sdk_outcome": outcome(result, key, gold, seen),
                "sdk_context": [
                    {"key": h.entry.metadata.get("topic"), "answer": h.entry.response}
                    for h in decision.context
                ],
            }
            r["sdk_stale_context"] = any(
                h["key"] == key and h["answer"] != gold for h in r["sdk_context"]
            )
            out.append(r)
            # No future answer, no gold marking at read time, no explicit override from future.
            # This is a controlled replay of observed public support answers, not closed-loop user traffic.
            m.remember(
                q,
                gold,
                metadata={
                    "topic": key,
                    "source_url": COMMENT if key in {"rc5", "final030"} else SOURCE,
                },
                requires_verification=(label == "flagged" and key in VOLATILE),
                valid_from=now,
            )
            seen.setdefault(key, set()).add(gold)
    return out


def stats(rows):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "no_memory_calls",
            "naive_calls",
            "sdk_calls",
            "no_memory_prompt_tokens",
            "naive_prompt_tokens",
            "sdk_prompt_tokens",
        )
    }
    return {
        **totals,
        "queries": len(rows),
        "sdk_actions": dict(Counter(r["sdk_action"] for r in rows)),
        "sdk_outcomes": dict(Counter(r["sdk_outcome"] for r in rows)),
        "naive_stale_context_count": sum(r["naive_stale_same_topic"] for r in rows),
        "sdk_stale_context_count": sum(r["sdk_stale_context"] for r in rows),
        "sdk_extra_tokens_vs_no_memory_queries": sum(
            r["sdk_prompt_tokens"] > r["no_memory_prompt_tokens"] for r in rows
        ),
        "sdk_extra_tokens_vs_naive_queries": sum(
            r["sdk_prompt_tokens"] > r["naive_prompt_tokens"] for r in rows
        ),
    }


if __name__ == "__main__":
    report = {
        label: {"rows": rows, "summary": stats(rows)}
        for label in ("default", "flagged")
        for rows in [trial(label)]
    }
    (ROOT / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v["summary"] for k, v in report.items()}, indent=2))
