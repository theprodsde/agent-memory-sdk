# Demo


Real run captured 2026-12-27, lexical mode (`enable_embeddings=False`), SQLite.
Verified outputs: REPLAY 0.90 · RESTORE 0.81 · VERIFY 0.90 · NONE 0.00 (`results.json`).

| # | Scene | Narration |
|---|-------|-----------|
| 1 | Title / problem | Most agent memory just retrieves and injects. Agent Memory SDK adds a decision layer. Before every model call, it decides: replay, restore, verify, or none. |
| 2 | Store once | Store a question and its verified answer once. Here, a password reset answer, and a rate limit fact flagged for verification. |
| 3 | REPLAY 0.90 | Ask the same question again, and it replays the stored answer directly. Confidence zero point nine zero. No model call, no tokens wasted. |
| 4 | RESTORE 0.81 | Paraphrase it, and the match is moderate. So it restores the memory as context, and lets the model phrase a fresh answer. |
| 5 | VERIFY 0.90 | The rate limit could change, so it was flagged. Even with a perfect match, the decision is verify. Never silently serve a stale fact. |
| 6 | NONE 0.00 | And an unrelated question gets none. Nothing is injected, so irrelevant memory never pollutes the prompt. |
| 7 | Explain / close | Every decision explains itself: semantic, keyword, recency, and confidence scores. Support agents, coding agents, on-call agents. Memory that knows when not to answer. |

The narrated video (1280×720 landscape and 1080×1920 vertical for
Instagram/Reels, with dashboard UI scenes) is produced from this script;
the animated preview in the README is `docs/assets/decision-demo.svg`,
and dashboard screenshots live in `docs/assets/dashboard_*.png`.
