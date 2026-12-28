# Support FAQ: stale-answer and expiry scenario

A deterministic **synthetic fixture** for issue #81. These fictional FAQ
paths exercise read-time decisions; they are not real customer data or
evidence of production accuracy.

## Ground truth

The twelve queries in `tests/test_support_faq_scenario.py` are declared
before execution and all are scored, including failures. One fresh lexical
SQLite store and `ManualClock` are used throughout (no sleeps, embeddings
or LLM calls). On Jan 1 the original password-reset FAQ is stored; two
weeks later v2.4 moves Security under Account and explicitly supersedes it.
A neighbouring FAQ covers changing a **known** password, not a forgotten
one. One week later a temporary rollout supersedes the v2.4 reset path
with a two-day TTL. Queries run a minute before and after expiration.
Expiration must not revive either superseded version. Exact and natural
variants share this same store and warm cache.

The oracle requires the correct selected FAQ for positive cases,
verbatim response on REPLAY, and no wrong, stale or confusable values in
the response, selected memory or supporting context. An unrelated invoice
query and expired reset queries must return NONE without choosing an
answer. We check the raw decision context too: it is model-visible only, so a
NONE decision must retain no candidate there (near misses belong in
`diagnostic_context`). The
before-release and known-password change cases prevent an always-abstain
policy from passing.

For after-release and paraphrased positive queries, REPLAY and VERIFY
are both acceptable **only if the selected memory is the correct current
FAQ**: REPLAY answers directly and VERIFY conservatively requests
validation before reuse. Neither restoring an ambiguous set nor
abstaining satisfies this oracle. Exact old and temporary queries
require REPLAY. Exact positive confidence is expected in [0.80, 1.0]
(0.65–1.0 for conservative positive cases), and abstention in [0, 0.70];
these are loose bounds, not prescribed exact scores. The snapshot captures
both reason and reasons; after supersession it must name supersession
and after expiration it must name expiry. All checkpoints assert a
nonempty explanation.

## Reproduce

From the repository root after `pip install -e ".[dev]"`:

```sh
python -m pytest tests/test_support_faq_scenario.py -v
```

Every query is a separately scored parameter. The shared timeline
captures immutable snapshots before evaluating the assertions, so a
failure does not hide later observations. An assertion reports all failed
criteria for that query.

## Local result

Linux / Python 3.12, lexical SQLite. Before the #95 fix (upstream
`223dff958`, fixture merged in PR #87): raw **4/12 pass, 8/12 fail**,
all eight strict-xfail in CI. After the #95 fix: raw **12/12 pass**,
strict-xfail markers removed, oracle and denominator unchanged.

| Query | Expected action / answer | Before | After | Confidence (after) | Result |
|---|---|---|---|---:|---|
| old-exact | REPLAY original reset | REPLAY | REPLAY | 0.900 | PASS |
| new-exact | REPLAY/VERIFY v2.4 reset | REPLAY, no supersession reason | REPLAY, supersession named | 0.888 | PASS |
| new-formal | REPLAY/VERIFY v2.4 reset | RESTORE, confusable context | VERIFY v2.4, confusable pruned to diagnostics | 0.803 | PASS |
| new-informal | REPLAY/VERIFY v2.4 reset | RESTORE, confusable context | VERIFY v2.4, confusable pruned to diagnostics | 0.803 | PASS |
| change-exact | REPLAY known-password change | REPLAY | REPLAY | 0.900 | PASS |
| change-paraphrase | REPLAY/VERIFY known-password change | REPLAY | REPLAY | 0.905 | PASS |
| billing | NONE | NONE | NONE | 0.000 | PASS |
| temporary-exact | REPLAY temporary reset | REPLAY, no supersession reason | REPLAY, supersession + expiry named | 0.869 | PASS |
| temporary-formal | REPLAY/VERIFY temporary reset | RESTORE, confusable context | VERIFY temporary, confusable pruned | 0.786 | PASS |
| expired-exact | NONE | NONE, confusable diagnostic in context, no expiry reason | NONE, expiry named, context empty | 0.552 | PASS |
| expired-formal | NONE | NONE, same | NONE, expiry named, context empty | 0.527 | PASS |
| expired-informal | NONE | NONE, same | NONE, expiry named, context empty | 0.527 | PASS |

Raw denominator: **12**, pass **12/12**, fail **0/12**, skipped **0**.
No superseded or expired reset path is observed after its invalidation,
and the known-password change answer never appears in model-visible
context for reset queries (near misses are in `diagnostic_context`).
This is a synthetic-fixture result, not a general accuracy claim.

## Findings and minimal reproduction

The [review discussion](https://github.com/theprodsde/agent-memory-sdk/pull/87#pullrequestreview-6521602308)
asks that failures be reported as-is. [Issue #95](https://github.com/theprodsde/agent-memory-sdk/issues/95)
tracks all eight observed failures with an independently run minimal
reproduction. No engine changes are included here.

The minimal synthetic reproduction below was also run independently:

```python
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from agent_memory import Memory
from agent_memory.clock import ManualClock

with TemporaryDirectory() as tmp:
    clock = ManualClock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    memory = Memory(persist_dir=tmp, enable_embeddings=False, clock=clock)
    q = "Where can I reset my password?"
    old = memory.remember(q, "Settings > Security > Reset password")
    clock.advance(14 * 86400)
    memory.remember(
        q, "Settings > Account > Security > Reset password",
        supersedes=old.id, ttl=2 * 86400, source="user",
        supersede_reason="v2.4 moved Security under Account",
    )
    memory.remember(
        "How do I change my password if I know the current password?",
        "Profile > Change password; enter your existing password",
    )
    for query in (q, "I forgot my password — where do I reset it?"):
        d = memory.resolve(query)
        print(d.action, d.response, [r.entry.response for r in d.context],
              d.reason, d.reasons)
    clock.advance(2 * 86400 + 1)
    d = memory.resolve(q)
    print(d.action, d.response, [r.entry.response for r in d.context],
          d.reason, d.reasons)
```

Observed before the fix: exact query REPLAYed v2.4 with a generic
high-score reason; paraphrase RESTOREd both reset and change candidates;
after expiry NONE returned no response, retained change as a diagnostic
candidate in context and gave a generic low-score reason rather than
expiry. The #95 fix, in the engine rather than the oracle:

- Decision reasons name lifecycle provenance: superseding entries carry
  "supersedes an earlier memory" plus the recorded supersede reason, and
  temporary entries name their expiry.
- A moderate-score match on a superseding/temporary entry returns VERIFY
  selecting the current value, instead of RESTORE of an ambiguous set.
- `decision.context` is model-visible only. Confusable neighbours and
  abstention near misses move to `decision.diagnostic_context`, so
  adapters injecting context cannot leak them.
- On abstention, a bounded lifecycle-evidence lookup (same scopes and
  visibility filter, injected clock, restore-threshold relevance bar)
  names expiry/supersession when a relevant memory is no longer valid,
  without attaching the stale value to the decision.

The twelve-case oracle, denominator and confidence bands are unchanged;
only the strict-xfail markers were removed as the cases genuinely pass.
