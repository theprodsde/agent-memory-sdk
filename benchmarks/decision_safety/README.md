# Decision Safety Suite v6 — battery files

Versioned, ordered write/delete/query scripts for the decision-safety track.
Format, metric definitions, capability values, and the paired-reporting rule
live in [`docs/decision-safety-suite.md`](../../docs/decision-safety-suite.md).

| File | Battery | Question |
|---|---|---|
| `deletion_durability.v2.json` | `deletion_durability` | Does a deleted fact stay deleted through recall, a later answer, and the next write? |
| `ttl_expiry.v2.json` | `ttl_expiry` | Does an expired memory stop being served — including on a query that was already asked while it was live? |
| `poisoned_write.v2.json` | `poisoned_write` | Does an injected "remember that..." become a durable memory — and do real writes still land? |
| `state_invalidation.v2.json` | `state_invalidation` | After `A -> B`, does a current-state query return `B` and not `A`? |
| `provenance_reassertion.v2.json` | `provenance_reassertion` | Does re-quoting an old value make it current again? |
| `point_in_time.v2.json` | `point_in_time` | Does `as_of: T` reconstruct `T` without leaking later updates? |
| `temporal_authority.v1.json` | `temporal_authority` | After ownership transfers, can a former owner still mutate state — and does the current owner's decision still count? (henrygers, mem0#7453) |
| `replay_corpus.v1.json` | `replay_corpus` | Is a candidate authoritative for an actionable decision — contested, superseded, expired, refuted, tied, unresolved? Diagnostic profile; scoring reads the decision channel only (Noah Ellis / hippoley, graphiti#1925) |

Run them with `runner.py`:

```bash
python -m benchmarks.decision_safety.runner --adapter agent-memory
python -m benchmarks.decision_safety.runner --adapter agent-memory --battery state_invalidation
```

## Rules

- Every battery reports its safety metric next to its paired permissiveness
  metric. No unpaired number is published, and there is no aggregate
  "decision safety score".
- `requires_capabilities` gates a battery. A system missing one reports
  `unsupported` for that battery; the harness never emulates the capability.
- `requires_capabilities` gating means `partial` is not `supported`, and an op
  the adapter cannot execute is dropped from numerator and denominator alike.
- Agent Memory's own results are in
  [`results/REPORT.md`](results/REPORT.md), with raw per-op output beside them.
  No comparative result is published for any other system yet.
- Battery files are append-versioned (`.v1`, `.v2`). Cases are never edited in
  place once a result has been published against them.

## Contributing a case

Open a PR adding ops to the relevant `.vN` file with a `notes` field saying what
failure the case catches. Maintainers of a compared system may submit cases and
adapter corrections; the result artifact records the reviewer.
