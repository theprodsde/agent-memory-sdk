# Results manifest — validator scope

Every artifact in this directory is named here. **Current** artifacts were
regenerated under the current result contract (fixed planned-workload
denominator, quarantined/unevaluable accounting, mandatory negative
control) and validate with
`benchmarks.competitive.validate_result.validate_result`. Anything
pre-contract would be listed as **historical** with the reason it cannot be
regenerated here, and is explicitly outside validator scope — never
silently excluded.

## Current (validate against the contract)

| Artifact | Config | Regenerated |
|---|---|---|
| `agent_memory.lexical.json` (+ `.raw.json`) | BM25 only, embeddings disabled, gate 0.70 | yes — deterministic builtin adapter |
| `agent_memory.semantic.json` (+ `.raw.json`) | hybrid fastembed `bge-small-en-v1.5`, gate 0.70 | yes |
| `agent_memory.semantic-gate045.json` (+ `.raw.json`) | hybrid, gate 0.45 | yes |

All three: every battery summary carries stage attribution and the
artifact records declared `expected_behaviour`; every battery is scored (no unsupported ops — `point_in_time`
became scored when the SDK gained validity intervals and an `as_of` read
path), every battery passed the negative control (5/5 caught), and
coverage is 1.0.

## Protocol labels and workload accounting

Current artifacts carry `schema_version: "1.1"` and
`metrics.decision_safety.suite_version: "v5"` (pre-contract artifacts were
schema 1.0). The validator rejects a `decision_safety` block without the
`suite_version` label, so regenerated results cannot lose it silently.

Planned workload, coverage, and quality are reported separately. Execution
is identical across the three configs:

| Planned ops | Executed | Unsupported | Timed out | Failed | Unevaluable | Coverage (supported) |
|---|---|---|---|---|---|---|
| 244 | 244 | 0 | 0 | 0 | 0 | 1.0 |

v3 expanded the batteries 114 → 215 ops; v4 changes the ttl inspect assertion to per-kind counts (raw_turns / canonical_facts / retained_records); v5 adds the `temporal_authority` battery (29 ops, henrygers' case from mem0ai/mem0#7453) and a fifth negative control. Rates across suite versions are not directly comparable.

Quality metrics in `REPORT.md` and the artifacts cover completed checks
only. Do not compare them against pre-1.1 runs without this coverage
context: earlier artifacts had no fixed planned-workload denominator, so
their quality numbers silently excluded operations that never ran.

## Historical (outside validator scope)

None. The previous semantic artifacts were pre-contract and had not been
rerun against the shared-store `MemoryView` architecture; they have been
replaced by the regenerated current artifacts above rather than kept as
historical records. If a future artifact cannot be regenerated (e.g. an
external adapter whose maintainers have not confirmed a configuration),
list it here as historical with that reason instead of leaving it
unaccounted.
