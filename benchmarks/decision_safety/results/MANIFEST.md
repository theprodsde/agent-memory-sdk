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

All three: every scored battery passed the negative control (4/4 caught),
coverage 1.0 on scored batteries, `point_in_time` reported `unsupported`
(15/15 planned ops in the unsupported bucket, coverage `null`).

## Historical (outside validator scope)

None. The previous semantic artifacts were pre-contract and had not been
rerun against the shared-store `MemoryView` architecture; they have been
replaced by the regenerated current artifacts above rather than kept as
historical records. If a future artifact cannot be regenerated (e.g. an
external adapter whose maintainers have not confirmed a configuration),
list it here as historical with that reason instead of leaving it
unaccounted.
