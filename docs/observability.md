# Observability

## Logging
Standard `logging`, root logger `agent_memory`, NullHandler by default
(library never configures handlers). Levels: DEBUG per-query
length/fingerprint + scores + latency, INFO lifecycle, WARNING degraded
mode, ERROR failures. Query/response text is never logged — only
`len=<n> sha=<8-hex>` fingerprint for correlation.

## Tracing (optional)
Yes for production services, no hard dependency for library users:
`pip install agent-memory-sdk[tracing]`, configure your OpenTelemetry
provider, `resolve()` emits `agent_memory.decide` span with bounded
attributes (mode, top_k, historical). Without the extra, span is no-op.
Decision explain/reasons remain the audit trace for *why* an action was
chosen; OTel traces *where time went* across services.

## Metrics
No bundled metrics server. Derive counters from decision action/reasons
in host app (bounded labels: action, mode); latency percentiles from
benchmark package / host histograms. Never label by query/tenant/memory id.
