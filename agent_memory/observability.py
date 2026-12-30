"""Optional tracing/metrics seam — no hard dependency, no payload logging.

If opentelemetry-api is installed and the host app configured a provider,
spans are emitted; otherwise span() is a near-zero-cost no-op. Attributes
are bounded labels only (action, mode, counts) — never query/response text,
tenant ids, or memory ids.
"""
from __future__ import annotations

import hashlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

try:  # optional extra
    from opentelemetry import trace as _otel_trace
except Exception:  # pragma: no cover - exercised when extra absent
    _otel_trace = None  # type: ignore[assignment]

_ALLOWED_ATTRS = frozenset(
    {"action", "mode", "top_k", "candidates", "context_entries", "historical"}
)


def query_fingerprint(query: str) -> str:
    """Correlation without content: length + short hash, safe to log."""
    digest = hashlib.sha256(query.encode("utf-8", "replace")).hexdigest()[:8]
    return f"len={len(query)} sha={digest}"


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Generator[None, None, None]:
    if _otel_trace is None:
        yield
        return
    tracer = _otel_trace.get_tracer("agent_memory")
    safe = {k: v for k, v in (attributes or {}).items() if k in _ALLOWED_ATTRS}
    with tracer.start_as_current_span(name, attributes=safe):
        yield
