"""Multi-tenant hosted mode (#25): one store, key, and quota per tenant.

In-process isolation (`Memory.scoped()` views, `MultiAgentMemory`) keeps
users apart inside one trusted process, but it is not a hosted boundary:
anyone holding the ``Memory`` object can read the whole store. A
:class:`TenantRegistry` is the hosted boundary — each tenant gets its own
:class:`~agent_memory.manager.Memory` instance and store (physical
isolation, no shared table to filter wrong), its own API key, and its own
rate limit. The REST layer mounts tenant routes from a registry; see
``docs/multi-tenant.md`` for guarantees and non-guarantees.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_memory.logging_config import get_logger

if TYPE_CHECKING:
    from agent_memory.manager import Memory

log = get_logger(__name__)

# The tenant id becomes part of the on-disk collection name
# (``tenant_{id}.db``), so it must never carry path separators or dots.
_TENANT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def validate_tenant_id(tenant_id: str) -> str:
    """Return *tenant_id* if it is safe to embed in a collection name."""
    if not isinstance(tenant_id, str) or not _TENANT_ID.fullmatch(tenant_id):
        raise ValueError(
            f"invalid tenant_id {tenant_id!r}: must match "
            "[A-Za-z0-9][A-Za-z0-9_-]{0,63} (it becomes part of the "
            "on-disk collection name)"
        )
    return tenant_id


class FixedWindowRateLimiter:
    """Per-tenant fixed-window limiter (in-process; see docs).

    Thread-safe. ``limit_per_minute=None`` means unlimited — hosted
    deployments should set a limit. The clock is injectable for tests.
    """

    def __init__(
        self,
        limit_per_minute: int | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit_per_minute is not None and limit_per_minute <= 0:
            raise ValueError(
                f"rate limit must be positive or None, got {limit_per_minute!r}"
            )
        self._limit = limit_per_minute
        self._clock = clock
        self._lock = threading.Lock()
        self._window_start: float | None = None
        self._count = 0

    @property
    def limit_per_minute(self) -> int | None:
        return self._limit

    def allow(self) -> tuple[bool, float]:
        """``(True, 0.0)`` if allowed, else ``(False, retry_after_seconds)``."""
        if self._limit is None:
            return True, 0.0
        with self._lock:
            now = self._clock()
            if self._window_start is None or now - self._window_start >= 60.0:
                self._window_start = now
                self._count = 0
            if self._count >= self._limit:
                retry_after = 60.0 - (now - self._window_start)
                return False, max(retry_after, 0.0)
            self._count += 1
            return True, 0.0


@dataclass
class Tenant:
    """One registered tenant: its own store, key, and quota."""

    tenant_id: str
    memory: Memory
    api_key: str | None = field(default=None, repr=False)
    rate_limiter: FixedWindowRateLimiter = field(
        default_factory=lambda: FixedWindowRateLimiter(None)
    )


class TenantRegistry:
    """Registry of tenants for a hosted deployment.

    Registration is eager and fail-fast: a bad backend config or missing
    key raises at startup, not on the tenant's first request. Defaults
    given here (``persist_dir`` and any other ``Memory`` kwargs) apply to
    every tenant unless overridden at registration; the default
    collection is ``tenant_{tenant_id}`` so tenants sharing a
    ``persist_dir`` still get separate store files.

    Usage::

        registry = TenantRegistry(persist_dir=".agent_memory")
        registry.register("acme", api_key="...", rate_limit_per_minute=120)
        registry.register("globex", api_key="...", backend="postgres", ...)
        app = create_app(tenants=registry)
    """

    def __init__(
        self,
        *,
        persist_dir: str | Path = ".agent_memory",
        allow_unauthenticated: bool = False,
        default_rate_limit_per_minute: int | None = None,
        **default_memory_kwargs: Any,
    ) -> None:
        if default_rate_limit_per_minute is not None and (
            default_rate_limit_per_minute <= 0
        ):
            raise ValueError(
                "rate limit must be positive or None, got "
                f"{default_rate_limit_per_minute!r}"
            )
        self._persist_dir = persist_dir
        self._allow_unauthenticated = allow_unauthenticated
        self._default_rate_limit = default_rate_limit_per_minute
        self._default_memory_kwargs = default_memory_kwargs
        self._tenants: dict[str, Tenant] = {}
        self._lock = threading.Lock()

    @property
    def allow_unauthenticated(self) -> bool:
        return self._allow_unauthenticated

    def register(
        self,
        tenant_id: str,
        *,
        api_key: str | None = None,
        memory: Memory | None = None,
        rate_limit_per_minute: int | None = None,
        **memory_kwargs: Any,
    ) -> Tenant:
        """Register *tenant_id* with its own store, key, and quota.

        Pass a prebuilt ``memory`` or ``Memory`` kwargs (``backend``,
        ``persist_dir``, ``collection_name``, ...) for a per-tenant
        backend. Without an ``api_key`` registration raises, unless the
        registry was created with ``allow_unauthenticated=True``.
        """
        validate_tenant_id(tenant_id)
        if api_key is not None and not api_key.strip():
            raise ValueError(f"api_key for tenant {tenant_id!r} must not be empty")
        if api_key is None and not self._allow_unauthenticated:
            raise ValueError(
                f"api_key is required for tenant {tenant_id!r}. Pass one, or "
                "create the registry with allow_unauthenticated=True for a "
                "trusted local environment."
            )
        with self._lock:
            if tenant_id in self._tenants:
                raise ValueError(f"tenant {tenant_id!r} is already registered")
            if memory is None:
                memory = self._build_memory(tenant_id, memory_kwargs)
            tenant = Tenant(
                tenant_id=tenant_id,
                memory=memory,
                api_key=api_key,
                rate_limiter=FixedWindowRateLimiter(
                    rate_limit_per_minute
                    if rate_limit_per_minute is not None
                    else self._default_rate_limit
                ),
            )
            self._tenants[tenant_id] = tenant
        log.info(
            "tenant registered  tenant=%s  rate_limit=%s",
            tenant_id,
            tenant.rate_limiter.limit_per_minute,
        )
        return tenant

    def _build_memory(
        self, tenant_id: str, overrides: dict[str, Any]
    ) -> Memory:
        from agent_memory.manager import Memory

        kwargs: dict[str, Any] = {
            "persist_dir": self._persist_dir,
            "collection_name": f"tenant_{tenant_id}",
            **self._default_memory_kwargs,
            **overrides,
        }
        return Memory(**kwargs)

    def get(self, tenant_id: str) -> Tenant | None:
        return self._tenants.get(tenant_id)

    def tenant_ids(self) -> list[str]:
        return sorted(self._tenants)

    def __contains__(self, tenant_id: object) -> bool:
        return tenant_id in self._tenants

    def __len__(self) -> int:
        return len(self._tenants)
