from __future__ import annotations

import hmac
import math
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryAction

if TYPE_CHECKING:
    from agent_memory.api.auth import OidcConfig
    from agent_memory.tenancy import Tenant, TenantRegistry

log = get_logger(__name__)

try:
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import HTMLResponse, JSONResponse

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# ---------------------------------------------------------------------------
# Request / response schemas (Pydantic models, usable independently of FastAPI)
# ---------------------------------------------------------------------------


class RememberRequest(BaseModel):
    query: str
    response: str
    content: str | None = None
    type: str = "conversation"
    scope: str = "user"
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    requires_verification: bool = False
    ttl: str | int | float | None = None


class ResolveRequest(BaseModel):
    query: str
    mode: str = "auto"
    top_k: int = Field(default=3, ge=1, le=20)
    scope: list[str] | None = None
    enable_verify: bool = True


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    persist_dir: str | Path = ".agent_memory",
    collection_name: str = "agent_memories",
    backend: str = "sqlite",
    memory: Any | None = None,
    api_key: str | None = None,
    allow_unauthenticated: bool = False,
    tenants: TenantRegistry | None = None,
    oidc: OidcConfig | None = None,
    **memory_kwargs: Any,
) -> Any:
    """Create and return a FastAPI application backed by a Memory instance.

    Pass a pre-built ``memory`` to skip lifespan initialisation (useful in
    tests and scripts).  Without it, the store is created on startup.

    Multi-tenant hosted mode (#25): pass a
    :class:`~agent_memory.tenancy.TenantRegistry` as ``tenants`` to mount
    ``/tenants/{id}/...`` routes, each authenticated against that tenant's
    own key and rate limit over its own store. With ``tenants`` and no
    root ``api_key``, only tenant routes exist — no root surface. With
    both, the surfaces coexist with independent keys: the root key grants
    no tenant access and vice versa. See ``docs/multi-tenant.md``.

    JWT/OIDC auth (#24): pass an
    :class:`~agent_memory.api.auth.OidcConfig` as ``oidc`` to accept
    ``Authorization: Bearer <JWT>`` verified against the provider's JWKS.
    OIDC alone is sufficient authentication; with both ``api_key`` and
    ``oidc`` either credential is accepted on root routes. With
    ``oidc.tenant_claim`` set, a token whose claim equals the path tenant
    authenticates that tenant's routes and is scoped away from root
    routes. See ``docs/jwt-oidc-auth.md``.

    Requires: ``pip install agent-memory-sdk[api]``
    """
    if not FASTAPI_AVAILABLE:
        raise ImportError(
            "FastAPI server requires fastapi and uvicorn. "
            "Install with: pip install agent-memory-sdk[api]"
        )
    if tenants is not None and len(tenants) == 0:
        raise ValueError(
            "tenants registry is empty: register at least one tenant or "
            "omit tenants for single-tenant mode."
        )

    resolved_api_key = (
        api_key if api_key is not None else os.environ.get("AGENT_MEMORY_API_KEY")
    )
    if resolved_api_key is not None and not resolved_api_key.strip():
        raise ValueError("api_key must not be empty")
    if oidc is not None and allow_unauthenticated:
        raise ValueError(
            "allow_unauthenticated=True conflicts with oidc: configuring "
            "OIDC means authentication is required. Drop one of them."
        )
    if (
        resolved_api_key is None
        and oidc is None
        and not allow_unauthenticated
        and tenants is None
    ):
        raise ValueError(
            "REST API authentication is required. Pass api_key, set "
            "AGENT_MEMORY_API_KEY, pass oidc=OidcConfig(...), or explicitly "
            "set allow_unauthenticated=True for a trusted local development "
            "environment."
        )
    verifier = None
    if oidc is not None:
        from agent_memory.api.auth import JwtVerifier

        verifier = JwtVerifier(oidc)
    # Tenant-only hosting must not leave a root surface behind a dummy key.
    # OIDC alone does not enable root routes when tenants are configured
    # and no root credential exists: tenant-scoped tokens must not conjure
    # a root surface. Root JWT access needs a root api_key alongside, or
    # single-tenant mode (tenants=None).
    root_enabled = (
        resolved_api_key is not None or allow_unauthenticated or tenants is None
    )

    from agent_memory.manager import Memory

    # Pre-seed state when a ready-made Memory is provided so the app works
    # without a lifespan context (e.g. plain TestClient, scripts).
    _state: dict[str, Any] = {"memory": memory} if memory is not None else {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        if root_enabled and _state.get("memory") is None:
            _state["memory"] = Memory(
                persist_dir=persist_dir,
                collection_name=collection_name,
                backend=backend,
                **memory_kwargs,
            )
        yield
        if memory is None:  # only clear if we owned the store
            _state.clear()

    app = FastAPI(
        title="Agent Memory SDK",
        description=(
            "REST API for the Agent Memory SDK — store, retrieve, and manage "
            "persistent AI agent memory with replay/restore/verify decisions."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    def _supplied_key(request: Request) -> str:
        supplied = request.headers.get("x-api-key", "")
        authorization = request.headers.get("authorization", "")
        if not supplied and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        return str(supplied)

    def _bearer_token(request: Request) -> str:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            return str(authorization[7:].strip())
        return ""

    def _verified_claims(request: Request) -> dict[str, Any] | None:
        """Verified JWT claims from the Bearer header, or None.

        Failure reasons are logged server-side only; callers return one
        generic 401 so clients get no oracle for which check failed.
        """
        if verifier is None:
            return None
        token = _bearer_token(request)
        if not token:
            return None
        from agent_memory.api.auth import AuthError

        try:
            return verifier.verify(token)
        except AuthError as exc:
            log.warning("jwt auth rejected  reason=%s", exc)
            return None

    # Root middleware only when a root surface exists; tenant-only apps
    # authenticate in the tenant handler and root paths stay 404.
    if root_enabled and (resolved_api_key is not None or verifier is not None):

        @app.middleware("http")
        async def require_auth(request: Request, call_next: Any) -> Any:
            # Tenant routes authenticate in the handler (tenant key or
            # tenant-claim JWT); root credentials grant no tenant access.
            if tenants is not None and request.url.path.startswith("/tenants/"):
                return await call_next(request)
            if resolved_api_key is not None and hmac.compare_digest(
                _supplied_key(request).encode("utf-8"),
                resolved_api_key.encode("utf-8"),
            ):
                return await call_next(request)
            claims = _verified_claims(request)
            if claims is not None:
                # A tenant-scoped token never grants root access.
                tenant_claim = oidc.tenant_claim if oidc is not None else None
                if tenant_claim is None or tenant_claim not in claims:
                    request.state.auth_claims = claims
                    return await call_next(request)
                log.warning("tenant-scoped jwt rejected on root route")
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing credentials"},
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _mem() -> Memory:
        mem: Memory | None = _state.get("memory")  # type: ignore[assignment]
        if mem is None:  # pragma: no cover
            raise RuntimeError("Memory store not initialised")
        return mem

    def _decision_payload(decision: Any) -> dict[str, Any]:
        result: dict[str, Any] = {
            "action": decision.action.value,
            "confidence": decision.confidence,
            "reasons": decision.reasons,
            "scores": decision.scores,
        }
        if decision.action == MemoryAction.REPLAY and decision.memory:
            result["response"] = decision.memory.response
            result["memory_id"] = decision.memory.id
        elif decision.action in (MemoryAction.RESTORE, MemoryAction.VERIFY):
            result["context"] = [r.entry.to_dict() for r in decision.context]
        return result


    if root_enabled:
        # -----------------------------------------------------------------------
        # Dashboard
        # -----------------------------------------------------------------------

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def dashboard() -> str:
            from agent_memory.api.dashboard import render_dashboard

            return render_dashboard(_mem().stats())

        # -----------------------------------------------------------------------
        # Memory CRUD
        # -----------------------------------------------------------------------

        @app.post("/memories", summary="Store a new memory")
        async def remember(req: RememberRequest) -> dict[str, Any]:
            entry = _mem().remember(
                req.query,
                req.response,
                content=req.content,
                type=req.type,
                scope=req.scope,
                metadata=req.metadata,
                tags=req.tags,
                confidence=req.confidence,
                requires_verification=req.requires_verification,
                ttl=req.ttl,
            )
            return entry.to_dict()

        @app.get("/memories", summary="List stored memories")
        async def list_memories(
            limit: int = Query(100, ge=1, le=1000),
            offset: int = Query(0, ge=0),
            scope: list[str] | None = Query(None),
            include_archived: bool = False,
            type: str | None = None,
        ) -> dict[str, Any]:
            entries = _mem().list(
                limit=limit,
                offset=offset,
                scope=scope,
                include_archived=include_archived,
                type=type,
            )
            return {"entries": [e.to_dict() for e in entries], "count": len(entries)}

        @app.get("/memories/{memory_id}", summary="Get a memory by ID")
        async def get_memory(memory_id: str) -> dict[str, Any]:
            entry = _mem().get(memory_id)
            if not entry:
                raise HTTPException(status_code=404, detail="Memory not found")
            return entry.to_dict()

        @app.delete("/memories/{memory_id}", summary="Delete a memory")
        async def forget_memory(memory_id: str) -> dict[str, bool]:
            if not _mem().forget(memory_id):
                raise HTTPException(status_code=404, detail="Memory not found")
            return {"deleted": True}

        @app.post("/memories/{memory_id}/archive", summary="Archive a memory")
        async def archive_memory(memory_id: str) -> dict[str, Any]:
            entry = _mem().archive(memory_id)
            if not entry:
                raise HTTPException(status_code=404, detail="Memory not found")
            return entry.to_dict()

        # -----------------------------------------------------------------------
        # Decision endpoint
        # -----------------------------------------------------------------------

        @app.post("/resolve", summary="Resolve a query against stored memories")
        async def resolve(req: ResolveRequest) -> dict[str, Any]:
            decision = _mem().resolve(
                req.query,
                mode=req.mode,
                top_k=req.top_k,
                scope=req.scope,
                enable_verify=req.enable_verify,
            )
            return _decision_payload(decision)

        # -----------------------------------------------------------------------
        # Utility endpoints
        # -----------------------------------------------------------------------

        @app.get("/stats", summary="Aggregate memory statistics")
        async def stats() -> dict[str, Any]:
            return _mem().stats()

        @app.post("/cleanup", summary="Mark or delete expired memories")
        async def cleanup(delete: bool = False) -> dict[str, int]:
            return _mem().cleanup(delete=delete)

        @app.post("/consolidate", summary="Merge near-duplicate memories")
        async def consolidate(similarity_threshold: float = 0.95) -> dict[str, Any]:
            created = _mem().consolidate(similarity_threshold=similarity_threshold)
            return {
                "consolidated": len(created),
                "entries": [e.to_dict() for e in created],
            }

    # -----------------------------------------------------------------------
    # Tenant routes (#25): own store, own key, own quota per tenant.
    # Authentication and rate limiting fail closed; quota is counted only
    # after authentication so an unauthenticated flood cannot burn it.
    # -----------------------------------------------------------------------

    if tenants is not None:
        registry = tenants

        def _authorize_tenant(tenant_id: str, request: Request) -> Tenant:
            tenant = registry.get(tenant_id)
            if tenant is None:
                raise HTTPException(status_code=404, detail="Tenant not found")
            key_ok = tenant.api_key is not None and hmac.compare_digest(
                _supplied_key(request).encode("utf-8"),
                tenant.api_key.encode("utf-8"),
            )
            jwt_ok = False
            if not key_ok and oidc is not None and oidc.tenant_claim:
                claims = _verified_claims(request)
                if claims is not None and claims.get(oidc.tenant_claim) == tenant_id:
                    jwt_ok = True
                    request.state.auth_claims = claims
            # Fail closed: a tenant without an API key is only open in
            # explicit local mode (no key AND no OIDC configured). With
            # OIDC configured, JWT-only tenants still require a matching
            # tenant-claim token.
            auth_required = tenant.api_key is not None or oidc is not None
            if auth_required and not (key_ok or jwt_ok):
                log.warning("tenant auth rejected  tenant=%s", tenant_id)
                raise HTTPException(
                    status_code=401,
                    detail="Invalid or missing credentials",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            allowed, retry_after = tenant.rate_limiter.allow()
            if not allowed:
                log.warning("tenant rate limited  tenant=%s", tenant_id)
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for tenant",
                    headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
                )
            return tenant

        @app.post(
            "/tenants/{tenant_id}/memories", summary="Store a tenant memory"
        )
        async def tenant_remember(
            tenant_id: str, req: RememberRequest, request: Request
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            entry = tenant.memory.remember(
                req.query,
                req.response,
                content=req.content,
                type=req.type,
                scope=req.scope,
                metadata=req.metadata,
                tags=req.tags,
                confidence=req.confidence,
                requires_verification=req.requires_verification,
                ttl=req.ttl,
            )
            return entry.to_dict()

        @app.get("/tenants/{tenant_id}/memories", summary="List tenant memories")
        async def tenant_list_memories(
            tenant_id: str,
            request: Request,
            limit: int = Query(100, ge=1, le=1000),
            offset: int = Query(0, ge=0),
            scope: list[str] | None = Query(None),
            include_archived: bool = False,
            type: str | None = None,
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            entries = tenant.memory.list(
                limit=limit,
                offset=offset,
                scope=scope,
                include_archived=include_archived,
                type=type,
            )
            return {
                "entries": [e.to_dict() for e in entries],
                "count": len(entries),
            }

        @app.get(
            "/tenants/{tenant_id}/memories/{memory_id}",
            summary="Get a tenant memory by ID",
        )
        async def tenant_get_memory(
            tenant_id: str, memory_id: str, request: Request
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            entry = tenant.memory.get(memory_id)
            if not entry:
                raise HTTPException(status_code=404, detail="Memory not found")
            return entry.to_dict()

        @app.delete(
            "/tenants/{tenant_id}/memories/{memory_id}",
            summary="Delete a tenant memory",
        )
        async def tenant_forget_memory(
            tenant_id: str, memory_id: str, request: Request
        ) -> dict[str, bool]:
            tenant = _authorize_tenant(tenant_id, request)
            if not tenant.memory.forget(memory_id):
                raise HTTPException(status_code=404, detail="Memory not found")
            return {"deleted": True}

        @app.post(
            "/tenants/{tenant_id}/memories/{memory_id}/archive",
            summary="Archive a tenant memory",
        )
        async def tenant_archive_memory(
            tenant_id: str, memory_id: str, request: Request
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            entry = tenant.memory.archive(memory_id)
            if not entry:
                raise HTTPException(status_code=404, detail="Memory not found")
            return entry.to_dict()

        @app.post(
            "/tenants/{tenant_id}/resolve",
            summary="Resolve a query against a tenant's memories",
        )
        async def tenant_resolve(
            tenant_id: str, req: ResolveRequest, request: Request
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            decision = tenant.memory.resolve(
                req.query,
                mode=req.mode,
                top_k=req.top_k,
                scope=req.scope,
                enable_verify=req.enable_verify,
            )
            return _decision_payload(decision)

        @app.get(
            "/tenants/{tenant_id}/stats", summary="Tenant memory statistics"
        )
        async def tenant_stats(
            tenant_id: str, request: Request
        ) -> dict[str, Any]:
            tenant = _authorize_tenant(tenant_id, request)
            return tenant.memory.stats()

    return app


def _oidc_from_env() -> OidcConfig | None:
    """Build OidcConfig from AGENT_MEMORY_OIDC_* env vars, or None.

    Issuer and audience are required together: setting exactly one is a
    startup error, never a silently half-configured auth setup.
    """
    issuer = os.environ.get("AGENT_MEMORY_OIDC_ISSUER")
    audience = os.environ.get("AGENT_MEMORY_OIDC_AUDIENCE")
    if not issuer and not audience:
        return None
    if not issuer or not audience:
        raise ValueError(
            "AGENT_MEMORY_OIDC_ISSUER and AGENT_MEMORY_OIDC_AUDIENCE must "
            "be set together"
        )
    from agent_memory.api.auth import OidcConfig

    algorithms_env = os.environ.get("AGENT_MEMORY_OIDC_ALGORITHMS", "")
    algorithms = tuple(
        part.strip() for part in algorithms_env.split(",") if part.strip()
    ) or ("RS256", "ES256")
    return OidcConfig(
        issuer=issuer,
        audience=audience,
        jwks_url=os.environ.get("AGENT_MEMORY_OIDC_JWKS_URL") or None,
        algorithms=algorithms,
        tenant_claim=os.environ.get("AGENT_MEMORY_OIDC_TENANT_CLAIM") or None,
    )


def main() -> None:
    """Entry point: ``agent-memory-api``."""
    try:
        import uvicorn
    except ImportError:
        raise ImportError(
            "Serving requires uvicorn. Install with: pip install agent-memory-sdk[api]"
        ) from None

    app = create_app(
        persist_dir=os.environ.get("AGENT_MEMORY_DIR", ".agent_memory"),
        collection_name=os.environ.get(
            "AGENT_MEMORY_COLLECTION", "agent_memories"
        ),
        backend=os.environ.get("AGENT_MEMORY_BACKEND", "sqlite"),
        api_key=os.environ.get("AGENT_MEMORY_API_KEY"),
        oidc=_oidc_from_env(),
    )
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
