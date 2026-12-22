"""Multi-tenant hosted mode (#25): per-tenant stores, keys, rate limits.

The question every test asks: can tenant A read, write, delete, or exhaust
tenant B — through the registry, the REST routes, or metadata spoofing?
Cross-tenant access must fail closed.
"""

from __future__ import annotations

import pytest

from agent_memory.manager import Memory
from agent_memory.models import MemoryAction
from agent_memory.multiagent import IsolationMode, MultiAgentMemory
from agent_memory.tenancy import FixedWindowRateLimiter, TenantRegistry

try:
    import httpx  # noqa: F401 — transitive dep of TestClient
    from fastapi.testclient import TestClient

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

requires_fastapi = pytest.mark.skipif(
    not FASTAPI_AVAILABLE, reason="fastapi or httpx not installed"
)


def _registry(tmp_path, **kwargs) -> TenantRegistry:
    return TenantRegistry(
        persist_dir=tmp_path / "tenants", enable_embeddings=False, **kwargs
    )


# --- registry ------------------------------------------------------------------


def test_each_tenant_gets_a_separate_store(tmp_path) -> None:
    registry = _registry(tmp_path)
    acme = registry.register("acme", api_key="acme-key")
    globex = registry.register("globex", api_key="globex-key")

    acme.memory.remember("Which seat do I prefer?", "Window seat")

    assert globex.memory.list() == []
    assert globex.memory.resolve("Which seat do I prefer?").action == MemoryAction.NONE
    assert (tmp_path / "tenants" / "tenant_acme.db").exists()
    assert (tmp_path / "tenants" / "tenant_globex.db").exists()
    assert registry.tenant_ids() == ["acme", "globex"]


@pytest.mark.parametrize(
    "tenant_id",
    ["../etc", "a/b", "", "-leading", "has space", "a.db", "x" * 65, "a\\b"],
)
def test_invalid_tenant_ids_are_rejected(tmp_path, tenant_id: str) -> None:
    registry = _registry(tmp_path)
    with pytest.raises(ValueError, match="tenant_id"):
        registry.register(tenant_id, api_key="key")


def test_duplicate_tenant_registration_is_rejected(tmp_path) -> None:
    registry = _registry(tmp_path)
    registry.register("acme", api_key="key-1")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("acme", api_key="key-2")


def test_tenant_without_api_key_is_rejected_by_default(tmp_path) -> None:
    registry = _registry(tmp_path)
    with pytest.raises(ValueError, match="api_key"):
        registry.register("acme")
    with pytest.raises(ValueError, match="api_key"):
        registry.register("acme", api_key="  ")


def test_unauthenticated_tenants_need_explicit_opt_in(tmp_path) -> None:
    registry = _registry(tmp_path, allow_unauthenticated=True)
    tenant = registry.register("acme")
    assert tenant.api_key is None


def test_per_tenant_memory_kwargs_override_defaults(tmp_path) -> None:
    registry = _registry(tmp_path)
    tenant = registry.register(
        "acme",
        api_key="key",
        persist_dir=tmp_path / "elsewhere",
        collection_name="custom_collection",
    )
    tenant.memory.remember("q", "a")
    assert (tmp_path / "elsewhere" / "custom_collection.db").exists()


def test_prebuilt_memory_can_be_registered(tmp_path) -> None:
    registry = _registry(tmp_path)
    memory = Memory(persist_dir=tmp_path / "prebuilt", enable_embeddings=False)
    tenant = registry.register("acme", api_key="key", memory=memory)
    assert tenant.memory is memory


def test_api_key_is_not_in_tenant_repr(tmp_path) -> None:
    registry = _registry(tmp_path)
    tenant = registry.register("acme", api_key="super-secret-key")
    assert "super-secret-key" not in repr(tenant)


# --- rate limiter ----------------------------------------------------------------


def test_rate_limiter_fixed_window() -> None:
    now = [1000.0]
    limiter = FixedWindowRateLimiter(2, clock=lambda: now[0])

    assert limiter.allow() == (True, 0.0)
    assert limiter.allow() == (True, 0.0)
    allowed, retry_after = limiter.allow()
    assert allowed is False
    assert 0 < retry_after <= 60

    now[0] += 61
    assert limiter.allow() == (True, 0.0)


def test_rate_limiter_unlimited_when_no_limit() -> None:
    limiter = FixedWindowRateLimiter(None)
    for _ in range(100):
        assert limiter.allow() == (True, 0.0)


def test_rate_limiter_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match="rate limit"):
        FixedWindowRateLimiter(0)


# --- REST tenant routes ------------------------------------------------------------


@pytest.fixture()
def tenant_client(tmp_path):
    from agent_memory.api.server import create_app

    registry = _registry(tmp_path)
    registry.register("acme", api_key="acme-key")
    registry.register("globex", api_key="globex-key")
    app = create_app(tenants=registry)
    with TestClient(app) as client:
        yield client


def _acme() -> dict[str, str]:
    return {"X-API-Key": "acme-key"}


def _globex() -> dict[str, str]:
    return {"X-API-Key": "globex-key"}


@requires_fastapi
def test_tenant_crud_and_resolve_are_isolated(tenant_client) -> None:
    created = tenant_client.post(
        "/tenants/acme/memories",
        headers=_acme(),
        json={"query": "Which seat do I prefer?", "response": "Window seat"},
    )
    assert created.status_code == 200
    memory_id = created.json()["id"]

    resolved = tenant_client.post(
        "/tenants/acme/resolve",
        headers=_acme(),
        json={"query": "Which seat do I prefer?"},
    )
    assert resolved.json()["response"] == "Window seat"

    # Globex sees none of it, by any route.
    assert tenant_client.get("/tenants/globex/memories", headers=_globex()).json()[
        "count"
    ] == 0
    assert (
        tenant_client.get(
            f"/tenants/globex/memories/{memory_id}", headers=_globex()
        ).status_code
        == 404
    )
    globex_resolve = tenant_client.post(
        "/tenants/globex/resolve",
        headers=_globex(),
        json={"query": "Which seat do I prefer?"},
    )
    assert globex_resolve.json()["action"] == "none"
    assert (
        tenant_client.delete(
            f"/tenants/globex/memories/{memory_id}", headers=_globex()
        ).status_code
        == 404
    )
    # Acme's memory survived globex's delete attempt.
    assert (
        tenant_client.get(
            f"/tenants/acme/memories/{memory_id}", headers=_acme()
        ).status_code
        == 200
    )


@requires_fastapi
def test_tenant_auth_fails_closed(tenant_client) -> None:
    # Missing key, wrong key, and the other tenant's key all fail.
    assert tenant_client.get("/tenants/acme/memories").status_code == 401
    assert (
        tenant_client.get(
            "/tenants/acme/memories", headers={"X-API-Key": "wrong"}
        ).status_code
        == 401
    )
    assert (
        tenant_client.get("/tenants/acme/memories", headers=_globex()).status_code
        == 401
    )
    # Unknown tenant: 404 regardless of key validity.
    assert (
        tenant_client.get("/tenants/nope/memories", headers=_acme()).status_code
        == 404
    )
    # Bearer form works.
    assert (
        tenant_client.get(
            "/tenants/acme/memories",
            headers={"Authorization": "Bearer acme-key"},
        ).status_code
        == 200
    )


@requires_fastapi
def test_tenant_only_app_has_no_root_surface(tenant_client) -> None:
    assert tenant_client.get("/stats", headers=_acme()).status_code == 404
    assert tenant_client.get("/memories", headers=_acme()).status_code == 404
    assert (
        tenant_client.post(
            "/resolve", headers=_acme(), json={"query": "x"}
        ).status_code
        == 404
    )
    assert tenant_client.get("/", headers=_acme()).status_code == 404


@requires_fastapi
def test_root_and_tenant_keys_do_not_cross(tmp_path) -> None:
    from agent_memory.api.server import create_app

    registry = _registry(tmp_path)
    registry.register("acme", api_key="acme-key")
    app = create_app(
        persist_dir=tmp_path / "root",
        api_key="root-key",
        tenants=registry,
        enable_embeddings=False,
    )
    with TestClient(app) as client:
        assert client.get("/stats", headers={"X-API-Key": "root-key"}).status_code == 200
        # Root key grants no tenant access; tenant key grants no root access.
        assert (
            client.get(
                "/tenants/acme/memories", headers={"X-API-Key": "root-key"}
            ).status_code
            == 401
        )
        assert client.get("/stats", headers=_acme()).status_code == 401
        assert client.get("/tenants/acme/memories", headers=_acme()).status_code == 200


@requires_fastapi
def test_empty_registry_is_rejected(tmp_path) -> None:
    from agent_memory.api.server import create_app

    with pytest.raises(ValueError, match="empty"):
        create_app(tenants=_registry(tmp_path))


@requires_fastapi
def test_per_tenant_rate_limit(tmp_path) -> None:
    from agent_memory.api.server import create_app

    registry = _registry(tmp_path)
    registry.register("acme", api_key="acme-key", rate_limit_per_minute=2)
    registry.register("globex", api_key="globex-key")
    app = create_app(tenants=registry)
    with TestClient(app) as client:
        # Unauthenticated requests do not burn the tenant's quota.
        for _ in range(5):
            assert (
                client.get(
                    "/tenants/acme/memories", headers={"X-API-Key": "wrong"}
                ).status_code
                == 401
            )
        assert client.get("/tenants/acme/memories", headers=_acme()).status_code == 200
        assert client.get("/tenants/acme/memories", headers=_acme()).status_code == 200
        limited = client.get("/tenants/acme/memories", headers=_acme())
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1
        # Another tenant is unaffected.
        assert client.get("/tenants/globex/memories", headers=_globex()).status_code == 200


@requires_fastapi
def test_metadata_spoofing_cannot_cross_tenants(tenant_client) -> None:
    tenant_client.post(
        "/tenants/acme/memories",
        headers=_acme(),
        json={
            "query": "Which seat do I prefer?",
            "response": "Window seat",
            "metadata": {"user_id": "globex", "shared": True, "global": True},
        },
    )
    globex_resolve = tenant_client.post(
        "/tenants/globex/resolve",
        headers=_globex(),
        json={"query": "Which seat do I prefer?"},
    )
    assert globex_resolve.json()["action"] == "none"
    assert tenant_client.get("/tenants/globex/memories", headers=_globex()).json()[
        "count"
    ] == 0


@requires_fastapi
def test_tenant_stats_are_tenant_local(tenant_client) -> None:
    tenant_client.post(
        "/tenants/acme/memories",
        headers=_acme(),
        json={"query": "q", "response": "a"},
    )
    acme_stats = tenant_client.get("/tenants/acme/stats", headers=_acme()).json()
    globex_stats = tenant_client.get("/tenants/globex/stats", headers=_globex()).json()
    assert acme_stats != globex_stats


# --- in-process adversarial fixes ---------------------------------------------------


def test_multiagent_resolve_caller_where_cannot_widen_isolation(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    agent_a = MultiAgentMemory(memory, agent_id="a", isolation=IsolationMode.ISOLATED)
    agent_b = MultiAgentMemory(memory, agent_id="b", isolation=IsolationMode.ISOLATED)
    agent_a.remember("Which seat do I prefer?", "Window seat")

    decision = agent_b.resolve(
        "Which seat do I prefer?", where=lambda entry: True
    )
    assert decision.action == MemoryAction.NONE
    assert all("Window" not in r.entry.response for r in decision.context)


def test_multiagent_metadata_global_spoof_does_not_broadcast(tmp_path) -> None:
    memory = Memory(persist_dir=tmp_path / "a", enable_embeddings=False)
    agent_a = MultiAgentMemory(memory, agent_id="a")  # NAMESPACED default
    agent_b = MultiAgentMemory(memory, agent_id="b")
    agent_a.remember(
        "Which seat do I prefer?", "Window seat", metadata={"global": True}
    )

    assert agent_b.list() == []
    assert agent_b.resolve("Which seat do I prefer?").action == MemoryAction.NONE

    # The explicit broadcast path still works.
    agent_a.broadcast("What is the refund window?", "30 days")
    assert "30 days" in " ".join(e.response for e in agent_b.list())
