"""Tests for JWT/OIDC authentication (#24).

Tokens are minted with the ``cryptography`` library (dev extra) so the
stdlib-only verifier is pinned against an independent implementation.
No test touches the network: the JWKS fetcher and clock are injected.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

import pytest

cryptography = pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa  # noqa: E402

ISSUER = "https://idp.example.com"
AUDIENCE = "agent-memory-api"
NOW = 1_800_000_000  # fixed clock for unit tests


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def b64int(value: int) -> str:
    return b64url(value.to_bytes((value.bit_length() + 7) // 8, "big"))


@pytest.fixture(scope="module")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(scope="module")
def ec_key():
    return ec.generate_private_key(ec.SECP256R1())


def rsa_jwk(key, kid="rsa-1"):
    numbers = key.public_key().public_numbers()
    return {"kty": "RSA", "kid": kid, "use": "sig", "alg": "RS256",
            "n": b64int(numbers.n), "e": b64int(numbers.e)}


def ec_jwk(key, kid="ec-1"):
    numbers = key.public_key().public_numbers()
    return {"kty": "EC", "kid": kid, "use": "sig", "alg": "ES256",
            "crv": "P-256", "x": b64int(numbers.x), "y": b64int(numbers.y)}


def sign_rs256(key, claims, kid="rsa-1", header_extra=None):
    header = {"alg": "RS256", "typ": "JWT", "kid": kid, **(header_extra or {})}
    signing_input = f"{b64url(json.dumps(header).encode())}.{b64url(json.dumps(claims).encode())}"
    signature = key.sign(signing_input.encode(), padding.PKCS1v15(), hashes.SHA256())
    return f"{signing_input}.{b64url(signature)}"


def sign_es256(key, claims, kid="ec-1"):
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    header = {"alg": "ES256", "typ": "JWT", "kid": kid}
    signing_input = f"{b64url(json.dumps(header).encode())}.{b64url(json.dumps(claims).encode())}"
    der = key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{signing_input}.{b64url(raw)}"


def sign_hs256(secret: bytes, claims, kid=None):
    header = {"alg": "HS256", "typ": "JWT"}
    if kid:
        header["kid"] = kid
    signing_input = f"{b64url(json.dumps(header).encode())}.{b64url(json.dumps(claims).encode())}"
    signature = hmac.new(secret, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{b64url(signature)}"


def claims(**overrides):
    base = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-1",
            "exp": NOW + 3600, "iat": NOW - 10}
    base.update(overrides)
    return base


class FakeFetcher:
    """Injectable JWKS/discovery fetcher: url -> bytes, counts calls."""

    def __init__(self, jwks: dict, discovery_issuer: str = ISSUER):
        self.jwks = jwks
        self.discovery_issuer = discovery_issuer
        self.calls: list[str] = []
        self.fail = False

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if self.fail:
            raise OSError("network down")
        if url.endswith("/.well-known/openid-configuration"):
            return json.dumps({
                "issuer": self.discovery_issuer,
                "jwks_uri": f"{ISSUER}/.well-known/jwks.json",
            }).encode()
        return json.dumps(self.jwks).encode()


def make_verifier(rsa_key, clock=lambda: float(NOW), **config_kwargs):
    from agent_memory.api.auth import JwtVerifier, OidcConfig

    fetcher = config_kwargs.pop("fetcher", None) or FakeFetcher(
        {"keys": [rsa_jwk(rsa_key)]}
    )
    config = OidcConfig(
        issuer=ISSUER, audience=AUDIENCE, fetcher=fetcher, clock=clock,
        **config_kwargs,
    )
    return JwtVerifier(config), fetcher


# ---------------------------------------------------------------------------
# Config validation (fail fast at startup)
# ---------------------------------------------------------------------------

def test_config_rejects_empty_issuer_or_audience():
    from agent_memory.api.auth import OidcConfig

    with pytest.raises(ValueError):
        OidcConfig(issuer="", audience=AUDIENCE)
    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience="  ")


def test_config_rejects_http_issuer_unless_explicitly_allowed():
    from agent_memory.api.auth import OidcConfig

    with pytest.raises(ValueError, match="https"):
        OidcConfig(issuer="http://localhost:8080", audience=AUDIENCE)
    OidcConfig(issuer="http://localhost:8080", audience=AUDIENCE,
               allow_insecure_http=True)


def test_config_rejects_none_and_unknown_algorithms():
    from agent_memory.api.auth import OidcConfig

    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, algorithms=("none",))
    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, algorithms=("PS256",))
    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, algorithms=())


def test_config_hs_requires_secret_and_vice_versa():
    from agent_memory.api.auth import OidcConfig

    with pytest.raises(ValueError, match="hs_secret"):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, algorithms=("HS256",))
    with pytest.raises(ValueError, match="HS"):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, hs_secret=b"x" * 32)


def test_config_leeway_bounded():
    from agent_memory.api.auth import OidcConfig

    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, leeway_seconds=10_000)
    with pytest.raises(ValueError):
        OidcConfig(issuer=ISSUER, audience=AUDIENCE, leeway_seconds=-1)


# ---------------------------------------------------------------------------
# Verification: happy paths
# ---------------------------------------------------------------------------

def test_valid_rs256_token(rsa_key):
    verifier, fetcher = make_verifier(rsa_key)
    result = verifier.verify(sign_rs256(rsa_key, claims()))
    assert result["sub"] == "user-1"
    # discovery + jwks fetched once, then cached
    verifier.verify(sign_rs256(rsa_key, claims()))
    assert len(fetcher.calls) == 2


def test_valid_es256_token(ec_key):
    from agent_memory.api.auth import JwtVerifier, OidcConfig

    fetcher = FakeFetcher({"keys": [ec_jwk(ec_key)]})
    config = OidcConfig(issuer=ISSUER, audience=AUDIENCE, fetcher=fetcher,
                        clock=lambda: float(NOW))
    assert JwtVerifier(config).verify(sign_es256(ec_key, claims()))["sub"] == "user-1"


def test_valid_hs256_token_with_configured_secret(rsa_key):
    verifier, _ = make_verifier(
        rsa_key, algorithms=("HS256",), hs_secret=b"s" * 32,
    )
    assert verifier.verify(sign_hs256(b"s" * 32, claims()))["sub"] == "user-1"


def test_audience_list_containing_expected(rsa_key):
    verifier, _ = make_verifier(rsa_key)
    token = sign_rs256(rsa_key, claims(aud=["other", AUDIENCE]))
    assert verifier.verify(token)["sub"] == "user-1"


def test_explicit_jwks_url_skips_discovery(rsa_key):
    verifier, fetcher = make_verifier(
        rsa_key, jwks_url=f"{ISSUER}/keys.json",
    )
    verifier.verify(sign_rs256(rsa_key, claims()))
    assert fetcher.calls == [f"{ISSUER}/keys.json"]


# ---------------------------------------------------------------------------
# Verification: fail closed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides", [
    {"exp": NOW - 3600},                                  # expired
    {"nbf": NOW + 3600},                                  # not yet valid
    {"iss": "https://evil.example.com"},                  # wrong issuer
    {"aud": "someone-else"},                              # wrong audience
    {"aud": ["a", "b"]},                                  # audience list miss
])
def test_claim_failures_rejected(rsa_key, overrides):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    with pytest.raises(AuthError):
        verifier.verify(sign_rs256(rsa_key, claims(**overrides)))


def test_missing_exp_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    payload = claims()
    del payload["exp"]
    with pytest.raises(AuthError):
        verifier.verify(sign_rs256(rsa_key, payload))


def test_tampered_payload_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    head, _payload, signature = sign_rs256(rsa_key, claims()).split(".")
    forged = b64url(json.dumps(claims(sub="admin")).encode())
    with pytest.raises(AuthError):
        verifier.verify(f"{head}.{forged}.{signature}")


def test_wrong_signing_key_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    verifier, _ = make_verifier(rsa_key)
    with pytest.raises(AuthError):
        verifier.verify(sign_rs256(other, claims()))


def test_alg_none_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    header = b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    payload = b64url(json.dumps(claims()).encode())
    with pytest.raises(AuthError):
        verifier.verify(f"{header}.{payload}.")


def test_alg_not_in_allowlist_rejected(rsa_key):
    """RS384-signed token when only RS256 is allowed."""
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key, algorithms=("RS256",))
    header = {"alg": "RS384", "typ": "JWT", "kid": "rsa-1"}
    signing_input = (
        f"{b64url(json.dumps(header).encode())}."
        f"{b64url(json.dumps(claims()).encode())}"
    )
    signature = rsa_key.sign(
        signing_input.encode(), padding.PKCS1v15(), hashes.SHA384()
    )
    with pytest.raises(AuthError):
        verifier.verify(f"{signing_input}.{b64url(signature)}")


def test_hs_token_rejected_when_only_rs_configured(rsa_key):
    """Classic confusion: HMAC keyed with the RSA public key material."""
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    with pytest.raises(AuthError):
        verifier.verify(sign_hs256(b"public-key-bytes", claims(), kid="rsa-1"))


def test_malformed_tokens_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    for bad in ["", "abc", "a.b", "a.b.c.d", "!.!.!", "x" * 9000]:
        with pytest.raises(AuthError):
            verifier.verify(bad)


def test_wrong_typ_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, _ = make_verifier(rsa_key)
    token = sign_rs256(rsa_key, claims(), header_extra={"typ": "refresh"})
    with pytest.raises(AuthError):
        verifier.verify(token)


def test_leeway_rescues_slightly_expired(rsa_key):
    verifier, _ = make_verifier(rsa_key, leeway_seconds=60)
    token = sign_rs256(rsa_key, claims(exp=NOW - 30))
    assert verifier.verify(token)["sub"] == "user-1"


# ---------------------------------------------------------------------------
# JWKS cache / rotation / outage behaviour
# ---------------------------------------------------------------------------

def test_unknown_kid_triggers_refresh_and_rotation_works(rsa_key):
    verifier, fetcher = make_verifier(rsa_key)
    verifier.verify(sign_rs256(rsa_key, claims()))
    rotated = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    fetcher.jwks = {"keys": [rsa_jwk(rotated, kid="rsa-2")]}
    # Advance past the kid-miss refresh rate limit.
    verifier._config.clock = lambda: float(NOW + 120)
    token = sign_rs256(rotated, claims(exp=NOW + 7200), kid="rsa-2")
    assert verifier.verify(token)["sub"] == "user-1"


def test_kid_miss_refresh_is_rate_limited(rsa_key):
    from agent_memory.api.auth import AuthError

    verifier, fetcher = make_verifier(rsa_key)
    verifier.verify(sign_rs256(rsa_key, claims()))
    calls_after_warm = len(fetcher.calls)
    for _ in range(5):
        with pytest.raises(AuthError):
            verifier.verify(sign_rs256(rsa_key, claims(), kid="forged-kid"))
    # At most one extra JWKS fetch despite five forged kids.
    assert len(fetcher.calls) <= calls_after_warm + 1


def test_jwks_unreachable_without_cache_fails_closed(rsa_key):
    from agent_memory.api.auth import AuthError

    fetcher = FakeFetcher({"keys": [rsa_jwk(rsa_key)]})
    fetcher.fail = True
    verifier, _ = make_verifier(rsa_key, fetcher=fetcher)
    with pytest.raises(AuthError):
        verifier.verify(sign_rs256(rsa_key, claims()))


def test_stale_cache_served_during_idp_outage(rsa_key):
    now = [float(NOW)]
    verifier, fetcher = make_verifier(
        rsa_key, clock=lambda: now[0], cache_ttl_seconds=60,
    )
    token = sign_rs256(rsa_key, claims(exp=NOW + 100_000))
    verifier.verify(token)
    fetcher.fail = True
    now[0] = NOW + 3600  # past TTL, within max stale
    assert verifier.verify(token)["sub"] == "user-1"
    now[0] = NOW + 200_000  # beyond max stale (24 h default)
    from agent_memory.api.auth import AuthError

    with pytest.raises(AuthError):
        verifier.verify(token)


def test_discovery_issuer_mismatch_rejected(rsa_key):
    from agent_memory.api.auth import AuthError

    fetcher = FakeFetcher(
        {"keys": [rsa_jwk(rsa_key)]},
        discovery_issuer="https://other.example.com",
    )
    verifier, _ = make_verifier(rsa_key, fetcher=fetcher)
    with pytest.raises(AuthError):
        verifier.verify(sign_rs256(rsa_key, claims()))


# ---------------------------------------------------------------------------
# FastAPI integration
# ---------------------------------------------------------------------------

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


def live_claims(**overrides):
    now = int(time.time())
    base = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-1",
            "exp": now + 3600, "iat": now - 10}
    base.update(overrides)
    return base


def oidc_config(rsa_key, **kwargs):
    from agent_memory.api.auth import OidcConfig

    fetcher = FakeFetcher({"keys": [rsa_jwk(rsa_key)]})
    return OidcConfig(issuer=ISSUER, audience=AUDIENCE, fetcher=fetcher, **kwargs)


def test_oidc_only_app_needs_no_api_key(tmp_path, rsa_key):
    from agent_memory.api.server import create_app

    app = create_app(persist_dir=tmp_path, enable_embeddings=False,
                     oidc=oidc_config(rsa_key))
    token = sign_rs256(rsa_key, live_claims())
    with TestClient(app) as client:
        assert client.get("/stats").status_code == 401
        assert client.get(
            "/stats", headers={"Authorization": "Bearer garbage"}
        ).status_code == 401
        assert client.get(
            "/stats", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 200
        # X-API-Key is never parsed as a JWT.
        assert client.get(
            "/stats", headers={"X-API-Key": token}
        ).status_code == 401


def test_api_key_and_oidc_either_credential(tmp_path, rsa_key):
    from agent_memory.api.server import create_app

    app = create_app(persist_dir=tmp_path, enable_embeddings=False,
                     api_key="root-key", oidc=oidc_config(rsa_key))
    token = sign_rs256(rsa_key, live_claims())
    with TestClient(app) as client:
        assert client.get("/stats", headers={"X-API-Key": "root-key"}).status_code == 200
        assert client.get(
            "/stats", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 200
        assert client.get("/stats", headers={"X-API-Key": "wrong"}).status_code == 401


def test_allow_unauthenticated_with_oidc_is_config_error(tmp_path, rsa_key):
    from agent_memory.api.server import create_app

    with pytest.raises(ValueError, match="allow_unauthenticated"):
        create_app(persist_dir=tmp_path, enable_embeddings=False,
                   allow_unauthenticated=True, oidc=oidc_config(rsa_key))


def _tenant_app(tmp_path, rsa_key, *, jwt_only=False):
    from agent_memory.api.server import create_app
    from agent_memory.tenancy import TenantRegistry

    registry = TenantRegistry(persist_dir=tmp_path,
                              allow_unauthenticated=jwt_only)
    registry.register("acme", api_key=None if jwt_only else "acme-key",
                      enable_embeddings=False)
    registry.register("globex", api_key=None if jwt_only else "globex-key",
                      enable_embeddings=False)
    return create_app(tenants=registry,
                      oidc=oidc_config(rsa_key, tenant_claim="tenant_id"))


def test_tenant_claim_mapping(tmp_path, rsa_key):
    app = _tenant_app(tmp_path, rsa_key)
    acme = sign_rs256(rsa_key, live_claims(tenant_id="acme"))
    no_claim = sign_rs256(rsa_key, live_claims())
    with TestClient(app) as client:
        ok = {"Authorization": f"Bearer {acme}"}
        assert client.get("/tenants/acme/stats", headers=ok).status_code == 200
        # Tenant A's token on tenant B's routes: 401.
        assert client.get("/tenants/globex/stats", headers=ok).status_code == 401
        # Token without the tenant claim grants no tenant access.
        assert client.get(
            "/tenants/acme/stats",
            headers={"Authorization": f"Bearer {no_claim}"},
        ).status_code == 401
        # Tenant API key still works alongside JWT.
        assert client.get(
            "/tenants/acme/stats", headers={"X-API-Key": "acme-key"}
        ).status_code == 200
        assert client.get("/tenants/acme/stats").status_code == 401


def test_jwt_only_tenants_fail_closed(tmp_path, rsa_key):
    """Registry allow_unauthenticated + OIDC must not open tenant routes."""
    app = _tenant_app(tmp_path, rsa_key, jwt_only=True)
    acme = sign_rs256(rsa_key, live_claims(tenant_id="acme"))
    with TestClient(app) as client:
        assert client.get("/tenants/acme/stats").status_code == 401
        assert client.get(
            "/tenants/acme/stats",
            headers={"Authorization": f"Bearer {acme}"},
        ).status_code == 200
        # Tenant-only + OIDC mounts no root surface.
        assert client.get(
            "/stats", headers={"Authorization": f"Bearer {acme}"}
        ).status_code == 404


def test_tenant_scoped_token_grants_no_root_access(tmp_path, rsa_key):
    from agent_memory.api.server import create_app
    from agent_memory.tenancy import TenantRegistry

    registry = TenantRegistry(persist_dir=tmp_path)
    registry.register("acme", api_key="acme-key", enable_embeddings=False)
    # Root surface exists because a root api_key is configured; JWT root
    # access then works alongside it. Tenant-only + OIDC alone mounts no
    # root routes (see docs/jwt-oidc-auth.md decision 5).
    app = create_app(
        persist_dir=tmp_path, enable_embeddings=False, tenants=registry,
        api_key="root-key",
        oidc=oidc_config(rsa_key, tenant_claim="tenant_id"),
    )
    tenant_token = sign_rs256(rsa_key, live_claims(tenant_id="acme"))
    root_token = sign_rs256(rsa_key, live_claims())
    with TestClient(app) as client:
        assert client.get(
            "/stats", headers={"Authorization": f"Bearer {tenant_token}"}
        ).status_code == 401
        assert client.get(
            "/stats", headers={"Authorization": f"Bearer {root_token}"}
        ).status_code == 200
        assert client.get(
            "/tenants/acme/stats",
            headers={"Authorization": f"Bearer {root_token}"},
        ).status_code == 401


def test_oidc_from_env(monkeypatch):
    from agent_memory.api.server import _oidc_from_env

    monkeypatch.delenv("AGENT_MEMORY_OIDC_ISSUER", raising=False)
    monkeypatch.delenv("AGENT_MEMORY_OIDC_AUDIENCE", raising=False)
    assert _oidc_from_env() is None

    monkeypatch.setenv("AGENT_MEMORY_OIDC_ISSUER", ISSUER)
    with pytest.raises(ValueError, match="AUDIENCE"):
        _oidc_from_env()

    monkeypatch.setenv("AGENT_MEMORY_OIDC_AUDIENCE", AUDIENCE)
    monkeypatch.setenv("AGENT_MEMORY_OIDC_TENANT_CLAIM", "tenant_id")
    monkeypatch.setenv("AGENT_MEMORY_OIDC_ALGORITHMS", "RS256,ES256")
    config = _oidc_from_env()
    assert config is not None
    assert config.issuer == ISSUER
    assert config.tenant_claim == "tenant_id"
    assert config.algorithms == ("RS256", "ES256")


def test_rs384_and_es384_when_allowed(rsa_key):
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    from agent_memory.api.auth import JwtVerifier, OidcConfig

    ec384 = ec.generate_private_key(ec.SECP384R1())
    numbers = ec384.public_key().public_numbers()
    jwks = {"keys": [rsa_jwk(rsa_key), {
        "kty": "EC", "kid": "ec-384", "use": "sig", "crv": "P-384",
        "x": b64int(numbers.x), "y": b64int(numbers.y),
    }]}
    config = OidcConfig(
        issuer=ISSUER, audience=AUDIENCE, algorithms=("RS384", "ES384"),
        fetcher=FakeFetcher(jwks), clock=lambda: float(NOW),
    )
    verifier = JwtVerifier(config)

    header = {"alg": "RS384", "typ": "JWT", "kid": "rsa-1"}
    signing_input = (
        f"{b64url(json.dumps(header).encode())}."
        f"{b64url(json.dumps(claims()).encode())}"
    )
    signature = rsa_key.sign(
        signing_input.encode(), padding.PKCS1v15(), hashes.SHA384()
    )
    assert verifier.verify(f"{signing_input}.{b64url(signature)}")["sub"] == "user-1"

    header = {"alg": "ES384", "typ": "JWT", "kid": "ec-384"}
    signing_input = (
        f"{b64url(json.dumps(header).encode())}."
        f"{b64url(json.dumps(claims()).encode())}"
    )
    der = ec384.sign(signing_input.encode(), ec.ECDSA(hashes.SHA384()))
    r, s_val = decode_dss_signature(der)
    raw = r.to_bytes(48, "big") + s_val.to_bytes(48, "big")
    assert verifier.verify(f"{signing_input}.{b64url(raw)}")["sub"] == "user-1"
