"""JWT / OIDC bearer authentication for the REST API (#24).

Resource-server verification only: tokens are issued by an external OIDC
provider and verified here against its JWKS. The implementation is
standard-library only — no new runtime dependency for the ``api`` extra.
RSA verification is PKCS#1 v1.5 via big-int ``pow``; ECDSA verification is
plain curve math; both operate exclusively on public values (public key,
signature, message), so non-constant-time arithmetic leaks no secret.
HMAC uses :func:`hmac.compare_digest`.

Fail-closed contract: every failure raises :class:`AuthError` with a
server-side reason; the HTTP layer returns one generic ``401`` so clients
get no oracle for which check failed. Design record: ``docs/jwt-oidc-auth.md``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from agent_memory.logging_config import get_logger

log = get_logger(__name__)

_MAX_TOKEN_BYTES = 8192
_MAX_JWKS_BYTES = 1_048_576
_FETCH_TIMEOUT_SECONDS = 5.0

_HASHES: dict[str, Callable[..., Any]] = {
    "256": hashlib.sha256,
    "384": hashlib.sha384,
    "512": hashlib.sha512,
}
# DigestInfo prefixes for RSA PKCS#1 v1.5 (RFC 8017 §9.2 notes).
_DIGEST_INFO_PREFIX: dict[str, bytes] = {
    "256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "512": bytes.fromhex("3051300d060960864801650304020305000440"),
}
# (p, a, b, gx, gy, n) for the NIST curves behind ES256 / ES384.
_CURVES: dict[str, tuple[int, int, int, int, int, int]] = {
    "P-256": (
        0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
        0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC,
        0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
        0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
        0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
        0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    ),
    "P-384": (
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF0000000000000000FFFFFFFF,
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF0000000000000000FFFFFFFC,
        0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF,
        0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7,
        0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F,
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973,
    ),
}
_ALG_CURVE = {"ES256": "P-256", "ES384": "P-384"}
_SUPPORTED_ALGORITHMS = frozenset(
    {"RS256", "RS384", "RS512", "ES256", "ES384", "HS256", "HS384", "HS512"}
)


class AuthError(Exception):
    """Token verification failed. Message is for server logs, not clients."""


def _default_fetcher(url: str) -> bytes:
    """Fetch *url* with timeout and size cap. Raises OSError on failure."""
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "agent-memory-sdk"}
    )
    with urllib.request.urlopen(request, timeout=_FETCH_TIMEOUT_SECONDS) as response:
        body: bytes = response.read(_MAX_JWKS_BYTES + 1)
    if len(body) > _MAX_JWKS_BYTES:
        raise OSError(f"response from {url} exceeds {_MAX_JWKS_BYTES} bytes")
    return body


@dataclass
class OidcConfig:
    """OIDC resource-server configuration for :func:`create_app`.

    ``issuer`` and ``audience`` are required and matched exactly.
    ``jwks_url`` overrides OIDC discovery. ``tenant_claim`` names the
    claim whose value must equal the ``{tenant_id}`` path segment for
    tenant routes (and whose presence scopes a token away from root
    routes). ``fetcher``/``clock`` are injectable for tests.
    """

    issuer: str
    audience: str
    jwks_url: str | None = None
    algorithms: tuple[str, ...] = ("RS256", "ES256")
    tenant_claim: str | None = None
    hs_secret: bytes | None = field(default=None, repr=False)
    leeway_seconds: float = 60.0
    cache_ttl_seconds: float = 3600.0
    max_stale_seconds: float = 86_400.0
    kid_miss_refresh_min_interval_seconds: float = 60.0
    allow_insecure_http: bool = False
    fetcher: Callable[[str], bytes] = field(default=_default_fetcher, repr=False)
    clock: Callable[[], float] = field(default=time.time, repr=False)

    def __post_init__(self) -> None:
        if not self.issuer or not self.issuer.strip():
            raise ValueError("oidc issuer must not be empty")
        if not self.audience or not self.audience.strip():
            raise ValueError("oidc audience must not be empty")
        self.issuer = self.issuer.rstrip("/")
        self._require_secure_url(self.issuer, "issuer")
        if self.jwks_url is not None:
            self._require_secure_url(self.jwks_url, "jwks_url")
        if not self.algorithms:
            raise ValueError("oidc algorithms must not be empty")
        unknown = set(self.algorithms) - _SUPPORTED_ALGORITHMS
        if unknown:
            raise ValueError(
                f"unsupported oidc algorithms {sorted(unknown)}; supported: "
                f"{sorted(_SUPPORTED_ALGORITHMS)} ('none' is never accepted)"
            )
        has_hs = any(alg.startswith("HS") for alg in self.algorithms)
        if has_hs and not self.hs_secret:
            raise ValueError(
                "HS* algorithms require hs_secret: symmetric keys are never "
                "taken from a public JWKS document"
            )
        if self.hs_secret and not has_hs:
            raise ValueError(
                "hs_secret is set but no HS* algorithm is allowed; add e.g. "
                "'HS256' to algorithms or drop the secret"
            )
        if not 0 <= self.leeway_seconds <= 300:
            raise ValueError("leeway_seconds must be between 0 and 300")
        if self.cache_ttl_seconds <= 0 or self.max_stale_seconds < 0:
            raise ValueError("cache_ttl_seconds must be > 0, max_stale_seconds >= 0")
        if self.tenant_claim is not None and not self.tenant_claim.strip():
            raise ValueError("tenant_claim must not be empty")

    def _require_secure_url(self, url: str, name: str) -> None:
        scheme = urlparse(url).scheme
        if scheme == "https":
            return
        if scheme == "http" and self.allow_insecure_http:
            return
        raise ValueError(
            f"oidc {name} must be an https URL (got {url!r}); set "
            "allow_insecure_http=True only for a trusted local dev IdP"
        )


def _b64url_decode(segment: str) -> bytes:
    if not segment:
        raise AuthError("empty token segment")
    padded = segment + "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (binascii.Error, ValueError, UnicodeEncodeError) as exc:
        raise AuthError("token segment is not valid base64url") from exc


def _b64url_int(value: Any) -> int:
    if not isinstance(value, str):
        raise AuthError("JWK numeric field is not a string")
    return int.from_bytes(_b64url_decode(value), "big")


def _verify_rsa(alg: str, jwk: dict[str, Any], signing_input: bytes, signature: bytes) -> None:
    n = _b64url_int(jwk.get("n"))
    e = _b64url_int(jwk.get("e"))
    if n.bit_length() < 2048:
        raise AuthError("RSA key is smaller than 2048 bits")
    if e < 3 or e % 2 == 0:
        raise AuthError("RSA public exponent is invalid")
    key_bytes = (n.bit_length() + 7) // 8
    if len(signature) != key_bytes:
        raise AuthError("RSA signature length does not match key size")
    digest = _HASHES[alg[2:]](signing_input).digest()
    expected_tail = _DIGEST_INFO_PREFIX[alg[2:]] + digest
    # EM = 0x00 || 0x01 || PS (0xFF…) || 0x00 || DigestInfo || H
    padding_len = key_bytes - len(expected_tail) - 3
    if padding_len < 8:
        raise AuthError("RSA key too small for algorithm")
    expected = b"\x00\x01" + b"\xff" * padding_len + b"\x00" + expected_tail
    recovered = pow(int.from_bytes(signature, "big"), e, n).to_bytes(key_bytes, "big")
    if not hmac.compare_digest(recovered, expected):
        raise AuthError("RSA signature verification failed")


def _ec_add(
    curve: tuple[int, int, int, int, int, int],
    point: tuple[int, int] | None,
    other: tuple[int, int] | None,
) -> tuple[int, int] | None:
    p, a, _b, _gx, _gy, _n = curve
    if point is None:
        return other
    if other is None:
        return point
    x1, y1 = point
    x2, y2 = other
    if x1 == x2 and (y1 + y2) % p == 0:
        return None  # point at infinity
    if point == other:
        slope = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        slope = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (slope * slope - x1 - x2) % p
    return x3, (slope * (x1 - x3) - y1) % p


def _ec_mul(
    curve: tuple[int, int, int, int, int, int],
    scalar: int,
    point: tuple[int, int],
) -> tuple[int, int] | None:
    result: tuple[int, int] | None = None
    addend: tuple[int, int] | None = point
    while scalar:
        if scalar & 1:
            result = _ec_add(curve, result, addend)
        addend = _ec_add(curve, addend, addend)
        scalar >>= 1
    return result


def _verify_ecdsa(
    alg: str, jwk: dict[str, Any], signing_input: bytes, signature: bytes
) -> None:
    curve_name = _ALG_CURVE[alg]
    if jwk.get("crv") != curve_name:
        raise AuthError(f"EC key curve does not match {alg}")
    curve = _CURVES[curve_name]
    p, a, b, gx, gy, n = curve
    x, y = _b64url_int(jwk.get("x")), _b64url_int(jwk.get("y"))
    if not (0 <= x < p and 0 <= y < p) or (y * y - (x * x * x + a * x + b)) % p != 0:
        raise AuthError("EC public key is not on the curve")
    coord_bytes = (p.bit_length() + 7) // 8
    if len(signature) != 2 * coord_bytes:
        raise AuthError("ECDSA signature length does not match curve")
    r = int.from_bytes(signature[:coord_bytes], "big")
    s = int.from_bytes(signature[coord_bytes:], "big")
    if not (1 <= r < n and 1 <= s < n):
        raise AuthError("ECDSA signature values out of range")
    digest = _HASHES[alg[2:]](signing_input).digest()
    # FIPS 186-4: truncate hash to the leftmost bitlen(n) bits.
    z = int.from_bytes(digest, "big") >> max(0, len(digest) * 8 - n.bit_length())
    w = pow(s, -1, n)
    point = _ec_add(
        curve,
        _ec_mul(curve, z * w % n, (gx, gy)),
        _ec_mul(curve, r * w % n, (x, y)),
    )
    if point is None or point[0] % n != r:
        raise AuthError("ECDSA signature verification failed")


class JwtVerifier:
    """Verifies bearer JWTs against an OIDC provider's JWKS (cached).

    Thread-safe. ``verify`` returns the claims dict or raises
    :class:`AuthError`; it never returns partially-validated claims.
    """

    def __init__(self, config: OidcConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._keys: dict[str, dict[str, Any]] = {}
        self._fetched_at: float | None = None
        self._last_kid_miss_refresh: float | None = None
        self._jwks_url: str | None = config.jwks_url

    # -- public ---------------------------------------------------------

    def verify(self, token: str) -> dict[str, Any]:
        if not token or len(token.encode("utf-8")) > _MAX_TOKEN_BYTES:
            raise AuthError("token missing or too large")
        parts = token.split(".")
        if len(parts) != 3:
            raise AuthError("token is not a three-segment JWT")
        header = self._decode_json(parts[0], "header")
        claims = self._decode_json(parts[1], "payload")
        signature = _b64url_decode(parts[2]) if parts[2] else b""
        signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")

        alg = header.get("alg")
        if alg not in self._config.algorithms:
            raise AuthError(f"algorithm {alg!r} is not in the allowlist")
        typ = header.get("typ")
        if typ is not None and str(typ).lower() not in ("jwt", "at+jwt"):
            raise AuthError(f"unexpected token typ {typ!r}")

        self._verify_signature(alg, header.get("kid"), signing_input, signature)
        self._verify_claims(claims)
        return claims

    # -- signature ------------------------------------------------------

    def _verify_signature(
        self, alg: str, kid: Any, signing_input: bytes, signature: bytes
    ) -> None:
        if alg.startswith("HS"):
            secret = self._config.hs_secret
            assert secret is not None  # enforced by OidcConfig validation
            expected = hmac.new(
                secret, signing_input, _HASHES[alg[2:]]
            ).digest()
            if not hmac.compare_digest(signature, expected):
                raise AuthError("HMAC signature verification failed")
            return
        jwk = self._key_for(kid)
        # Key-type/algorithm family must match: no confusion attacks.
        if alg.startswith("RS"):
            if jwk.get("kty") != "RSA":
                raise AuthError("RS* token presented with a non-RSA key")
            _verify_rsa(alg, jwk, signing_input, signature)
        else:  # ES*
            if jwk.get("kty") != "EC":
                raise AuthError("ES* token presented with a non-EC key")
            _verify_ecdsa(alg, jwk, signing_input, signature)

    def _key_for(self, kid: Any) -> dict[str, Any]:
        with self._lock:
            now = self._config.clock()
            fresh = (
                self._fetched_at is not None
                and now - self._fetched_at < self._config.cache_ttl_seconds
            )
            if not fresh:
                self._refresh_locked(now)
            key = self._select_key(kid)
            if key is not None:
                return key
            # Unknown kid: the IdP may have rotated keys. Refresh once,
            # rate-limited so forged kids cannot amplify fetch traffic.
            last = self._last_kid_miss_refresh
            if last is None or now - last >= (
                self._config.kid_miss_refresh_min_interval_seconds
            ):
                self._last_kid_miss_refresh = now
                self._refresh_locked(now)
                key = self._select_key(kid)
                if key is not None:
                    return key
            raise AuthError(f"no JWKS key for kid {kid!r}")

    def _select_key(self, kid: Any) -> dict[str, Any] | None:
        if isinstance(kid, str) and kid:
            return self._keys.get(kid)
        # Kid-less tokens are only unambiguous with a single signing key.
        if len(self._keys) == 1:
            return next(iter(self._keys.values()))
        return None

    def _refresh_locked(self, now: float) -> None:
        try:
            keys = self._fetch_keys()
        except (OSError, ValueError, AuthError) as exc:
            stale_age = None if self._fetched_at is None else now - self._fetched_at
            if (
                self._keys
                and stale_age is not None
                and stale_age <= self._config.max_stale_seconds
            ):
                log.warning(
                    "JWKS refresh failed (%s); serving stale cache aged %.0fs",
                    exc, stale_age,
                )
                return
            raise AuthError(f"JWKS unavailable: {exc}") from exc
        self._keys = keys
        self._fetched_at = now
        log.info("JWKS refreshed  keys=%d", len(keys))

    def _fetch_keys(self) -> dict[str, dict[str, Any]]:
        url = self._jwks_url or self._discover_jwks_url()
        document = json.loads(self._config.fetcher(url).decode("utf-8"))
        raw_keys = document.get("keys") if isinstance(document, dict) else None
        if not isinstance(raw_keys, list) or not raw_keys:
            raise AuthError("JWKS document has no keys")
        keys: dict[str, dict[str, Any]] = {}
        for jwk in raw_keys:
            if not isinstance(jwk, dict):
                continue
            if jwk.get("use") not in (None, "sig"):
                continue
            kid = jwk.get("kid")
            # Asymmetric keys only: an 'oct' key in a public JWKS is never
            # trusted as an HMAC secret.
            if jwk.get("kty") in ("RSA", "EC") and isinstance(kid, str) and kid:
                keys[kid] = jwk
        if not keys:
            raise AuthError("JWKS document has no usable RSA/EC signing keys")
        return keys

    def _discover_jwks_url(self) -> str:
        discovery_url = f"{self._config.issuer}/.well-known/openid-configuration"
        document = json.loads(
            self._config.fetcher(discovery_url).decode("utf-8")
        )
        if not isinstance(document, dict):
            raise AuthError("OIDC discovery document is not an object")
        if document.get("issuer") != self._config.issuer:
            raise AuthError(
                "OIDC discovery issuer does not match the configured issuer"
            )
        jwks_url = document.get("jwks_uri")
        if not isinstance(jwks_url, str) or not jwks_url:
            raise AuthError("OIDC discovery document has no jwks_uri")
        self._config._require_secure_url(jwks_url, "jwks_uri")
        self._jwks_url = jwks_url
        return jwks_url

    # -- claims ---------------------------------------------------------

    def _verify_claims(self, claims: dict[str, Any]) -> None:
        config = self._config
        if claims.get("iss") != config.issuer:
            raise AuthError("issuer mismatch")
        audience = claims.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        if config.audience not in audiences:
            raise AuthError("audience mismatch")
        now = config.clock()
        leeway = config.leeway_seconds
        exp = claims.get("exp")
        if not isinstance(exp, (int, float)) or isinstance(exp, bool):
            raise AuthError("exp claim is required and must be numeric")
        if now > exp + leeway:
            raise AuthError("token is expired")
        for name in ("nbf", "iat"):
            value = claims.get(name)
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise AuthError(f"{name} claim must be numeric")
            if value > now + leeway:
                raise AuthError(f"token is not yet valid ({name})")

    @staticmethod
    def _decode_json(segment: str, what: str) -> dict[str, Any]:
        try:
            decoded = json.loads(_b64url_decode(segment).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuthError(f"token {what} is not valid JSON") from exc
        if not isinstance(decoded, dict):
            raise AuthError(f"token {what} is not a JSON object")
        return decoded
