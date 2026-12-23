# JWT / OIDC authentication for the REST API (#24)

Design-first record, written before the implementation. API-key auth already
ships (root `X-API-Key`/`Bearer`, per-tenant keys in #25); this adds
standards-based bearer JWTs verified against an OIDC provider's JWKS, so a
hosted deployment can delegate identity to Auth0 / Okta / Keycloak / Google /
Entra ID instead of distributing shared secrets.

## Requirements

1. **Fail closed, always.** No token, malformed token, bad signature, wrong
   issuer/audience, expired/not-yet-valid, unknown `kid`, unreachable JWKS
   with no usable cache → `401`. There is no fallback to unauthenticated.
2. **No new runtime dependency.** The `api` extra is `fastapi + uvicorn +
   httpx`; adding PyJWT[crypto] would pull a compiled dependency into every
   install for ~200 lines of verification. RS256/384/512, ES256/384 and
   HS256/384/512 verification are implementable with the standard library
   (`hashlib`, `hmac`, big-int `pow` for RSA, plain EC point math for
   ECDSA — verification uses only public values, so non-constant-time math
   leaks nothing secret). JWKS/discovery fetching uses `urllib` with
   https-only, timeout and response-size caps. `cryptography` is added to
   the **dev** extra only, so tests can mint real keys/tokens.
3. **Algorithm allowlist, no confusion.** Default `("RS256", "ES256")`.
   `none` is never accepted. The token's `alg` must be in the configured
   allowlist *and* match the selected key's type (`RSA`↔RS*, `EC`↔ES*), so
   an RSA public key can never be reinterpreted as an HMAC secret. HS* is
   accepted only when a shared secret is explicitly configured, never from
   a JWKS document (a public JWKS must not carry `oct` keys we trust).
4. **Claims:** `iss` exact match with the configured issuer, `aud` must
   contain the configured audience (string or list), `exp` required and in
   the future, `nbf`/`iat` honoured when present, bounded clock leeway
   (default 60 s, capped at 300 s), `typ` if present must be `JWT`/`at+jwt`,
   token size capped (8 KiB). Rejection reasons are logged server-side;
   clients get one generic `401` (no oracle for which check failed).
5. **JWKS handling:** resolve via OIDC discovery
   (`{issuer}/.well-known/openid-configuration`, whose `issuer` must match
   the configured one exactly) or an explicit `jwks_url`. Cache with TTL
   (default 1 h). An unknown `kid` triggers one refresh, rate-limited
   (default ≥60 s between kid-miss refreshes) so forged tokens cannot
   amplify into JWKS fetch floods. If a refresh fails, a stale cache may
   be served up to `max_stale_seconds` (default 24 h) with a warning —
   an IdP hiccup must not take the API down, and a key the IdP rotated
   *out* stops working at the latest when the stale bound passes or a
   refresh succeeds. No cache + fetch failure → `401` (fail closed).
   Plain `http://` issuer/JWKS URLs are rejected unless
   `allow_insecure_http=True` is set explicitly (local dev IdP).
6. **Coexistence with API keys.** `create_app(oidc=...)` alone is sufficient
   auth (no root API key needed). With both `api_key` and `oidc`, either
   credential is accepted on root routes (migration path). A JWT is only
   read from `Authorization: Bearer …`; `X-API-Key` is never parsed as a
   JWT. `allow_unauthenticated=True` together with `oidc` is a
   configuration error (ambiguous intent), raised at startup.
7. **Tenant claim mapping (#25 fit).** With `oidc.tenant_claim` set (e.g.
   `"tenant_id"`, or a namespaced claim like
   `"https://example.com/tenant_id"`), a valid JWT whose claim equals the
   `{tenant_id}` in the path authenticates that tenant's routes, in
   addition to the tenant's own API key. A JWT for tenant A on tenant B's
   routes is `401`; a JWT without the claim grants no tenant access. When
   OIDC is configured, a tenant registered without an API key (registry
   `allow_unauthenticated=True`, the JWT-only tenant setup) still requires
   a matching JWT — configuring OIDC must never silently open tenant
   routes. Rate limiting is unchanged: counted after authentication.
8. **Env configuration** for `agent-memory-api`:
   `AGENT_MEMORY_OIDC_ISSUER`, `AGENT_MEMORY_OIDC_AUDIENCE` (both required
   together — one without the other fails startup),
   `AGENT_MEMORY_OIDC_JWKS_URL`, `AGENT_MEMORY_OIDC_TENANT_CLAIM`,
   `AGENT_MEMORY_OIDC_ALGORITHMS` (comma-separated).
9. **Testability:** clock and JWKS fetcher are injectable; no test needs
   the network. Tests mint tokens with the `cryptography` library (dev
   extra only), so verification is pinned against an independent
   implementation, never against our own signing code.
10. **Tenant-scoped tokens never grant root access.** When `tenant_claim`
    is configured, a token carrying that claim is scoped to that tenant
    and is rejected on root routes; root JWT access requires a token
    without the tenant claim. Without `tenant_claim`, a JWT is a
    root-surface credential only and grants no tenant access.

## Non-goals / non-guarantees

- No token issuance, login flow, refresh, or session management — this is
  a resource server; the IdP owns identity.
- No scope/role authorization yet: any valid token for the audience (and
  tenant, where applicable) has full access to that surface. Scopes are a
  follow-up, not silently implied.
- No revocation/introspection: a token is valid until `exp`; keep IdP
  token lifetimes short. JWKS stale-serving (above) extends a rotated-out
  key's life only while the IdP is unreachable, bounded by
  `max_stale_seconds`.
- PS256/EdDSA are not supported (stdlib has no RSA-PSS/Ed25519 verify
  without hand-rolling considerably more); an IdP offering only those
  needs a follow-up. RS256 is the default at every major provider.
- Verified claims are exposed on `request.state.auth_claims` for handlers
  and logging; the token itself is never logged.

## Decisions flagged for review

1. Stdlib-only verification instead of PyJWT[crypto] — zero new runtime
   deps, at the cost of owning ~200 lines of well-specified crypto
   *verification* (no signing, no secrets). Pinned by RFC vectors + real
   `cryptography`-minted tokens in tests.
2. Either-credential semantics when API key and OIDC are both configured
   (migration), rather than OIDC replacing the key.
3. Stale JWKS serving on refresh failure (bounded), rather than failing
   every request during an IdP outage.
4. Tenant JWT auth is additive to per-tenant keys; JWT-only tenants use
   `TenantRegistry(allow_unauthenticated=True)` + `create_app(oidc=...)`,
   and OIDC configuration makes tenant routes fail closed regardless.
5. Tenant-only hosting (`tenants=` with no root `api_key`) mounts no root
   routes even when OIDC is configured for tenant tokens — adding tenant
   JWT auth must not conjure a root surface. Root JWT access in a
   multi-tenant deployment requires also configuring a root `api_key`
   (either credential then works on root routes); in single-tenant mode
   OIDC alone enables and protects the root surface.
