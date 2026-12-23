# Multi-tenant mode

Hosted deployments serve many tenants from one process. This page states
what isolation already existed, what #25 added, and — just as important —
what is **not** guaranteed.

## What already existed (in-process)

- `Memory.scoped(user_id=..., session_id=...)` views stamp tenant identity
  on writes and filter reads **before scoring**, so a decision computed
  over another tenant's memories cannot leak through `decision.response`.
  Writes never widen; identity metadata cannot be spoofed through a view
  (identity keys are stripped and re-stamped); unscoped memories are
  invisible to user views by default. Authority bindings are tenant-scoped.
- `MultiAgentMemory` isolation modes (`ISOLATED` / `NAMESPACED` / `SHARED`).
- The retriever never serves a filtered result from the query cache to an
  unfiltered (or differently filtered) caller.

These are the right tool when one trusted process serves many users. They
are **not** a hosted boundary: anyone holding the `Memory` object can read
the whole store, and the REST API had a single shared API key over a
single store — one leaked key exposed every tenant.

## What #25 adds (hosted mode)

A `TenantRegistry` where each tenant gets its **own `Memory` instance and
store** — physical isolation, not a filter over shared rows — plus
tenant-aware REST routes with per-tenant API keys and rate limits.

```python
from agent_memory import TenantRegistry
from agent_memory.api.server import create_app

registry = TenantRegistry(persist_dir=".agent_memory", enable_embeddings=False)
registry.register("acme", api_key="...", rate_limit_per_minute=120)
registry.register("globex", api_key="...", backend="postgres", ...)  # per-tenant backend

app = create_app(tenants=registry)   # tenant routes only; no root surface
```

Routes (all under the tenant's own key, `X-API-Key` or `Bearer`):

| Route | Purpose |
|---|---|
| `POST /tenants/{id}/memories` | store |
| `GET /tenants/{id}/memories` | list |
| `GET /tenants/{id}/memories/{memory_id}` | get |
| `DELETE /tenants/{id}/memories/{memory_id}` | delete |
| `POST /tenants/{id}/memories/{memory_id}/archive` | archive |
| `POST /tenants/{id}/resolve` | decision |
| `GET /tenants/{id}/stats` | tenant-local stats |

### Isolation guarantees

- **Separate store per tenant.** Default collection is
  `tenant_{tenant_id}` (a separate SQLite file per tenant under the shared
  `persist_dir`); `persist_dir`, `collection_name`, `backend`, and every
  other `Memory` kwarg can be overridden per tenant, or a prebuilt
  `Memory` can be registered. There is no shared table to filter wrong.
- **Per-tenant keys, fail closed.** A request is authenticated against
  *that tenant's* key only (constant-time compare). Tenant A's key on
  tenant B's routes is `401`; the root API key grants no tenant access and
  a tenant key grants no root access; an unknown tenant is `404` and
  reveals nothing beyond "not here". Registering a tenant without a key
  raises unless unauthenticated mode was explicitly opted into.
- **Tenant ids are validated** (`[A-Za-z0-9][A-Za-z0-9_-]{0,63}`) at
  registration, because the id becomes part of the on-disk collection
  name — no path traversal through a crafted id.
- **No root surface by accident.** `create_app(tenants=registry)` without
  a root `api_key` registers only tenant routes: `/memories`, `/resolve`,
  `/stats`, and the dashboard do not exist. Passing a root key as well
  enables both surfaces with independent keys (existing single-tenant
  behaviour is unchanged when `tenants` is not passed).
- **Per-tenant rate limiting.** Fixed-window, per tenant, counted only
  after successful authentication (an unauthenticated flood cannot burn a
  tenant's quota). Over-limit requests get `429` with `Retry-After`.
  One tenant exhausting its quota does not affect another.

### Adversarial fixes in the in-process layer

Writing the cross-tenant tests surfaced two fail-open holes in
`MultiAgentMemory`, fixed here:

- `resolve(where=...)` used `setdefault`, so a caller-supplied filter
  **replaced** the isolation filter. It is now ANDed, matching
  `MemoryView` (and the new `stream_resolve`).
- `remember(metadata={"global": True})` broadcast to all agents without
  `global_memory=True`. Caller metadata can no longer set `global`;
  only the explicit flag can.

## Non-guarantees (read before hosting)

- **Rate limiting is in-process.** Multiple workers/replicas each keep
  their own counters, so the effective limit multiplies by worker count.
  Put a shared limiter (gateway/Redis) in front for hard quotas.
- **No default rate limit.** A tenant without `rate_limit_per_minute`
  (and no registry default) is unlimited — set one for hosted use.
- **Keys are bearer secrets, not identities.** For per-user identity use
  JWT/OIDC auth (#24, `docs/jwt-oidc-auth.md`): `oidc.tenant_claim` maps
  a verified token to its tenant's routes. Still no scopes/roles or
  audit log; terminate TLS in front of the API.
- **Registration is programmatic.** No admin API or env-var tenant
  config; tenants are declared in code at startup (fail-fast on bad
  config) and adding one means redeploying/restarting.
- **Stats/cleanup/consolidate:** tenant stats are tenant-local; there are
  no tenant cleanup/consolidate routes yet (run maintenance per tenant
  from your own job via the registry).

## Decisions flagged for review

1. Physical per-tenant stores as the hosted default, rather than scoped
   views over one shared store — stronger boundary, at the cost of one
   store/connection set per tenant.
2. Unknown tenant → `404`, wrong key → `401` (tenant ids are treated as
   non-secret; keys are the secret).
3. Rate-limit quota counted only for authenticated requests; no default
   limit unless configured.
4. Tenant-only mode removes the root routes entirely instead of leaving
   them behind a dummy key.
5. No env-var/admin-API tenant provisioning in this change.
