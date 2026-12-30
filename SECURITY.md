# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.2.x (latest published) | ✅ |
| `main` (unreleased) | Fixes land here first |
| < 0.2 | ❌ |

Fixes land on `main` first and ship in the next release; there is no
separate security branch while the project is pre-1.0.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

- Preferred: GitHub private vulnerability reporting —
  [Report a vulnerability](https://github.com/theprodsde/agent-memory-sdk/security/advisories/new)
- Or email **theprodsde@gmail.com** with `[security]` in the subject.

Include: affected version/commit, a minimal reproduction, and the
impact you observed. You should get an acknowledgement within a few
days. Please give a reasonable window to fix before public disclosure;
credit is given in the changelog unless you ask otherwise.

## Scope notes (known design limits, not vulnerabilities)

- **Actor identity is declared, not authenticated.** Temporal-authority
  rules check who a write *claims* to be; put your own auth in front
  (JWT/OIDC support is included for the REST API).
- **Scale backends are beta.** pgvector, Qdrant, Redis VSS,
  Elasticsearch/OpenSearch and SQLite sharding are tested against
  fake/in-memory clients, not live clusters yet.
- Memory content is agent knowledge with TTL/decay/confidence, not a
  system of record; do not store secrets in memories.
