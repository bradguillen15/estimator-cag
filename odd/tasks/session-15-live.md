# Session 15 live: production files, CI/CD and operation

Branch: `session-15/live` (stacked on `session-15/qa-fixes`). PR base: `session-15/qa-fixes`.
Reference: course repo, `origin/session_15..origin/session_15_live`.

## Decisions

- The course puts Caddy in front of Rails, which has a login. We have no login and every estimate is billed, so Caddy asks
  for a password (everything except `/health`).
- Our two layers with a contract are the UI (`client.ts`) and the API, not Rails and the API.
- Readiness: Postgres is required; Redis is only reported, because the caches degrade to a miss.
- Missing dependency = 503 (it was 500 or 502). An LLM failure stays 502.
- CI deploys with plain `ssh` and a pinned host key instead of a third-party action; off until `CD_ENABLED=true`.
- The restore runs in one transaction, so a failed one leaves the previous data.
- torch CPU build on Linux: the image no longer carries the GPU libraries.
- Not ported: everything of the Rails backend, and the GHCR personal token (the run's own token is enough here).

## Tasks

- [x] T1 Readiness probe, open to probes without token, hidden by the gateway; 503 mapping.
- [x] T2 UI and API contract test.
- [x] T3 `docker-compose.prod.yml`, `deploy/`, `scripts/deploy/`.
- [x] T4 CI: stacked PRs, images, gated deploy.
- [x] T5 Failure-mode fixtures with tests; deploy, CI/CD, runbook and scalability docs.
- [x] T6 Production stack run locally (Caddy with a local certificate): smoke test, readiness with Redis and Postgres down, dump and restore.
- [ ] Real deploy: needs the user's AWS account and a domain, and costs money.
