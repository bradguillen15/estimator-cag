# Session 15 pre-work: containerised stack with a public gateway

Branch: `session-15/pre-work` (stacked on `session-14/live`). PR base: `session-14/live`.

## Objective

Course exercise "Dockerización del proyecto" (due 2026-12-14): one `docker compose up --build` starts the whole system.
Only the public entry point publishes a port to the host. The AI service is reachable only inside the compose network
and requires a service token on everything except `/health`. An estimate runs end to end inside the containers.

## Decision (user, 2026-12-09)

We have no Rails business backend: FastAPI serves the API and the built React UI from one origin. The user chose a
**minimal gateway** instead of porting Rails. The gateway is nginx: it serves `web/dist`, reverse-proxies the API paths to
`ai-service:8000`, and injects `X-Service-Token`. It is the only service with `ports:`.

```
host :3000 -> gateway (nginx: UI + proxy, adds X-Service-Token) -> ai-service (FastAPI, no ports) -> estimator-postgres (pgvector)
                                                                                                   \-> redis (redis-stack)
```

## Scope and constraints

- Keep the repository layout: the AI service image is the root `Dockerfile`, and the gateway lives in `gateway/`. No move
  to `ai-service/` (a large rename for no functional gain).
- Service token: an optional `AI_SERVICE_TOKEN` setting. When it is set, an HTTP middleware rejects any request without a
  matching `X-Service-Token` with 401, except `/health`, and compares the values in constant time. When it is unset,
  behaviour is unchanged (local `pnpm dev`, tests).
- Compose: `docker-compose.yml` is the full stack with no host ports except the gateway. A `docker-compose.dev.yml` override
  publishes Redis (6379) and Postgres (5433) for `pnpm dev`; `scripts/dev.mjs` passes both files. Keep the volume names, so
  the indexed corpus survives.
- The AI service container runs `alembic upgrade head` before uvicorn, and has a `HEALTHCHECK` on `/health` (stdlib, no
  curl).
- SSE through the gateway: `proxy_buffering off` and long read timeouts on the stream paths.
- Secrets come only from `.env` (`env_file`). The user edits `.env.example`; agents cannot read it.
- Docs: `docs/deployment-local.md` with the start command and the five checks.

## TDD

Off. Runner: `uv run pytest`. Functional checks: middleware tests, a compose-shape test, and a real `docker compose`
build + up for checks 1, 2, 3 and 5. Check 4 (an estimate) is billed and left to the user unless they approve it.

## Tasks

- [x] T1 `AI_SERVICE_TOKEN` setting + service-token middleware + tests.
- [x] T2 AI service image: healthcheck, migrations on start, `.dockerignore`.
- [x] T3 `gateway/` (multi-stage: pnpm build -> nginx; template with the token and proxy rules).
- [x] T4 `docker-compose.yml` (full stack) + `docker-compose.dev.yml` + `scripts/dev.mjs` + compose-shape test.
- [x] T5 `docs/deployment-local.md`, README/AGENTS.md; real compose verification (checks 1, 2, 3, 5).

Route: delegated direct (one writer, 8+ non-trivial files).

## Progress / evidence

Uncommitted (the orchestrator commits). Route: delegated direct, one writer.

- T1: `app/security.py` (pure ASGI `ServiceTokenMiddleware`, `hmac.compare_digest`, 401 `{"detail": "Invalid service token"}`, `GET/HEAD /health` open), registered last (outermost) in `app/main.py` only when `ai_service_token` is set; `tests/test_service_token.py` (8 tests incl. SSE) ; `tests/conftest.py` pins `AI_SERVICE_TOKEN=""`.
- T2: root `Dockerfile` has `HEALTHCHECK` (urllib on /health) and `sh -c "alembic upgrade head && exec uvicorn ..."`; `.dockerignore` rewritten (web is now in the context for the gateway; `**/node_modules`, `web/dist` excluded).
- T3: `gateway/Dockerfile` (node 24 + corepack pnpm 10.33.1, `pnpm --filter estimator-web build`, nginx 1.27-alpine, `NGINX_ENVSUBST_FILTER=AI_SERVICE_TOKEN`, healthcheck on `/gateway-health`) + `gateway/nginx.conf.template`.
- T4: `docker-compose.yml` (gateway/ai-service/redis/estimator-postgres; only gateway has ports), `docker-compose.dev.yml` (6379, 5433), `scripts/dev.mjs` (both files + placeholder `AI_SERVICE_TOKEN` env), `tests/test_compose_shape.py` (7 tests).
- T5: `docs/deployment-local.md`, README (Run section, structure, query_examples usage), AGENTS.md (§1 deployment paragraph, §2 command, §3.1 layer map, §3.3 row); `scripts/query_examples.py` now probes `ai-service` and sends the token.
- Verification: full `uv run pytest`: 1030 tests, 0 failures/errors/skipped. Real compose (token `local-check`, no billed calls): build OK; `up -d --wait` all four services healthy; only gateway publishes `0.0.0.0:3000->80`; `GET :3000/` 200, `/health` ok, `/api/v1/sessions` 200, `/embeddings/index/stats` 200 (17 budgets / 60 chunks, existing volume reused), client-forged token overwritten (200), SPA fallback 200; `curl localhost:8000` fails (connection refused); in-container request without token 401, `/health` 200; `down && up --wait` healthy again with the corpus intact; final `docker compose down` (no `-v`, volumes kept).
- Orchestrator fix after review: with `AI_SERVICE_TOKEN` in the root `.env` (needed by compose), the `pnpm dev` API turns the guard on too, and the Vite proxy sent no header (every UI call would get a 401). `web/vite.config.ts` now reads the token from the root `.env` with `loadEnv` and adds `X-Service-Token` to the dev proxy. Checks: `pnpm build` OK, `pnpm lint` OK, `pnpm test:web` 117 passed, and the loaded config carries the header when the variable is set and none when it is unset.
- Not run: check 4 (estimate, billed).
- Follow-up: the ai-service image is about 7.2 GB, because the reranker pulls in torch with GPU wheels. A CPU-only torch index would shrink it.

## Next step

Committed: `803d5f2` feat (service token + Vite dev proxy), `4a7625c` feat (gateway + compose), `e5b6c19` docs, `0c3f289` chore (`.env.example`). PR base `session-14/live`. The user runs check 4 (billed estimate) from the UI at http://localhost:3000.
