# Local deployment (Docker Compose)

One command starts the whole system. Only the **gateway** publishes a port to the host (`3000`); the AI service, Postgres
and Redis are reachable only by service name inside the compose network.

```
host :3000 -> gateway (nginx: UI + reverse proxy, adds X-Service-Token)
                -> ai-service (FastAPI, no ports)
                     -> estimator-postgres (pgvector)
                     -> redis (redis-stack)
```

The gateway serves the built React UI and proxies the API paths (`/api/*`, `/health`, `/docs`, `/openapi.json`,
`/embeddings*`, `/search*`, `/estimate/*`) to `ai-service:8000`, adding the `X-Service-Token` header server-side (any
token sent by the browser is overwritten). The AI service rejects every request without that token with `401`, except
the two health probes; `GET /health/ready`, which checks Postgres and Redis, is only reachable inside the network.

## Start

```bash
cp .env.example .env     # then fill AI_SERVICE_TOKEN and the provider keys
docker compose up --build
```

Required variables (in `.env`, never committed):

| Variable | Why |
|---|---|
| `AI_SERVICE_TOKEN` | Shared secret between the gateway and the AI service. Compose aborts if it is missing. Generate one: `openssl rand -hex 32`. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | LLM providers listed in `LLM_MODELS` (and embeddings for search/RAG). |

`REDIS_URL` and `DATABASE_URL` are overridden by compose to point at the `redis` and `estimator-postgres` services; the
values in `.env` (meant for `pnpm dev` on the host) are ignored inside the container. The AI service applies
`alembic upgrade head` on every start.

## Checks

1. **Everything is up and healthy**

   ```bash
   docker compose ps
   ```

   `gateway`, `ai-service`, `redis` and `estimator-postgres` show `healthy`. Only `gateway` lists a published port
   (`0.0.0.0:3000->80/tcp`).

2. **The gateway answers (UI and health)**

   ```bash
   curl -sS -o /dev/null -w '%{http_code}\n' http://localhost:3000/   # 200 (the UI)
   curl -sS http://localhost:3000/health                             # {"status":"ok"}
   curl -sS http://localhost:3000/api/v1/sessions                    # 200: the gateway added the token
   ```

3. **The AI service is not reachable from the host**

   ```bash
   curl -m 3 http://localhost:8000/health   # fails: connection refused / timeout
   docker compose exec ai-service python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/sessions')"
   # urllib.error.HTTPError: HTTP Error 401: Unauthorized  (inside the network, without the token)
   ```

4. **An estimate runs end to end** (billed LLM call). Open `http://localhost:3000`, paste a project description and
   estimate, or:

   ```bash
   curl -sS http://localhost:3000/api/v1/estimate -H 'Content-Type: application/json' \
     -d '{"description": "Online store with catalog, cart and card payments.",
          "project_type": "web_saas", "detail_level": "medium", "output_format": "phases_table"}'
   ```

5. **Data survives a restart**

   ```bash
   docker compose down        # never add -v: it deletes the volumes
   docker compose up -d --wait
   ```

   The named volumes (`estimator_postgres_data`, `redis-data`) keep the indexed corpus and the ingestion jobs;
   conversations do not survive: the sessions live in the memory of the AI service.    `docker compose ps` is healthy again without re-indexing.

## Development override

`docker-compose.dev.yml` publishes Redis (`6379`) and Postgres (`5433`) to the host, which `pnpm dev` uses (API and Vite on
the host). `scripts/dev.mjs` passes both files itself. To use it by hand:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d redis estimator-postgres
```

Do not use the override for checks 1 to 3: it opens host ports.

## Troubleshooting

Full diagnosis, step by step: [`runbooks/ai-service-down.md`](runbooks/ai-service-down.md).

- `required variable AI_SERVICE_TOKEN is missing a value`: set it in `.env` or inline (`AI_SERVICE_TOKEN=... docker compose up`).
- `port is already allocated` on 3000: another process owns it; stop it or change the host side of the gateway mapping.
- Gateway returns `502`: the AI service is not healthy yet or crashed; read `docker compose logs ai-service`.
- Every API call returns `401`: the token the gateway holds differs from the AI service's. Recreate both with the same
  value (`docker compose up -d --force-recreate gateway ai-service`).
- Corpus looks empty after switching from `pnpm dev`: both modes share the same named volumes only when the compose
  project name matches (default: the folder name). Run compose from the repository root.
- Rebuild after code changes: `docker compose up --build`; the AI service image is not bind-mounted.
