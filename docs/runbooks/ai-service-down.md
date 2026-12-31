# Runbook: the AI service does not answer

Symptoms: the UI says it cannot reach the API, estimates fail, or `ai-service` keeps restarting.

On the server, go to `/opt/estimator` and set this first (locally, plain `docker compose` is enough):

```bash
export COMPOSE_PROJECT_NAME=estimator COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml
```

## 1. Find the broken piece

```bash
df -h /                # a full disk is the usual cause, and Postgres falls first
docker compose ps
docker compose exec gateway wget -qO- -T 5 http://ai-service:8000/health
docker compose exec ai-service python -c "import httpx; print(httpx.get('http://localhost:8000/health/ready').text)"
```

| Result | Meaning | Go to |
|---|---|---|
| `/health` does not answer | The process is dead or did not start | 2 |
| `/health` answers, `/health/ready` says `not_ready` | A dependency is down; the answer names it | 3 |
| Both are fine and the UI still fails | The problem is between the gateway and the service | 4 |

## 2. The process does not start

`docker compose logs --tail=100 ai-service`. Read the first error, not the last.

| Log | Fix |
|---|---|
| `Can't locate revision` | The database was migrated by a newer version. Go back to that version |
| Connection refused to `estimator-postgres` | Go to 3 |
| `ValidationError` from settings | Correct `.env`, then recreate the container (step 5.2) |
| It stops without an error | Out of memory: check `free -h` and `swapon --show` |
| `no space left on device` | `docker image prune -af` |

## 3. A dependency is down

```bash
docker compose logs --tail=50 estimator-postgres     # or redis
docker compose restart estimator-postgres
```

Postgres is required. Redis only backs the caches: without it the service still answers, but slower, and it pays again for
answers it already had. That is why a Redis failure is reported without a 503.

## 4. The gateway and the service do not understand each other

| Symptom | Fix |
|---|---|
| 401 from the API with `Invalid service token` | The two containers were created with different tokens. Recreate both: `docker compose up -d --force-recreate ai-service gateway` |
| 401 from Caddy, the browser asks for the password again | Wrong `BASIC_AUTH_HASH`; it needs single quotes in `.env` |
| 502 from the gateway right after a deploy | The service is still starting. If it stays, restart the gateway: it keeps the old address |
| 504 after 5 minutes | The LLM provider is slow; check its status page |

## 5. Restart, from less to more

1. `docker compose restart ai-service`
2. `docker compose up -d --force-recreate ai-service` (needed after a change in `.env`)
3. `docker compose down`, then `docker compose up -d`
4. [Roll back](../deploy-ec2.md#roll-back) if it started with the last deploy

Any of them loses the open conversations, which live in memory. **Never use `down -v`:** it deletes the corpus, and its
embeddings would have to be paid again.

## 6. Confirm

To see which route fails and since when, use the [log dashboard](../evaluation.md#dashboard) (free).

Run `scripts/deploy/smoke_test.py` (free). With `--estimate` it also covers the LLM (billed).
