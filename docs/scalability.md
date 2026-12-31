# Scalability: what breaks first

Limits read from the code, not from a load test. Nothing here is fixed; it is the map for when more people use the app.

## Simultaneous requests

| Limit | Value | Where |
|---|---|---|
| Synchronous handlers (`/estimate`, sessions, critic) | 40 at a time | AnyIO's default thread pool. Each one holds its thread for the whole LLM call |
| Blocking calls inside async code (RAG, graphs) | `min(32, CPUs + 4)`: 6 on a 2 vCPU server | Default executor of `asyncio.to_thread` |
| Database connections | 15 per engine, and there are two engines | SQLAlchemy defaults in `app/persistence/database.py` |
| Graph checkpoints | 1 connection | `app/persistence/checkpointer.py` |

Beyond those numbers requests wait in silence: no 503, only more latency with an idle CPU.

## Timeouts

`LLM_TIMEOUT` is 30 s and `LLM_RETRIES` is 2, so one model can take over 90 s, and each fallback model adds as much. The
gateway cuts at 300 s, but the server does not notice: it finishes the work and pays for an answer nobody will read.

## Why there cannot be two copies of the AI service yet

| State kept in the process | Where | With two copies |
|---|---|---|
| Conversations | `app/services/sessions.py` | A session created in one is a 404 in the other |
| One decision at a time per run | `app/routers/run_guard.py` | Two decisions could be accepted at once |
| Saved supervisor estimates | `InMemoryEstimateStore` | Each copy has its own, and they are lost on restart |
| Ingestion and index jobs | FastAPI `BackgroundTasks` | A restart leaves the job `running` forever |
| Migrations at start | `Dockerfile` | Two copies migrate at the same time |

The caches (Redis), the corpus and the paused graph runs (Postgres) are already shared.

## If it had to grow, in this order

1. Limit how many estimates run at once and answer 503 with `Retry-After` beyond that.
2. Move conversations to Redis or Postgres.
3. Replace the in-process guard with a Postgres advisory lock.
4. Run migrations as a separate step of the deploy.
5. Move long jobs to a real queue.

The final ceiling is the provider's quota, not the CPU, so the cheapest lever is the cache hit rate.
