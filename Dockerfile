# AI service image (FastAPI). Used by the `ai-service` service of docker-compose.yml (session 15); local development
# still runs the API on the host with `pnpm dev`. On start it applies the Alembic migrations, then serves on :8000.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Dependencies first so code edits do not invalidate this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
COPY data ./data
COPY scripts ./scripts

EXPOSE 8000

# stdlib probe (no curl in the slim image). /health is the only route open without the service token.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]

# Migrations first; `exec` keeps uvicorn as PID 1 so it receives SIGTERM from `docker compose stop`.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
