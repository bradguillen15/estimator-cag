# FAILURE MODE 1: the image does not build.
# Symptom: failed to compute cache key: "/estimator-cag/pyproject.toml": not found
# Cause: the COPY paths assume the parent folder as build context, but compose builds with `build: .` (the repo root).
# Second defect, silent: `COPY . .` before the install, so every code edit reinstalls all the dependencies.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /app
COPY . .
COPY estimator-cag/pyproject.toml estimator-cag/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
