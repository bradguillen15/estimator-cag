# Session 13 pre-work: estimation flow as a LangGraph graph

Branch: `session-13/pre-work` (stacked on `session-12/live`). PR base: `session-12/live`.

## Objective

Port the session 13 exercise (`../ai-engineering`, diff `origin/session_12_live..origin/session_13`, under `estimator/`):
re-express the estimation flow as a LangGraph `StateGraph` inside the AI service, with a typed shared state, a Postgres
checkpointer and Logfire observability.

`START → extract_requirements → classify_components → search_budgets → generate_estimate → validate_and_consolidate → END`

## Why

Pre-work deliverable of course session 13: the graph must run end to end (sequential) with a full trace of one run over
the complex transcript. The live session will parallelize it and add retries and HITL.

## Scope and constraints

- Mapping reference -> ours: `app/domain/graph/{state,schemas,nodes,build}.py` -> `app/services/graph/`;
  `checkpointer.py` -> `app/persistence/checkpointer.py` (psycopg stays in persistence); `observability.py` ->
  `app/observability.py` (Logfire boot, imports fastapi instrumentation); router -> `app/routers/graph_estimations.py`;
  request/response -> `app/schemas/graph_estimation.py`; runner -> `scripts/s13/run_graph.py`.
- Nodes never import `app.dependencies`: collaborators are injected (`GraphDeps`: structured LLM provider, retriever,
  settings values) and bound in `build_graph`; wiring in `app/dependencies.py` / lifespan.
- LLM only through our `StructuredLLMProvider.complete_structured` (sync, called via `asyncio.to_thread`); retrieval
  through `SemanticRetriever` (config C) like `AgentTools.search_budgets`.
- Units: hours end to end. `generate_estimate` reuses the deterministic `calculate_estimate` (median + contingency) and
  `validate_and_consolidate` reuses `validate_estimate`; hours never come from model text (same rule as S11/S12). The
  reference's LLM days-consolidation is not ported.
- Endpoint `POST /api/v1/estimate/graph`, gated by `GRAPH_ENDPOINT_ENABLED` (default false -> 404), input guardrails on
  the transcript, 503 when the graph failed to initialise, existing handlers map LLM/retrieval errors to 502.
- Checkpointer: `AsyncPostgresSaver` on the project Postgres (DSN derived from `DATABASE_URL`), `setup()` at startup,
  `thread_id = estimation_id`; startup failure is soft (graph None, logged), never blocks boot or tests.
- Logfire: `send_to_logfire="if-token-present"`, failures swallowed; one span per node. `LOGFIRE_TOKEN` is an env var.
- Tests: in-memory saver, fake provider/retriever, no Postgres/LLM.
- `.env.example` is not accessible to agents: new settings are listed for the user.
- No commits by the agent (user rule): changes stay in the working tree until the user asks.

## TDD

Mode: off (project config). Runner: `uv run pytest` (`pnpm test:api`).

## Tasks

- [x] G1 Dependencies (`uv add langgraph langgraph-checkpoint-postgres "logfire[fastapi,httpx]"`) + settings.
- [x] G2 State, node schemas, five nodes, `build_graph` with Level 3 conditional edge (`validated` / `needs_review`).
- [x] G3 Checkpointer (persistence) + lifespan wiring + Logfire boot.
- [x] G4 Endpoint (schemas, router, gate, guardrails, DI) + runner script.
- [x] G5 Tests (graph happy path, needs_review path, router gate/503/400/502, state reducer).
- [x] G6 Docs (README, AGENTS §1/§3.1) + architecture note.

Commits: a3286cd (G1-G2, G3 checkpointer, G5 graph tests), e264943 (G3 lifespan/Logfire, G4, G5 endpoint tests), docs commit last (G6).

Route: delegated writer (one writer for G1-G6; trigger: 2+ non-trivial files per task).

## Acceptance criteria

- Graph runs end to end; endpoint returns estimate + status; typed state with accumulator reducers; pure nodes returning
  partial updates; checkpointer persists with `thread_id`; one Logfire span per node.
- `uv run pytest` green; no real LLM/embedding/DB call in tests.

## Progress

- Reference mapped; branch and this document created before the first source write.
- G1-G6 implemented by the delegated writer, uncommitted in the working tree (user rule). Decisions: a component without
  references stays in the estimate at 0h (`unbudgeted`) and forces `needs_review`; prompts are versioned Jinja under
  `app/prompts/graph/v1/` with loader functions; the checkpointer and graph are only opened when `GRAPH_ENDPOINT_ENABLED`
  (boot and tests never touch Postgres); `instrument_litellm` exists in Logfire but needs the optional `logfire[litellm]`
  extra, so it is best effort (httpx instrumentation still traces the calls).
- Evidence: `uv run pytest`: 868 passed. New: `tests/test_graph.py` (graph happy path, unbudgeted/needs_review, soft retrieval
  failure, reducers, thread state via `aget_state`, no-checkpointer run, prompts, `saver_conninfo`) and
  `tests/test_graph_endpoint.py` (10: gate 404 incl. invalid body, 422, 400 injection, 503, 502, 200 contract, uuid default,
  lifespan disabled/soft failure). `import app.main` and the TestClient boot check (`/health` ok) pass.
- New settings (add to `.env.example`): `GRAPH_ENDPOINT_ENABLED=false`, `GRAPH_EXTRACTION_MODEL=openai/gpt-4o-mini`,
  `GRAPH_CLASSIFICATION_MODEL=openai/gpt-4o-mini`, `GRAPH_SEARCH_K=5`, `GRAPH_CHECKPOINTER_CONNECT_TIMEOUT=5`,
  `LOGFIRE_SERVICE_NAME=estimator-cag`; `LOGFIRE_TOKEN` (empty; read by the SDK).
- Verified (2026-12-08): real `AsyncPostgresSaver` on the dev Postgres (port 5433): `setup()` created the tables and a fake-provider run persisted 7 checkpoints under its `thread_id`, `aget_state` read back `validated` (test rows deleted afterwards).
- Unverified: a real billed run and the Logfire trace export.

## Next step

User adds settings to `.env.example`, sets `LOGFIRE_TOKEN`, runs one billed pass over
`data/transcripts/session12_complex.txt` to obtain the trace link.
