# AGENTS.md

Operating guide for AI agents and humans working on **estimator-cag**.
Read this before writing code. It defines *where* things go, *why*, and *what "done" means*.

---

## 1. What this app is

A FastAPI service that turns a **project description** (e.g. notes from a client meeting) into a
**software effort estimation**, using **CAG (Cache-Augmented Generation)**: curated historical
examples are injected into the system prompt instead of being retrieved at query time.

Single flow today (`/estimate` returns the full answer, `/estimate/stream` the same answer over SSE):

```
POST /api/v1/estimate[/stream]  →  router (get_safe_request: input guardrails)  →  EstimationService  →  exact cache → semantic cache → LLMProvider (LiteLLM)  →  output check  →  Markdown estimation
```

The interactive diagram of this flow, with file/line sources per node, is
[viewable here](https://htmlpreview.github.io/?https://github.com/bradguillen15/estimator-cag/blob/main/docs/architecture/estimation-flow/estimation-flow.html)
(source: `docs/architecture/estimation-flow/`; see §5.5 to regenerate it).

`POST /api/v1/estimate/reviewed` runs the same entry (guardrails) then `EstimationService.generate_with_critic`:
`ReviewLoop` loops actor → `Critic` (JSON verdict) → actor again with a trailing `critic_feedback` prompt block
(max `REVIEW_MAX_ITERATIONS` attempts; caches bypassed; the output check runs on the final answer only).
`POST /api/v1/sessions/{id}/estimate/reviewed` reuses the same `ReviewLoop` with a session actor
(`generate_for_session_with_critic`): the loop runs on the session prompt and only the final estimate is
recorded, through the same `_record_session_turn` as a normal turn (verdict kept on the `TurnRecord`).

Every path first resolves the audience tier (`services/audience.py`) and carries it on the request: a
non-default tier adds the trailing `audience.j2` block and enters the exact cache key and the semantic bucket.

Ingestion (separate flow, `app/services/ingestion/`):
`POST /api/v1/ingestion/runs` (202) → `IngestionService` → catalog check → background `ingest_source`
(`FileSystemLoader` → `ParserRegistry` → `Document`s); the job is tracked in Postgres and read with
`GET /api/v1/ingestion/jobs/{id}` (startup marks the jobs a restart left open as failed; `error_message` never carries raw exception text). Cleaning (`cleaning/`) and PII pseudonymization (`pii/`) are standalone
libraries, **not yet wired into the run** (see §7).

Embedding pipeline (`app/embedding_pipeline/`, course reference layout, §7 #12): `POST /embeddings/ingest` persists one
budget as a `documents` row plus its embedded `chunks` (pgvector) in one transaction (409 on a duplicate `source_path`);
`POST /search` embeds the query and returns the k nearest chunks by cosine distance, served by an HNSW index on the `halfvec` cast of the embedding (migration 0003; the search statement must repeat that cast or the index is silently ignored).
Session 10 adds `mode` (`vector` | `hybrid`: vector + full-text on the generated `content_tsv` column, migration 0004, fused with RRF in `fusion.py`) and `rerank` (cross-encoder in `reranker.py`, recall `RERANK_RECALL_K` then keep `RERANK_TOP_N`) to `/search`; both default to settings. `sentence_transformers` is imported lazily, inside the reranker only. Measured with `uv run python -m evals.retrieval.run` (billed embeddings; report: `evals/retrieval/REPORT.md`). Generation quality (RAGAS, billed): `uv run python -m evals.generation.ragas_run` (`evals/generation/REPORT.md`).

`POST /search/advanced` (session 10 live, `advanced_pipeline.py` + `advanced_search_router.py`) runs the multi-index pipeline:
collection router (explicit → rules → LLM classifier → all) → query transform (expansion fused with RRF, decomposition with
round-robin) → per-collection × per-sub-query recall (`retriever.recall_one`) → round-robin across collections (key
`(collection, chunk_id)`) → cross-encoder rerank (logits through a sigmoid) → temporal decay (`document_date` read from the
chunk metadata via the collections registry) → top-k. Every stage is a `StageConfig` toggle (default from settings,
overridable per request) and the response reports routing, technique, sub-queries and per-stage cardinalities. Hard filters
are accepted but not applied yet (the store cannot filter on metadata); they are echoed in `ignored_filters`.

Corpus expansion (session 11 live, `index_service.py` + `index_router.py`, no `/api/v1`): `POST /embeddings/index/runs` (202) records a job
(`JobsRepository`, progress through `set_documents_count`) and a background task runs `CorpusIndexService.expand` over `EmbeddingIngestService.ingest`
(budgets already indexed are skipped); `GET /embeddings/index/jobs/{id}` polls it and `GET /embeddings/index/stats` reads `ChunkStore.corpus_stats`
(documents, chunks and HNSW index presence per collection). Budgets go into `chunks` only.

`POST /estimate/tasks/hours` (session 10 live, `task_hours.py` + `task_hours_router.py`, no `/api/v1`, no auth) fills in the
hours of a module → task breakdown: per task, a vector k-NN over the `historical_task` chunks (`TASK_HOURS_TOP_K=5`),
neighbours beyond `TASK_HOURS_DISTANCE_THRESHOLD=0.45` dropped, the rest combined by an inverse-distance weighted consensus
(`_consensus`) with a reliability score; no neighbour left means `has_match=false` and no hours. With `SYNTHESIS_ENABLED`, neighbours whose dispersion exceeds `SYNTHESIS_CONTRADICTION_THRESHOLD` also yield a nullable `hours_range` (min..max + templated reason, `embedding_pipeline/synthesis.py`); the point hours stay. The corpus is generated offline
and deterministically by `scripts/s10/build_task_corpus.py` (`data/task_corpus.json`; `--ingest` is billed and never runs in
tests). `BudgetComponent.module` is optional and, when set, shows up in the chunk text and metadata.

`POST /api/v1/estimate/rag` (session 11, `routers/rag_estimations.py` + `services/rag/`) is the RAG generator, separate from the CAG
`/estimate`: input guardrails (`get_safe_rag_request`) → `RagEstimationService` → retrieval (config C: vector + rerank, cut at
`RAG_RETRIEVAL_K`) → `context_assembler` (each chunk in a `<source chunk_id document_id budget_id>` element; the ids given to the
model come back as `retrieved_chunk_ids`) → `complete_structured(schema=RagEstimate)` with the versioned prompt `prompts/rag/<RAG_PROMPT_VERSION>/`.
Between retrieval and assembly, `services/rag/augmentation.py` (flags `AUGMENTATION_*`) compresses each chunk to its name/figure/id lines and edge-loads the order (ids preserved, so citations still verify).
After generation, `services/rag/hallucination.py` (`HALLUCINATION_GATE_ENABLED`) grades each grounded line against the hours its cited chunks record (numeric anchor, `HALLUCINATION_NUMERIC_TOLERANCE`)
plus one batched strict judge call (`HALLUCINATION_JUDGE_MODEL`; a judge failure falls back to anchor-only); a line citing a chunk that was not retrieved is degraded; any degraded line lowers confidence to `low` and the verdict is the optional `hallucination_report` of the response.
Nothing retrieved = the insufficient-context answer without an LLM call; the model may also declare it (no invented numbers).
Prompt v2 (default) forces line-level citations: each line item carries `grounded` and `sources` (`chunk_id`, `document_id`,
verbatim `evidence`); a component without support is `grounded=false`, hours null, no sources (never invented hours), enforced
by the line validator. `total_hours` is recomputed from the grounded lines. `services/rag/citations.py::verify_citations` (pure) then classifies each
line as grounded / dangling (cites a chunk id that was not retrieved) / insufficient; the service logs it
(`rag_citations_verified`, warning when something dangles, with `request_id`) and the response carries `citation_report`
(demo: `scripts/s11/demo_dangling_citation.py`, offline). Retrieval failure → `RetrievalError` (503), LLM failure → 502.

Estimation agent (session 12 pre-work, `services/agent/` + `services/llm/responses.py`; the one-shot `EstimationAgent` has no HTTP endpoint on purpose,
the wizard phases below do, gated): `EstimationAgent.run(transcript)` is a manual reason → act → observe loop over the OpenAI Responses API
(`AGENT_MODEL=openai/gpt-6.2-sol`, `AGENT_REASONING_EFFORT=medium`). The only LLM door is the `ResponsesLLMProvider` Protocol
(`LiteLLMResponsesProvider` over `litellm.aresponses`, normalized `ResponsesTurn`/`ToolCall`; the reasoning summary comes from
`reasoning={effort, summary: auto}`). Tools (`tools.py`, flat strict schemas): `search_budgets` wraps the RAG retriever (config C, vector +
rerank, `AGENT_SEARCH_K`), `calculate_estimate` (median + 15% contingency) and `validate_estimate` are pure. The loop chains turns on
`previous_response_id`, feeds tool errors back as observations, records an `AgentStep` per call (reasoning summary, action, observation),
stops at `AGENT_MAX_ITERATIONS` round-trips (`stopped_reason=max_iterations`, no estimate) and asks for the final `AgentEstimate` with a
last tool-less structured turn (total recomputed from the lines). Prompts: `app/prompts/agent/v1/`. Run (billed):
`uv run python scripts/s12/run_agent.py data/transcripts/session12_complex.txt`.

Agent in the wizard (session 12 live, `services/agent/{phases,wizard}.py` + `routers/agent_estimations.py` + `schemas/agent_estimation.py`):
`POST /api/v1/estimate/agent/structure` (`StructureAgent`: one tool-less structured turn, modules → tasks, no hours) and
`POST /api/v1/estimate/agent/hours` (`AgentWizardService.estimate_hours`, HYBRID: `TaskHoursEstimator.estimate_all` first, then
`HoursRecoveryAgent` only over the flagged tasks (no match / `hours_range` / reliability under `AGENT_RECOVERY_MIN_RELIABILITY`); its tools
are `search_historical_tasks` over `HistoricalTaskSearcher` (`embedding_pipeline/agent_retrieval.py`, `chunk_type='historical_task'`, cutoff
`AGENT_SEARCH_DISTANCE_THRESHOLD`), `derive_task_hours` (the injected `distance_weighted_consensus`, the same arithmetic as the per-task path) and
`validate_estimate`; recovered hours come from tool output, never model text; the loop's tool-call execution is shared with `EstimationAgent`
via `loop.run_tool_calls`). The router is gated by `require_agent_endpoint` (`AGENT_ENDPOINT_ENABLED`, default false → 404 before body
validation); `get_safe_agent_*_request` run the input guardrails on the brief, persona and every task text. Per-request model override is
deliberately absent. Run both phases from the CLI (billed): `scripts/s12/run_agent.py <transcript> --wizard`.

Estimation graph (session 13, `services/graph/` + `routers/graph_estimations.py` + `schemas/graph_estimation.py`): a multi-agent LangGraph `StateGraph`
(`build_graph(deps, checkpointer)`): `classifier_agent` ==`Command`==> `structure_agent` (the session 12 `StructureAgent`) → `human_gate_structure` (`interrupt()` #1) →
`fan_out_hours` (conditional edge, one `Send` per approved task) → `estimate_task_hours` (deterministic, `TaskHoursEstimator.estimate_one`) → `recover_and_handover`
(join: flag + one `HoursRecoveryAgent` run, rules shared with the wizard in `services/agent/hours_merge.py`) ==`Command`==> `analysis_agent` → `human_gate_analysis`
(`interrupt()` #2) → `proposal_agent` (only on request) → END. `state.py` is the typed state (`task_hours` has the keyed `merge_task_hours` reducer, `errors` `operator.add`);
`estimate.py` holds the pure helpers (tree → estimate, totals, human overrides); nodes are `(state, deps)` functions under `agents/` that never import `app.dependencies`
(collaborators arrive in `GraphDeps`, bound in `build.py`), each body inside a `logfire.span("node: ...")`; a gate calls `interrupt()` first and writes no reducer
channel after it. LLM calls go through `StructuredLLMProvider.complete_structured` (prompts: `app/prompts/graph/v1/`); hours stay deterministic and never come from
model text. Robustness (`resilience.py`): per-node `timeout`, `RetryPolicy` on transient errors only, and an `error_handler` that ends the run `needs_review` through the
`fallback` node (a failed hours branch degrades to an unmatched row; a failed proposal keeps the status). Rejecting gate 1 ends `rejected`. The router is a conversation (`routers/run_guard.py`: one request at a time per id, else 409; decisions are validated, 422):
start (runs to gate 1; 409 when the id already has a run, unless a restart cut it short: the same request continues it), `/{id}/resume` (409 when not paused), `/{id}/state` (404 unknown), `/{id}/proposal` (stateless, `get_proposal_builder`). The `AsyncPostgresSaver` lives in
`persistence/checkpointer.py` (`thread_id` = `estimation_id`); the lifespan opens it and builds the graph into `app.state.graph` only when `GRAPH_ENDPOINT_ENABLED`
(failure = `graph_init_failed`, graph `None`, endpoint 503). The router is gated by `require_graph_endpoint` (404 before body validation) and `get_safe_graph_request` (guardrails).
`app/observability.py` boots Logfire (idempotent, never raises, exports only with `LOGFIRE_TOKEN`). Run (billed): `scripts/s13/run_graph.py [--memory] [--auto-approve [--proposal]]`.

Supervisor graph (session 14 pre-work, `services/graph/supervisor/` + `routers/supervisor_estimations.py` + `schemas/supervisor_estimation.py`): a second
compiled graph (`build_supervisor_graph(deps, checkpointer)`), additive to the S13 one. `supervisor` (LLM-decided `SupervisorDecision`, fenced by `SUPERVISOR_MAX_STEPS`, the
legality guard keyed on `routing_history` and a deterministic fallback ladder) hands over with `Command(goto)` to `requirements_extractor` (two LLM calls, no tools),
`budget_searcher` (`search_budgets`), `estimate_generator` (deterministic `calculate_estimate`, hours) or `coherence_validator` (`validate_estimate` + deterministic confidence);
static edges return to the supervisor and `finish` goes to `human_review_gate` (`interrupt()` first, pure `review_reasons`, resume approve | adjust | reject). `privilege.py`
holds the allowlist and `guarded_dispatch` (the only door to `AgentTools`; a denied call never executes, is logged and recorded in `agent_contributions`; strict mode raises).
`SupervisorState` extends `EstimationState` with keyed reducers (`routing_history`, `agent_contributions`, `budget_matches`). Everything arrives through `SupervisorDeps`
(`get_supervisor_deps`); resilience reuses `graph/resilience.py` (`needs_review_handler`). Endpoints `/api/v1/estimate/supervisor[/{id}/resume|/state]` are gated by
`require_supervisor_endpoint` (`SUPERVISOR_ENDPOINT_ENABLED`, 404 before body validation), thread id `s14:<id>`, status `awaiting_human_review` derived while paused (`running` between steps); the lifespan opens ONE
checkpointer when either graph flag is on and builds each graph in its own try/except (`app.state.supervisor_graph`). Prompts: `app/prompts/supervisor/v1/`. Run (billed): `scripts/s14/run_supervisor.py` (`--compete`, `--persist`).
Session 14 live, both behind flags carried by `SupervisorDeps` (off = the behaviour above): `SUPERVISOR_COMPETITION_ENABLED` makes `estimate_generator` also run `competition.py`, a fan-out/fan-in subgraph (two edges
from `START`, `operator.add` fan-in) of two DETERMINISTIC stances over the same budget matches (conservative p75 + 30%, aggressive p25 + 5%; hours never from model text), pure `compute_divergence`, and one synthesizer
LLM call that writes only assumptions and open questions (its failure keeps the range); the range is `[min, max]` of the totals, never an average, and `SUPERVISOR_DIVERGENCE_PENALTY * ratio` lowers the validator's confidence.
`SUPERVISOR_PERSISTENCE_ENABLED` adds `persistence_agent` after the gate (`gate -> persistence_agent -> END`), the only write, through `sandbox.py` (grants with `ToolRisk`, `verify_tool_grants` at build, pure `guard_action`: grant,
argument allowlist, `estimation_id` equals the run, approve/adjust recorded for an IRREVERSIBLE tool; `execute_guarded` audits allowed, denied and deferred intents) into the injected `EstimateStore` (`store.py`, write-once and idempotent per run);
the validator raises `persist_requested`, so the gate always pauses: the pause authorizes the write and a rejected run is never saved. Edge-case transcripts: `data/transcripts/s14_edge_cases/`; failure-mode scripts: `scripts/s14/failure_modes/`.

Session conversations add `POST /api/v1/sessions[/{id}/estimate]` plus `GET /api/v1/sessions` (summaries of
sessions with at least one turn, most recent first) and `GET /api/v1/sessions/{id}` (project memory, turn
count and `turns`: the typed message, attachment names and estimate of each turn, oldest first, capped by the
same window as the history), which the UI uses to rebuild the conversation thread when it switches or resumes
sessions (active id kept per tab in `sessionStorage`; `localStorage` only seeds a new tab).
Every session turn emits one `turn_observed` log event and returns the same measurements as `observation`
(`TurnObservation`: tokens, cost, latency, memory sizes; also `last_observation` on the session detail), so a
stress runner needs no log parsing.

Containerised deployment (session 15, `docker-compose.yml`, `docs/deployment-local.md`): `gateway` (nginx, the only published port, `:3000`) serves `web/dist`,
proxies the API paths to `ai-service` (the root `Dockerfile`: `alembic upgrade head` then uvicorn, `HEALTHCHECK` on `/health`, no `ports:`) and injects
`X-Service-Token`; Postgres and Redis keep their names/volumes and publish nothing (`docker-compose.dev.yml` adds 5433/6379 for `pnpm dev`, which `scripts/dev.mjs` passes).

Production (session 15 live, prepared, not deployed; `docs/deploy-ec2.md`): `docker-compose.prod.yml` puts Caddy (`deploy/Caddyfile`: TLS and a password, because the app
has no login) in front of the gateway as the only service with ports, and pulls GHCR images by commit SHA. `GET /health/ready` (`routers/health.py`, checks injected by
`get_readiness_checks`) answers 503 when Postgres is down and only reports Redis; liveness (`/health`) touches nothing, and the gateway answers 404 to readiness.
CI builds both images on every PR, publishes them from `main`, and deploys only with `CD_ENABLED=true` (`scripts/deploy/remote_deploy.sh`, also the rollback).
UI and API ship in different images: a route used by `client.ts` must be in `docs/contract/web-consumed-routes.json` (`tests/test_contract.py`).
Linux installs the CPU build of torch (`[tool.uv.sources]`).

Evaluation of the running service (session 16, `evals/deployed/`, `docs/evaluation.md`): `run.py` sends `golden_set.json` over HTTP to `/api/v1/estimate/rag` (BILLED; `expected_hours` is the sum
of the corpus components in `references`, checked by a test) and `dashboard.py` reads the JSON logs (free). The dashboard's only source is `request_completed`, one event per request from
`RequestContextMiddleware` (`app/request_metrics.py`, pure ASGI, outermost). Code that calls a paid API must report it with `record_llm_call` / `record_embedding`, before validating the answer; a stream
that fails after its 200 calls `record_stream_failure`.

Everything in this document exists to keep that flow easy to extend (more providers, more endpoints,
more context sources) **without rewriting it**.

---

## 2. Stack and commands

| Item | Value |
|---|---|
| Python | 3.13 (`.python-version`) |
| Package manager | `uv` (lockfile: `uv.lock`) |
| Web | FastAPI + Uvicorn |
| Frontend | React 19 + TypeScript + Tailwind v4 on Vite 6 (`web/`) |
| Node | **24 LTS**, pinned in `.nvmrc` (CI reads the same file) |
| JS package manager | **pnpm 10** workspace (root + `web/`, one `pnpm-lock.yaml`). npm/yarn are blocked. |
| Config | pydantic-settings |
| LLM SDK | `litellm` (Anthropic primary + OpenAI fallback, ordered by `LLM_MODELS`) |

```bash
uv sync                                    # install deps
cp .env.example .env                       # then fill the keys
pnpm install                               # install UI deps (whole workspace)
pnpm dev                                   # run API + UI together (Ctrl+C stops both); also starts Redis (Docker) if a cache flag is enabled
uv run uvicorn app.main:app --reload       # run API (http://127.0.0.1:8000/docs)
uv run alembic upgrade head                # migrate Postgres (pnpm dev already does it; Postgres runs in Docker)
uv run python -m spacy download es_core_news_md   # PII model, not a declared dependency (see §7)
uv run python scripts/ingestion/demo_cleaning.py  # demos: also demo_pii.py
docker compose up --build                  # full stack in containers (session 15): gateway on :3000 only; needs AI_SERVICE_TOKEN in .env (docs/deployment-local.md)
pnpm preflight                             # ingestion pre-flight: packages, spaCy model, seed data, catalog, API, Postgres
uv run python -m evals.stress.run --help   # CAG stress runner: REAL, billed LLM calls (results: evals/stress/REPORT.md)
pnpm dev:web                               # run UI only (http://localhost:5173, proxies /api → :8000)
pnpm build                                 # build UI → web/dist, served by FastAPI at /
pnpm lint                                  # ESLint (build also type-checks with tsc)
pnpm --filter estimator-web add <pkg>      # add a UI dependency (never npm install)
uv add <pkg>                               # add a dependency (never edit pyproject by hand)
```

**Never** commit `.env`. Any new setting must be added to `.env.example` with an empty or safe default
in the same commit.

---

## 3. Architecture

### 3.1 Layer map

```
app/
├── main.py              # Composition root: app, routers, middleware, exception handlers, logging boot
├── config.py            # Settings (pydantic-settings). The ONLY place that reads env vars.
├── dependencies.py      # FastAPI Depends providers (get_estimation_service) — overridable in tests
├── exceptions.py        # Domain errors (EstimationError → PromptTemplateError / LLMProviderError)
├── logging_config.py    # Structlog dual config (console / JSON) + cost helper
├── security.py          # ServiceTokenMiddleware: optional X-Service-Token guard (AI_SERVICE_TOKEN), /health stays open
├── request_metrics.py   # Per-request accumulator (tokens, cost) + RequestContextMiddleware: request id and one `request_completed` event (no health probes)
├── observability.py     # Logfire boot (idempotent, never raises; exports only with LOGFIRE_TOKEN)
├── prompts/             # Jinja2 templates + loader (estimation/<version>/, metadata/<version>/)
├── routers/             # HTTP layer: parse, validate, delegate, map errors to status codes
├── schemas/             # Pydantic request/response models
└── services/            # Business logic. Knows nothing about HTTP.
    ├── estimation_service.py   # Use case: render prompts, delegate to the provider
    ├── sessions.py             # Session state: sliding-window history (returns evicted turns; holds anchors + summary) + display `TurnRecord`s (same window) + ProjectMetadata + updated_at, in-process store (list/get)
    ├── audience.py             # Audience tier: pure regex resolver (explicit > compliance > executive > dev keywords > small team > pm) -> (tier, rule); no LLM
    ├── history_compression.py  # Evicted turns: anchor regex (EN/ES) keeps commitments verbatim, the rest is folded by the summarizer
    ├── critic.py               # Critic review loop: LLM audit (prompts/critic/<version>/) -> `CriticFeedback`; any failure = accept (logged)
    ├── review_loop.py         # Critic review loop: pure loop (no SDK/HTTP); accept / iterate with feedback / reject / budget exhausted
    ├── summarizer.py           # Third LLM call (prompts/summary/<version>/): bounded running summary; failure keeps the previous one
    ├── attachments.py          # PDF/.docx text extraction (pypdf, python-docx), appended to the transcript
    ├── metadata_extractor.py   # Second LLM call per session turn: extracts + merges ProjectMetadata (JSON)
    ├── ingestion/              # Ingestion pipeline: catalog/ (YAML data catalog) · loaders.py · parsers/ · documents.py · orchestrator.py (IngestionService, ingest_source) · jobs.py (JobsRepository Protocol) · cleaning/ (pandera policy) · pii/ (Presidio + Faker pseudonyms, MappingStore Protocol) · architecture.py (CAG vs RAG helper, CLI)
    ├── agent/                  # Session 12 agent: schemas.py (args, trace, result) · tools.py (flat strict schemas, AgentTools: search_budgets over the retriever, pure calculate/validate) · loop.py (EstimationAgent, the manual loop, shared `run_tool_calls`) · phases.py (StructureAgent, HoursRecoveryAgent) · hours_merge.py (flag + merge rules shared by the wizard and the graph) · wizard.py (AgentWizardService: structure + hybrid hours; TaskHoursTools in tools.py)
    ├── graph/                  # Session 13 estimation graph: state.py (typed state + reducers) · schemas.py (LLM output models) · estimate.py (pure estimate helpers) · deps.py (GraphDeps) · agents/ (classifier, structure, gates, hours, analysis, proposal nodes) · resilience.py (retry, timeout, fallback) · build.py (build_graph, fan_out_hours, route_after_gate2) · supervisor/ (session 14: state.py keyed reducers · schemas.py · deps.py SupervisorDeps · privilege.py allowlist + guarded_dispatch + audit · supervisor.py router · agents.py four agents · gate.py review gate · build.py build_supervisor_graph · live: competition.py two stances + divergence + synthesizer · sandbox.py grants/guard/audit · store.py EstimateStore)
    ├── rag/                    # RAG estimate (session 11): augmentation.py (compress + edge-loaded reorder) · hallucination.py (numeric anchor + judge gate) · context_assembler.py (<source> blocks + chunk ids) · estimator.py (RagEstimationService: retrieve → assemble → complete_structured → verify) · citations.py (verify_citations)
    ├── guardrails/             # input.py (injection reject, PII redaction, moderation hook) · output.py (answer structure check)
    ├── cache/                  # base.py (ResponseCache Protocol, key) · redis_cache.py (exact) · semantic.py (redisvl) · factory.py
    └── llm/                    # base.py (Protocols) · litellm.py / moderation.py / embeddings.py (the only users of the LLM SDK) · factory.py

app/embedding_pipeline/  # Sessions 7-8 (course reference layout): schemas · chunker (1 component = 1 chunk, tiktoken) · embedder (openai SDK, batches of 100) · store.py (ChunkStore Protocol) · ingest_service (one transaction) · retriever (cosine k-NN, `recall_one` per collection) · router (POST /embeddings/ingest) · search_router (POST /search) · session 10 live: fusion (RRF + round-robin) · temporal · query_transform · collections + collection_router · advanced_pipeline + advanced_search_router (POST /search/advanced) · task_hours + task_hours_router (POST /estimate/tasks/hours); session 11 live: synthesis (hours_range) · index_service + index_router (POST /embeddings/index/runs, GET /jobs/{id}, GET /stats); session 12 live: agent_retrieval (HistoricalTaskSearcher for the agent); see §7 #12
app/persistence/         # Postgres (SQLAlchemy models incl. pgvector documents/chunks, sync + async engine builders, repositories, checkpointer.py: the graph's AsyncPostgresSaver); the only code importing sqlalchemy/psycopg/asyncpg/pgvector
deploy/                  # Session 15 live: production server files (Caddyfile, bootstrap.sh, estimator.service, prod.env.example); used with docker-compose.prod.yml
gateway/                 # Session 15: Dockerfile (pnpm build -> nginx) + nginx.conf.template (UI, API proxy, token injection, SSE-safe). Only service with a host port in docker-compose.yml (docker-compose.dev.yml publishes Redis/Postgres for `pnpm dev`)
alembic/                 # DB migrations (`uv run alembic upgrade head`)
data/                    # catalog/catalog.yaml + seed/ source files for ingestion; budgets_sample.json (embedding corpus)
scripts/s08/             # session 8 live: HNSW measurement/maintenance tools (billed embeddings, never in CI) + sql/ snippets
scripts/s11/             # session 11 live: build_contradictions.py loads data/task_corpus_contradictions.json (40h vs 90h, validate by default, `--ingest` is billed and never runs in tests)
scripts/s10/             # session 10 live: build_multi_index_corpus.py seeds the transcripts / technical_docs collections, build_task_corpus.py generates (offline) and ingests the task corpus (billed embeddings, never in CI)
scripts/s11/             # session 11: demo_dangling_citation.py (offline citation check demo)
scripts/s13/             # session 13: run_graph.py runs the estimation graph on a transcript (`--memory` for an in-memory saver, `--auto-approve` plays both gates; BILLED, never in tests)
scripts/deploy/          # session 15 live: dump/restore of the corpus, remote_deploy.sh (runs on the server), smoke_test.py (free; `--estimate` is BILLED)
scripts/s15/             # session 15 live: container failure-mode fixtures, pinned by tests/test_container_failure_modes.py
scripts/s14/             # session 14 pre-work: run_supervisor.py runs the supervisor graph on a transcript (`--memory`, `--decision approve|adjust|reject` plays the human at the gate; BILLED, never in tests)
scripts/s12/             # session 12: run_agent.py runs the agent on a transcript from data/transcripts/ and prints the trace (BILLED, never in tests)
scripts/ingestion/       # demo_cleaning.py, demo_pii.py, preflight.py (CLI tools, may import app.*)

tests/                   # pytest: prompts, schemas, provider (patched litellm.completion), service, routes

evals/                   # Dev tool: golden_dataset.json, dataset.py, metrics.py, run.py (`pnpm evals`). May import app.*; app/ never imports evals
evals/generation/        # RAG generation eval (session 11): samples.py (pure: rows, tables), stages.py (pure: stage configs, regression gate vs baseline.json), ragas_run.py (billed RAGAS run; `--config`, `--gate`, `--monitor`, `--compare`), REPORT.md; ground truth lives in evals/retrieval/golden_set.json; never part of pytest/CI
evals/deployed/          # Session 16: golden set over HTTP (`run.py`, BILLED), scoring.py (pure), dashboard.py (free, reads the logs), reports/; never part of pytest/CI
evals/stress/            # CAG stress-test harness (scenarios, metrics, run.py, REPORT.md); billed LLM calls, never part of pytest/CI

web/src/                 # React UI — talks to the API over HTTP only, never imports Python
├── api/                 # client.ts (fetch + SSE parser) and types.ts (mirror of app/schemas)
├── components/          # Presentational pieces; no fetch calls here
└── hooks/               # useEstimation (request lifecycle), useTheme (light/dark)
```

### 3.2 The dependency rule

Dependencies point **inward and downward only**:

```
main → routers → services → context / config
```

- A **router** may import services and schemas. It must never build a prompt or call an SDK.
- A **service** must never import `fastapi`, never raise `HTTPException`, never see a `Request`.
- **web/** reaches the backend only through `web/src/api/client.ts`. Components never call `fetch`.
  `types.ts` mirrors `app/schemas/`: change both in the same commit. A new route also goes in the contract JSON (§1).
- **config.py** imports nothing from the app.

If you catch yourself importing "upward", the abstraction is in the wrong layer — move it, don't
patch around it.

### 3.3 Where each concern lives

| Concern | Home | Rule |
|---|---|---|
| HTTP status codes | `routers/` | Only place that knows about 400/502/… |
| Input shape validation | `schemas/` (Pydantic) | Declarative constraints, not `if` statements in the router |
| Domain rules / errors | `services/` | Raise domain exceptions, let the router translate them |
| Prompt text & assembly | `prompts/` + `prompts/loader.py` | Never inline a prompt string in a router |
| Provider SDK calls | `services/llm/` | `litellm` is imported only under `app/services/llm/` (completion, moderation, embeddings); a non-LiteLLM backend would get its own file there |
| Cache backends | `services/cache/` | `redis` / `redisvl` are imported only under `app/services/cache/`; callers see the `ResponseCache` / `SemanticCache` Protocols |
| Input guardrails | `services/guardrails/input.py` | Run in the `get_safe_request` dependency (see §5.1), never inside a streaming handler |
| DB access | `app/persistence/` | `sqlalchemy` / `psycopg` / `asyncpg` / `pgvector` imported only there; services see the `JobsRepository` / `MappingStore` / `ChunkStore` Protocols. The vector store is async (asyncpg, URL derived from `DATABASE_URL`); Alembic and the session 6 repositories stay sync |
| Tracing (Logfire) | `observability.py` + `logfire.span` in `services/graph/agents/` | Booted once from `main.py`; failures are swallowed. `LOGFIRE_TOKEN` is read by the SDK itself, never by app code |
| Cost and latency per request | `request_metrics.py` | The LLM layer and the embedders record every paid call; only the middleware emits the event. No-op outside a request |
| Service token (gateway -> AI service) | `security.py` + `gateway/nginx.conf.template` | `AI_SERVICE_TOKEN` set = every request except `GET /health` and `GET /health/ready` needs a matching `X-Service-Token` (401, `hmac.compare_digest`); nginx injects it and overwrites any client value. Unset = no check (`pnpm dev`, tests). Never log it |
| Env vars & secrets | `config.py` | `os.getenv` anywhere else is a bug |

---

## 4. Principles, applied to *this* codebase

Generic principle statements are useless. These are the concrete rules they translate to here.

### 4.1 SRP — one reason to change per unit

`LLMService` currently does three jobs: build the prompt, hold provider config, and call the LLM
SDK. Three reasons to change. Split as work lands:

- **Prompt assembly** → `app/prompts/loader.py` (changes when prompt wording changes)
- **Provider call** → `app/services/llm/litellm.py` (changes when the SDK changes)
- **Use case orchestration** → `app/services/estimation_service.py` (changes when the business flow changes)

A router handler stays under ~15 lines. If it grows, the logic belongs in a service.

### 4.2 OCP — open for extension, closed for modification

Adding another LLM vendor must not require editing the estimation logic.

Structure:

```
app/services/llm/
├── base.py       # LLMProvider / StreamingLLMProvider / ChatLLMProvider Protocols (the abstraction)
├── litellm.py    # LiteLLMProvider (ordered model list with fallback; the only SDK user)
└── factory.py    # get_llm_provider(settings) -> EstimationLLMProvider
```

```python
# app/services/llm/base.py
from typing import Protocol

class LLMProvider(Protocol):
    name: str
    model: str
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...
```

LiteLLM already speaks to many vendors, so a new vendor = its `<prefix>` → API-key mapping in
`factory.py` plus a key setting. Zero edits to the service or the router. Write a new provider
class only if we ever need a backend LiteLLM cannot reach.

### 4.3 LSP — substitutability

Every `LLMProvider` implementation must honour the same contract: same return type, same failure
mode (raise `LLMProviderError`, never return `None` or an empty string), same argument meaning.
A provider that silently truncates or returns a dict breaks every caller.

### 4.4 ISP — narrow interfaces

`complete(system_prompt, user_prompt) -> str` is deliberately minimal. Do not widen the Protocol with
streaming, embeddings or tool-calling until a real caller needs them — and when one does, add a
*separate* Protocol (`StreamingLLMProvider`) rather than forcing every provider to implement dead
methods. Session turns replay a conversation, so they got their own: `ChatLLMProvider`
(`complete_messages(messages)`); `EstimationLLMProvider` combines the three for the service.

### 4.5 DIP — depend on abstractions, inject them

Current code instantiates at import time:

```python
# app/routers/estimations.py  ❌
llm_service = LLMService()          # runs on import, unmockable, one global instance
```

Use FastAPI's dependency injection instead:

```python
# app/dependencies.py  ✅
from functools import lru_cache
from app.config import settings
from app.services.estimation_service import EstimationService
from app.services.llm.factory import get_llm_provider

@lru_cache
def get_estimation_service() -> EstimationService:
    return EstimationService(provider=get_llm_provider(settings))
```

```python
# app/routers/estimations.py  ✅
@router.post("/estimate", response_model=EstimateResponse)
def create_estimate(
    body: EstimateRequest,
    service: Annotated[EstimationService, Depends(get_estimation_service)],
) -> EstimateResponse: ...
```

This buys three things at once: no import-time side effects, `app.dependency_overrides` in tests,
and services that receive their collaborators instead of reaching for globals.

### 4.6 DRY — one source of truth

- Env var names: `config.py` only. Mirror every one in `.env.example`.
- Prompt fragments (rules, output format, examples): defined once in `app/prompts/estimation/<version>/`,
  never duplicated per provider.
- Response shapes: one Pydantic model per payload, reused — do not hand-build dicts.
- Error→status mapping: one place (see §6.3), not repeated `try/except` blocks per endpoint.

DRY is about *knowledge*, not characters. Two snippets that look alike but change for different
reasons should stay separate.

### 4.7 KISS — the smallest thing that holds

- No repository/ORM layer until something is actually persisted.
- No async until there is real I/O concurrency to win; the current sync handlers are correct as-is
  (FastAPI runs `def` handlers in a threadpool).
- No caching layer, message queue, or plugin registry "for later".
- Prefer a plain function over a class with one method; prefer a dict lookup over a class hierarchy.

Apply the abstractions in §4.2 **when the second case appears**, not before. The Protocol above is
justified because the fallback chain in `LLM_MODELS` and a test `FakeProvider` already give two implementations.

---

## 5. Recipes

### 5.1 Add an endpoint

1. Define request/response models in `app/schemas/<domain>.py`.
2. Put the logic in a service method under `app/services/`.
3. Add the handler to the relevant router: validate via the schema, `Depends` the service, map
   domain errors to HTTP.
4. Register the router in `main.py` if it is new. Keep the `/api/v1` prefix.
5. Give the handler an explicit return type and `response_model`.
   Estimation handlers take the request through `Depends(get_safe_request)` so the input guardrails
   run **before any streaming response starts**: a rejection must be an HTTP 400, never an SSE `error`
   event (the SSE handler body only runs after the response has begun).
6. If the UI consumes it: mirror the schema in `web/src/api/types.ts` and add one function to
   `web/src/api/client.ts`. Components call hooks/client, never `fetch` directly.

### 5.2 Add an LLM vendor

1. Add its `<prefix>` → (`ENV_NAME`, key) entry to `key_by_prefix` in `factory.py`.
2. Add its API key to `config.py` **and** `.env.example`.
3. Select it by listing `<prefix>/<model>` in `LLM_MODELS` (order = priority: first is primary, the rest
   are fallbacks).
4. If the vendor needs special request parameters (e.g. prompt caching), handle them in
   `litellm.py`; SDK exceptions must keep translating to `LLMProviderError` there.
5. Do not touch the service, the router, or the schemas.

Only if a backend LiteLLM cannot reach is ever needed: add a class implementing
`StreamingLLMProvider` in a new file and choose it in `factory.py`.

### 5.3 Add / change prompt context (CAG)

- Prompts live in `app/prompts/estimation/<version>/` (`system.j2`, `examples.j2`, `user.j2`).
  Changing wording or examples in a way that alters output → new version folder + bump
  `PROMPT_VERSION`.
- Every estimate endpoint and `/context` accept `?prompt_version=<vN>` (validated against the
  folders on disk in `dependencies.get_prompt_version` → 422); the default is `PROMPT_VERSION`.
  The effective version must flow into rendering, both cache keys and the response, never the constant.
- The active version is `v3` (adds the confidence line, items-then-sum rule, discovery/deployment and
  no-invented-dates rules). The output check (`services/guardrails/output.py`) mirrors the closing-block
  labels of `language.j2`: change them together (a test keeps them in sync).
- `system.j2` = a **static prefix** (rules + examples, never request data) followed by two short
  trailing blocks: `request.j2` (instructions for the chosen detail level / output format) and
  `language.j2` (response language), plus, on session turns only, `project_metadata.j2` (the
  known project facts). Keeping every variable part at the end is what lets the provider cache
  the prefix. The description itself only ever goes in `user.j2`.
- The metadata extractor has its own versioned prompt in `app/prompts/metadata/<version>/`
  (`METADATA_PROMPT_VERSION`), used by `services/metadata_extractor.py`.
- Each example declares its parameters (type · detail · format); keep at least one example per
  `output_format` so the few-shots never contradict the requested format.
- Keep examples **consistent with the mandatory output format** in the prompt; if they diverge, fix
  the examples rather than adding compensating instructions.
- Context grows the token bill on *every* request. Before adding an example, ask whether it teaches
  something the existing ones do not (new domain, new granularity, new edge case).
- Prompt assembly is built once at startup, not per request. Keep it that way.

### 5.4 Add a setting

`config.py` → `.env.example` → use it via injected `settings`. Give it a sensible default unless it
is a secret; a missing optional var must not crash boot (see §7).

### 5.5 Update the architecture diagram

Diagrams in `docs/architecture/<name>/` are generated with the [archify](https://github.com/tt-a1i/archify)
agent skill (installed per developer, not a project dependency). Only `candidate.json` (the editable
source) and the rendered `<name>.html` are versioned; archify's `*.finalize*.json`,
`*.browser-check.json` and `*.delivery.json` receipts are git-ignored.

- When a change adds, removes or rewires a node shown in the diagram (router, service, provider,
  prompt pipeline, error mapping), ask the agent to update `candidate.json` from the code and re-run
  archify's `finalize` with `--repo-root .`, then commit both files with the change.
- Every node cites its source files and lines; keep them pointing at real code, never at plans.
- `estimation-flow` is the **overview**: it shows the main request paths (stateless `/estimate` and
  session turns). The goal is that it stays easy to understand, not a node count: add nodes when a
  path needs them. Plumbing (settings, DI, Protocols, error handlers) stays out. Split a feature into
  its own diagram in `docs/architecture/<feature>/` only when its internals would make the overview
  hard to read, and keep a single box for it in the overview.

---

## 6. Conventions

### 6.1 Style

- Type-hint every function signature, including returns (`-> dict[str, str]`, not bare `dict`).
- Modern builtin generics (`list[dict[str, str]]`), no `typing.List`.
- Module-private helpers prefixed with `_`.
- Imports: stdlib / third-party / `app.*`, separated by blank lines.
- Naming: modules and functions `snake_case`, classes `PascalCase`, constants `UPPER_SNAKE`.

### 6.2 Language

Everything developers read is **English**: identifiers, comments, docstrings, docs (README, this
file), commit messages, logs, CLI/script output, config errors, and the LLM prompts and few-shot
examples (`app/prompts/`, from `v2`; active: `v3`).

**Spanish** is only for what the end user sees: UI copy in `web/src/` and error messages that reach
the UI (e.g. `LLMProviderError` messages, the unexpected-stream error, the API-unreachable message).
Tests may use Spanish sample input and assert on Spanish UI text. The model's *response* language
is chosen per request by the prompt's closing "Response language" block (`language.j2`), not by
the language the instructions are written in. `app/prompts/estimation/v1/` is the original Spanish
prompt, kept only for comparison/rollback. Do not mix languages within a single string.

### 6.3 Errors

- Services raise domain exceptions from `app/exceptions.py`
  (`PromptTemplateError`, `LLMProviderError`, both subclasses of `EstimationError`). Never
  `HTTPException`.
- Current mapping: invalid input is rejected by the Pydantic schema → **422** (FastAPI default);
  `InputRejectedError` (prompt injection, moderation) and `AttachmentError` → **400**;
  `SessionNotFoundError` → **404**;
  `PromptTemplateError` → **500**; upstream LLM failure (`LLMProviderError`) → **502**;
  a dependency that is not available (`RetrievalError`, no embeddings key) → **503**. On
  `/estimate/stream` the response has already started, so failures arrive as an SSE `error` event.
- Prefer a single `@app.exception_handler` per domain exception in `main.py` over repeating
  `try/except` in every handler.
- Never swallow an exception silently and never leak provider stack traces or API keys in a response
  body.

### 6.4 Docs

Update `README.md` when setup, run commands, or the directory tree change. Update **this file** when
a layer, principle-driven rule, or recipe changes.

---

## 7. Known debt

Fix these opportunistically when you touch the surrounding code; do not replicate them.

| # | Issue | Location | Fix |
|---|---|---|---|
| 2 | All settings required → app crashes on boot with a partial `.env` | `config.py` | Provider keys are now optional (the factory checks the ones in use); defaults for the remaining non-secrets if desired |
| 5 | `estimation` returned as an opaque Markdown blob | `routers/estimations.py` | Consider a structured response (tasks, total hours, weeks) when a consumer needs it — not before |
| 6 | No Python linter/formatter yet | repo-wide | Add `ruff` when style drift shows up (§8) |
| 7 | Semantic cache is unverified against a real Redis Stack, and a setup failure is permanent for the process (no retry; restart to recover) | `services/cache/semantic.py` | Run an integration check against `redis/redis-stack` (index creation, bucket filter, TTL) before moving `SEMANTIC_CACHE_LOG_ONLY` to `false` |
| 8 | Cleaning and PII pseudonymization are not wired into the ingestion run (only load + parse) | `services/ingestion/orchestrator.py` | Call `cleaning/` and `pii/` from `ingest_source` once the output has a consumer |
| 9 | Reference quirks in the validation policy: `BUDGET-2024-0002` int/float dtype gets quarantined, the strict schema flags the `content_hash` column, and nullable `client_name` makes the quarantine path unreachable | `services/ingestion/cleaning/` | Decide the intended behaviour, fix schema/policy, add regression tests |
| 10 | Live Postgres migration through `scripts/dev.mjs` is not verified in CI (tests never touch Postgres) | `scripts/dev.mjs`, `alembic/` | Add a CI job with a Postgres service that runs `alembic upgrade head` |
| 11 | The spaCy model (`es_core_news_md`) is not a declared dependency; it needs a manual download | `pyproject.toml`, `pii/analyzer.py` | Pin the model wheel as a dependency or document it in CI/bootstrap |
| 12 | `embedding_pipeline/` follows the course reference layout: its own router and schemas, the `openai` SDK called directly (not via `services/llm/`/LiteLLM), mounted at `/embeddings` (and `/search`) without `/api/v1` | `app/embedding_pipeline/` | Move into `routers/`, `schemas/` and `services/` behind a Protocol once the course stops tracking the reference (keep each move in its own commit) |

---

## 8. Testing and quality

```bash
pnpm test                # both suites from the repo root (API first, then UI)
pnpm test:api            # uv run pytest  (tests/)
pnpm test:web            # vitest run     (web/src/**/*.test.ts[x])
pnpm test:watch          # vitest in watch mode (UI)
pnpm evals               # uv run python -m evals.run: REAL, billed LLM calls on the golden dataset; never part of pytest/CI
pnpm test:coverage       # pytest --cov=app + vitest --coverage (HTML report: web/coverage/index.html)
```

- API: `pytest` + `TestClient`. `tests/conftest.py` pins fake settings and **fails any test that
  reaches the real `litellm.completion`**; use `FakeProvider` / the fake SDK client instead.
- UI: Vitest + React Testing Library + jsdom. Mock `web/src/api/client.ts` at the module boundary;
  query by role/label, not by class names.

CI (`.github/workflows/ci.yml`) runs both suites on every PR, stacked ones included. `main` is protected: changes land
only through a PR whose `api-tests` and `web-tests` checks pass (admins included). Those job names are
required status checks — renaming them blocks every merge until branch protection is updated.
CI also uploads both lcov reports to [Coveralls](https://coveralls.io/github/bradguillen15/estimator-cag)
(`CI_COVERAGE=1` in `scripts/ci/*.sh`; the `coverage` job merges them). The same `coverage` job also posts the
line coverage per suite as a sticky PR comment and job summary (`scripts/ci/coverage-summary.sh`), since Coveralls'
own PR comments never appeared. It is informational, never a required check.
CodeRabbit reviews PRs using `.coderabbit.yaml`, which points reviewers at the rules in this file.
While the repo has fewer than 10 stars CodeRabbit does **not** auto-review: request it on each PR
with `@coderabbitai review` (or `@coderabbitai full review`, or tick **Trigger review** in its status
comment). It is advisory, not a required check, and small open-source repos get about one review
per hour. PRs must also be up to date with `main` before merging.

Pre-commit (Husky + lint-staged, installed by `pnpm install` via `prepare`) runs **the same checks as
CI**: both call `scripts/ci/api.sh` and `scripts/ci/web.sh`, against the staged snapshot only. To
change what is checked, edit those scripts, never the workflow or the hook separately. Don't bypass
the hook with `--no-verify` to land failing code.

Stress tests (`evals/stress/`, `uv run python -m evals.stress.run`) make real, billed LLM calls like `pnpm evals`
and are never part of pytest/CI. Tests never touch Postgres or the spaCy model: persistence and PII are faked
(in-memory repositories, fake analyzers).

Rules:

- Test **services** directly with a fake `LLMProvider` — never hit a real API in a test.
- Redis, moderation and embeddings are always faked (`FakeCache`, fake index/embedder, patched
  `litellm.moderation` / `embedding`, which `conftest.py` blocks); no Redis in tests or CI.
- Test **routers** through `TestClient` with `app.dependency_overrides` swapping the service.
- Every bug fix gets a regression test.
- Never assert on exact LLM output; assert on contract (status code, schema, error mapping).

---

## 9. Definition of done

Before finishing any change:

- [ ] Layer boundaries respected — no HTTP in services, no business logic in routers, no env reads outside `config.py`
- [ ] New behaviour is an *addition* (new file/entry), not a modification of existing working code, where §4.2 applies
- [ ] Collaborators injected, not instantiated at import time
- [ ] Type hints on every new signature; no duplicated knowledge introduced
- [ ] New settings added to `config.py` **and** `.env.example`; no secret committed
- [ ] Errors mapped to the right status codes; nothing swallowed
- [ ] `uv run uvicorn app.main:app --reload` boots and `/health` returns `{"status": "ok"}`
- [ ] If `web/` changed: `pnpm build` and `pnpm lint` pass
- [ ] `README.md` / `AGENTS.md` updated if structure or workflow changed
