# estimator-cag

[![Coverage Status](https://coveralls.io/repos/github/bradguillen15/estimator-cag/badge.svg?branch=main)](https://coveralls.io/github/bradguillen15/estimator-cag?branch=main)

Software project effort estimator using **CAG** (Cache-Augmented Generation): curated example
estimates are injected into the system prompt, and an LLM turns a project description into a
Markdown estimate (assumptions, task breakdown, total hours, team and duration).

| Dark · Spanish response · detailed, table by phases | Light · English response · medium, line items |
|---|---|
| ![Estimator in dark mode answering in Spanish](docs/screenshots/estimator-dark-es.png) | ![Estimator in light mode answering in English](docs/screenshots/estimator-light-en.png) |

- **API:** FastAPI + LiteLLM (`app/`), JSON and SSE streaming endpoints.
- **UI:** React 19 + TypeScript + Tailwind v4 on Vite (`web/`): one conversation per session shown as a thread (your message + its estimate per turn, then a follow-up composer), with attachments, an audience selector (automatic / executive / PM / developer) and a badge with the audience each answer was framed for, a "Critic review" toggle (sends the turn through the critic loop, shows the verdict and a collapsible trail of attempts and issues), a project-memory panel plus a session-memory indicator (commitments kept, running-summary size, last audience); light/dark and Español/English toggles.
- **Prompts:** versioned Jinja2 templates (`app/prompts/estimation/v3/`).

**How it works:** [open the interactive estimation flow diagram](https://htmlpreview.github.io/?https://github.com/bradguillen15/estimator-cag/blob/main/docs/architecture/estimation-flow/estimation-flow.html).

## Requirements

- Python 3.13 with [uv](https://docs.astral.sh/uv/)
- **Node 24 LTS** (`nvm use`) and **pnpm 10** (`corepack enable pnpm`). `npm install` is blocked on purpose.
- An Anthropic and/or OpenAI API key
- Docker: runs Postgres for ingestion (and Redis if you enable a cache)

## Setup

```bash
nvm use                # Node 24 from .nvmrc
uv sync                # Python dependencies
pnpm install           # JS dependencies + the pre-commit hook
cp .env.example .env   # then set your API keys (APP_ENV and LOG_LEVEL are required)
uv run python -m spacy download es_core_news_md   # Spanish model for PII detection (ingestion)
pnpm preflight         # optional: checks packages, spaCy model, seed data, catalog, API and Postgres
```

## Run

```bash
pnpm dev
```

Starts the API (http://127.0.0.1:8000, docs at `/docs`) and the UI (**http://localhost:5173**).
`Ctrl+C` stops both. If `.env` sets `AI_SERVICE_TOKEN`, port 8000 also asks for the `X-Service-Token` header (the UI's dev proxy adds it).
It also starts Postgres through Docker, runs `alembic upgrade head`, and stops it
on exit if it started it. If a cache is enabled in `.env`, it starts Redis too.
To run them separately: `pnpm dev:api` and `pnpm dev:web`.

Production-like, single process:

```bash
pnpm build                   # builds web/dist
uv run uvicorn app.main:app  # serves the API and the UI at /
```

Containerised full stack (session 15): one command, only the gateway publishes a port.

```bash
docker compose up --build    # needs AI_SERVICE_TOKEN (and the provider keys) in .env
```

The UI is then at **http://localhost:3000** (nginx gateway, which proxies to the internal `ai-service` and adds the
`X-Service-Token`). Checks and troubleshooting: [`docs/deployment-local.md`](docs/deployment-local.md).

To put it on a server (session 15 live, prepared but not deployed): [`docs/deploy-ec2.md`](docs/deploy-ec2.md). See also
[CI/CD](docs/ci-cd.md), [the runbook](docs/runbooks/ai-service-down.md) and [what breaks first](docs/scalability.md).

## Configuration

Everything is set in `.env`; [`.env.example`](.env.example) lists every option with its default.

- **Models:** `LLM_MODELS` is an ordered `<provider>/<model>` list
  (e.g. `anthropic/claude-sonnet-5-5,openai/gpt-4o-mini`). The first is the primary; the rest are
  fallbacks tried when a call fails. Only the keys of the providers you list are required.
- **Guardrails:** always on. Prompt-injection attempts are rejected with **400**; emails, phones
  and IBANs are redacted before reaching the LLM. `MODERATION_ENABLED` adds OpenAI moderation.
- **Exact cache** (`CACHE_ENABLED`): reuses the answer of an identical request. Plain Redis.
- **Semantic cache** (`SEMANTIC_CACHE_ENABLED`): reuses the answer of a near-duplicate description.
  Needs Redis Stack. With `SEMANTIC_CACHE_LOG_ONLY=true` (default) it only logs would-be hits.

- **Logging:** `APP_ENV=development` prints readable console logs; `production` prints one JSON
  line per event. Each LLM call logs latency, tokens and estimated cost.

- **Ingestion** (all optional, defaults shown):

  | Variable | Default |
  |---|---|
  | `DATABASE_URL` | `postgresql+psycopg://estimator:estimator@localhost:5433/estimator` |
  | `CATALOG_PATH` | `data/catalog/catalog.yaml` |
  | `INGESTION_DATA_ROOT` | `data/seed` |
  | `PRESIDIO_SPACY_MODEL` | `es_core_news_md` |
  | `PSEUDONYM_FAKER_LOCALE` | `es_ES` |
  | `PSEUDONYM_HASH_SALT` | `change-me-in-prod` (override outside development) |

Caches are off by default and fail open: if Redis is down, requests still work, uncached.

## API

| Method | Path | Response |
|--------|------|----------|
| `GET` | `/health` | `{"status": "ok"}` |
| `POST` | `/api/v1/estimate` | `EstimationResponse` (`text`, `prompt_version`, `cache_hit`, `audience`, `audience_rule`) |
| `POST` | `/api/v1/estimate/stream` | SSE events: `token`, `done`, `error` |
| `POST` | `/api/v1/estimate/reviewed` | `ReviewedEstimateResponse` (`estimation`, `prompt_version`, `final_verdict`, `iterations`): critic review loop, see below |
| `GET` | `/api/v1/context` | The CAG examples in the prompt |
| `POST` | `/api/v1/sessions` | **201** `{"session_id": "<uuid4>"}` |
| `GET` | `/api/v1/sessions` | `SessionSummary[]` (sessions with at least one turn, most recent first) |
| `GET` | `/api/v1/sessions/{session_id}` | `SessionDetail` (`project_metadata`, `history_turns`, `turns`: what was typed + attachment names + estimate per turn, oldest first, capped by the history window); **404** if unknown |
| `POST` | `/api/v1/sessions/{session_id}/estimate` | `SessionEstimationResponse` (+ `project_metadata`, `history_turns`); `multipart/form-data` with attachments |
| `POST` | `/api/v1/sessions/{session_id}/estimate/reviewed` | `SessionReviewedEstimateResponse` (session turn fields + `final_verdict`, `iterations`): same form as the session estimate, with the critic review loop on the session prompt |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/estimate \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "E-commerce web MVP with a catalog, cart and Stripe payments",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table",
    "language": "en"
  }'
```

- `project_type`: `mobile_app` | `web_saas` | `internal_tool` | `data_pipeline`
- `detail_level`: `summary` | `medium` | `detailed`
- `output_format`: `phases_table` | `line_items` | `narrative`
- `language` (optional): `es` (default) | `en`
- `?prompt_version=v1` (optional, any endpoint): compare an older prompt version side by side.

Errors: invalid input **422**, guardrail rejection **400**, prompt misconfiguration **500**,
LLM provider failure **502**, a dependency that is not available (the vector store, or no embeddings key) **503**. In the stream, failures arrive as an `error` event.

### Sessions and attachments

A session (`POST /api/v1/sessions`) is a conversation about one project. Estimates inside it take
the same typed fields as form fields, the text as `transcript`, and optional PDF or Word files:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/sessions/$SESSION_ID/estimate \
  -F transcript='E-commerce web MVP with a catalog, cart and Stripe payments' \
  -F project_type=web_saas -F detail_level=medium -F output_format=phases_table \
  -F attachments=@spec.pdf -F attachments=@scope.docx
```

**Attachments use local text extraction** (`pypdf` for PDF, `python-docx` for `.docx`): each
file's text is appended to the transcript under `--- attachment: <name> ---`. We chose it over
sending the files to a multimodal Files API because:

- **It keeps the fallback chain working.** A file uploaded to one vendor's Files API does not
  exist for the next model in `LLM_MODELS`; plain text works with any of them.
- **The guardrails see the attachments.** An instruction hidden in a PDF (indirect prompt
  injection) is rejected, and PII in it is redacted, exactly as in the transcript.
- **Caches and RAG keep working on text**, which is also the input for chunking later on.

The cost: images and diagrams are ignored, and scanned PDFs (no text layer) are rejected with a
**400**. Limits: 5 files, 5 MB each, 60,000 extracted characters in total; `.doc`, PDFs that
need a password to open and other types are rejected with **400**. An unknown `session_id` is a **404**. Sessions live in
process memory: a restart forgets them.

**Critic review loop** (`POST /estimate/reviewed`, same body and input guardrails as `/estimate`) (the actor-critic / evaluator-optimizer pattern; the course calls it Actor-Critic-Boss): the
estimate is audited by a *Critic* (a second LLM call that answers JSON: verdict `accept` |
`needs_iteration` | `reject`, plus issues with category, severity and message). A *ReviewLoop* (pure
orchestration, `services/review_loop.py`) re-runs the actor with a trailing `critic_feedback` prompt block
while the Critic asks for another iteration and `REVIEW_MAX_ITERATIONS` (default 3, the maximum number
of actor attempts) allows it; `reject` stops at once. The last draft is always returned with
`final_verdict` (`needs_iteration` means the budget ran out with issues open) and the per-attempt
`iterations` trail. A `needs_iteration` without a critical/major issue counts as `accept`, and a
Critic failure (provider error, invalid JSON) accepts the draft and is logged. **Cost: up to
2 x `REVIEW_MAX_ITERATIONS` LLM calls per request** (one when the first draft is accepted: actor +
critic). `CRITIC_MODEL` (optional `<provider>/<model>`, e.g. a cheaper one) overrides the model;
empty reuses `LLM_MODELS`. Both caches are bypassed. The UI exposes it on session turns through the "Critic review" toggle.

`POST /sessions/{id}/estimate/reviewed` runs the same ReviewLoop on the session conversation (memory, metadata,
audience and history window in the actor prompt; the `critic_feedback` block is added on retries).
Only the final estimate is recorded as the turn (history, compression, metadata, `final_verdict` on
the turn view); drafts are discarded. Same cost: up to 2 x `REVIEW_MAX_ITERATIONS` calls plus the
usual per-turn metadata/summary calls.

**Audience tier**: every estimate endpoint (and the session turn form) accepts an optional `audience`
(`executive` | `pm` | `developer` | `default`; anything else is a **422**). Without it, a pure regex
resolver (`services/audience.py`, no LLM, English and Spanish) infers it from the description in this
order: explicit value, NDA/regulatory/board/investor terms (executive), executive vocabulary, two or
more developer keywords (developer), a session team size of 2 or fewer (developer), delivery
vocabulary such as sprint or roadmap (pm), otherwise `default`. A non-default tier adds one trailing
`audience.j2` block (the `default` prompt is byte-identical to before) and is part of both cache
keys, so two tiers never share an answer. Responses carry `audience` and `audience_rule` (which rule
fired); `GET /sessions/{id}` reports `last_audience` and `last_audience_rule`.

**History** is a sliding window of the last `SESSION_MAX_TURNS` turns (default 6; a turn is a
user message plus the answer). Each call sends the system prompt, rebuilt with the current
project metadata, then the kept turns, then the new message; older turns leave as whole
pairs and are compressed instead of lost: a pair whose user message carries a commitment (NDA,
signed contract, frozen scope, locked budget, compliance regime such as GDPR/HIPAA, hard
deadline, explicit agreement; English and Spanish patterns) is kept verbatim as an *anchor*
(at most `SESSION_MAX_ANCHORS`, default 5, oldest dropped first); every other pair is folded
by a second small LLM call into a running summary capped at `SESSION_SUMMARY_MAX_CHARS`
(default 2000; a failure keeps the previous summary). Both render as one trailing block of the
system prompt (`history_memory.j2`), absent until a turn overflows the window, so the cacheable
prefix is untouched. `GET /sessions/{id}` reports `anchors_count` and `summary_chars`. The history keeps the transcript and only a reference to the attachments
(`[attachments: spec.pdf]`), not their text: replaying up to 60,000 characters on every later
call would multiply the cost, and the facts taken from them already live in the metadata.

**Project metadata** carries the project facts across turns: name, assumed team size, mentioned
technologies and agreed scope. It is injected at the end of the system prompt as a
`<project_metadata>` block (empty on the first turn), after the static prefix, so prompt caching
still applies. After each answer **a second LLM call extracts the facts as JSON** and merges them:
new values replace old ones, technologies accumulate. We chose an LLM extractor over regex
because the agreed scope is semantic, a summary of what the conversation added and removed, which
no pattern can produce; the name or the technologies alone would have fit a heuristic. The cost
is one extra call per turn. Safeguards:

- A failed extraction (provider error, invalid JSON) keeps the previous facts and never fails the
  turn.
- The facts come from user text and land in the system prompt, so every value is checked with the
  prompt-injection heuristics and length-capped before it is stored.
- Session turns skip the response caches: the cache key does not cover the metadata, so a hit
  could replay an answer built on other facts.

### Ingestion

| Method | Path | Returns |
|---|---|---|
| `POST` | `/api/v1/ingestion/runs` | **202** `{job_id, source_name, status}`; body `{"source_name": "<catalog source>"}`; the load + parse runs in the background |
| `GET` | `/api/v1/ingestion/jobs/{job_id}` | `IngestionJobView` (status and counters of the job, stored in Postgres; a failed one names the error type and the file, the details stay in the log); **404** if unknown |

Cleaning and PII pseudonymization exist as libraries (`scripts/ingestion/demo_cleaning.py`,
`demo_pii.py`) but are not yet part of the run. `uv run python -m app.services.ingestion.architecture`
prints the CAG vs RAG recommendation for the project corpus.

### Embedding pipeline and semantic search (sessions 7-8)

`app/embedding_pipeline/` turns historical budgets (JSON) into vectors, persists them in Postgres + pgvector
and searches them by cosine distance. It follows the course reference layout, so it calls the `openai` SDK
directly and is mounted without `/api/v1`.

- `chunker.py` (`JSONStructuralChunker`): structural chunking, one budget component = one chunk, prefixed with
  a header of the parent budget (project, sector, year, main tech). Tokens counted with `tiktoken`.
- `embedder.py` (`OpenAIEmbedder`): `text-embedding-3-small` (1536 dims) in batches of 100, exponential retry
  (1s/2s/4s) on `RateLimitError`, one structlog event per batch, cost at $0.02 per 1M tokens.
- `ingest_service.py`: duplicate check → chunk → one batched embeddings call → document + chunks committed
  together in **one** async transaction. No transaction is open during the embeddings call, and the document is only
  written after it succeeds, so a failing embedder leaves no orphan `documents` row. `source_path` has a unique index:
  a concurrent identical ingest that slips past the check also gets the 409.
- `retriever.py` + `search_router.py`: embed the query with the same model, rank chunks by cosine distance in SQL.
- Storage: `app/persistence/repositories/chunks.py` (`PostgresChunkStore`, asyncpg) behind the `ChunkStore`
  Protocol (`store.py`); tables `documents` and `chunks` from migration `0002_session8_pgvector`.

| Method | Path | Returns |
|---|---|---|
| `POST` | `/embeddings/ingest` | `{document_id, chunks_created, embedding_dimension, ingestion_time_ms}`; body `{"source_path", "document_type", "content": Budget}`; **409** `{"detail": "Document already ingested", "document_id"}` when `source_path` exists, **422** invalid budget, **500** embeddings/DB failure, **503** no `OPENAI_API_KEY` |
| `POST` | `/search` | `{query, k, mode, rerank, search_time_ms, embed_ms, retrieval_ms, rerank_ms, results: [{chunk_id, document_id, chunk_type, content, distance, rrf_score, rerank_score, metadata}]}`; body `{"query", "k": 5, "mode"?, "rerank"?}` (`k` 1-50, bad `mode` or `k` → **422**); with `rerank` on, `RERANK_TOP_N` hits are returned; empty corpus = 200 with no results |
| `POST` | `/search/advanced` | `{query, k, stages, routing: {level, targets, reason}, technique, subqueries, cardinality, ignored_filters, search_time_ms, results: [{...hit, collection, score}]}`; body `{"query", "k": 5, "collections"?, "mode"?, "rerank"?, "routing_enabled"?, "query_transform_enabled"?, "temporal_decay_enabled"?}` (toggles default to the settings). Stages: route (explicit → rules → LLM → all) → query transform (expansion = RRF, decomposition = round-robin) → per-collection × per-sub-query recall → round-robin across collections → rerank (sigmoid on the logits) → temporal decay (dates from the collections registry) → top-`k`. Hard filters (`technologies`, `sectors`, `min_date`, `doc_version`) are accepted but **not applied** yet (the store has no metadata filtering); they come back in `ignored_filters`. **500** reranker missing or store failure; **503** no `OPENAI_API_KEY` |
| `POST` | `/estimate/tasks/hours` | `{tasks: [{module, task, estimated_hours, reliability, has_match, dispersion, neighbors: [{source_id, budget_id, estimated_hours, distance}], hours_range: {low, high, reason} | null}]}` in submission order; body `{"modules": [{"name", "tasks": [{"name", "description"?}]}]}`. Per task: vector k-NN over the `historical_task` chunks (`TASK_HOURS_TOP_K`, default 5), neighbours farther than `TASK_HOURS_DISTANCE_THRESHOLD` (default 0.45) dropped, inverse-distance weighted consensus; no neighbour left = `has_match: false` and no hours. With `SYNTHESIS_ENABLED` (default on), neighbours whose dispersion exceeds `SYNTHESIS_CONTRADICTION_THRESHOLD` (default 0.35) also yield `hours_range` (min..max plus a reason); the point hours stay. Load the corpus first: `uv run python scripts/s10/build_task_corpus.py --ingest` (billed embeddings). Optional contradictions fixture (40h vs 90h for the same task, to see `hours_range`): `uv run python scripts/s11/build_contradictions.py --ingest` (billed). **422** on empty `modules`; **500** store failure; **503** no `OPENAI_API_KEY` |
| `POST` | `/api/v1/estimate/rag` | `{estimate: {summary, line_items: [{component, hours | null, rationale, grounded, sources: [{chunk_id, document_id, evidence}]}], total_hours, confidence, assumptions, insufficient_context, insufficient_reason}, prompt_version, retrieved_chunk_ids, context: [{chunk_id, document_id, budget_id, chunk_type}], citation_report: {total_lines, grounded, dangling, insufficient, dangling_citations: [{line_index, component, chunk_ids}]}, hallucination_report: {total_lines, grounded_lines, degraded_lines, insufficient_lines, judge_used, lines: [{line_index, component, status, numeric_deviation, reason}]} | null}`; body `{"description", "k"?}`. Structured estimate grounded in the retrieved chunks (vector + rerank, `RAG_RETRIEVAL_K`, default 8; prompt `app/prompts/rag/<RAG_PROMPT_VERSION>/`). Input guardrails first (**400** on injection/moderation). Nothing retrieved = `insufficient_context: true` without an LLM call; `total_hours` is recomputed from the grounded lines; a line the sources do not support is `grounded: false` with null hours and no sources. Citations are verified against the retrieved chunk ids (`citation_report`; dangling ones are logged). Quality layer (session 11 live): the retrieved chunks are first compressed to their figure/id lines and edge-loaded (`AUGMENTATION_ENABLED`, `AUGMENTATION_COMPRESS`, `AUGMENTATION_REORDER`; ids preserved); then the hallucination gate (`HALLUCINATION_GATE_ENABLED`) compares each grounded line's hours with the hours its cited chunks record (`HALLUCINATION_NUMERIC_TOLERANCE`, default 0.5 = allowed relative over-estimate) and runs one batched judge call (`HALLUCINATION_JUDGE_MODEL`, default `openai/gpt-4o-mini`; a judge failure falls back to the numeric anchor). A line that cites a chunk that was not retrieved is degraded too. Any degraded line lowers `confidence` to `low` and is listed in `hallucination_report`. **422** invalid body; **502** LLM failure; **503** retrieval failure or no `OPENAI_API_KEY`. Needs the corpus ingested in Postgres |
| `POST` | `/embeddings/index/runs` | `202 {job_id, documents_total, status}`; body `{"documents": [<Budget>, ...], "document_type"?}` (1 to 200 budgets). Adds NEW budgets to the corpus (`chunks` collection, same embedding model, HNSW picks them up on insert) in a background job; a budget already indexed (same `source_path`) is skipped, not an error. **422** empty batch; **503** no `OPENAI_API_KEY` |
| `GET` | `/embeddings/index/jobs/{job_id}` | `{job_id, status, documents_processed, error_message, started_at, finished_at}`; `documents_processed` counts indexed plus skipped. `error_message` names the error type and the budget; the details stay in the log. Jobs left open by a restart become `failed` at the next startup. **404** unknown job |
| `GET` | `/embeddings/index/stats` | `{collections: [{collection, documents, chunks, hnsw_indexed}], total_chunks}` for budgets, transcripts and technical_docs |

`scripts/query_examples.py` ingests the whole sample corpus (idempotent: 409s are skipped; 17 budgets → 60
chunks) and runs five queries (direct match, reformulation, out of domain, ambiguous, very specific), printing
the top-5 with `chunk_id`, distance, `chunk_type` and a content preview. Real, billed embedding calls. Its output
against the sample corpus is in [`output_examples.txt`](output_examples.txt). Inside the container (the compose stack, see [`docs/deployment-local.md`](docs/deployment-local.md); the `ai-service`
migrates on start and the script reads the service token from the container env):

```bash
# every `docker compose` command needs AI_SERVICE_TOKEN, exported or in .env
export AI_SERVICE_TOKEN=...
docker compose up -d --build
docker compose exec ai-service python scripts/query_examples.py
```

From the host, with the API running (`pnpm dev`): `uv run python scripts/query_examples.py`.

`scripts/compare.py` (session 7) embeds two texts and prints their cosine similarity; results of its three
validation pairs: [`app/embedding_pipeline/SANITY_CHECK.md`](app/embedding_pipeline/SANITY_CHECK.md).

```bash
uv run python scripts/compare.py --text-a "OAuth 2.0 authentication backend for fintech" --text-b "JWT-based authorization service for banking app"
```

#### Schema decisions (session 8)

- **Two tables, not one.** A budget produces N chunks: a real one-to-many. One table would copy the document's
  metadata into every chunk row and lose referential integrity. With `documents` → `chunks` and `ON DELETE
  CASCADE`, deleting a budget deletes its chunks; `documents` owns provenance (`source_path`, `ingested_at`),
  `chunks` owns the content and the vectors.
- **`metadata` as JSONB, not columns.** Stable fields (document type, chunk type, dates) are typed columns; what
  the chunker can enrich (sector, main technology, hours, complexity, traceable `chunk_id`) goes to JSONB. The
  GIN index lets us query arbitrary keys without a migration per new key; a key is promoted to a typed column
  only once it becomes a hot filter.
- **`cosine_distance`, not L2 or inner product.** OpenAI embeddings are normalized, so all three would rank the
  same; cosine is the RAG convention and, above all, matches the cosine operator class of the HNSW
  index added live (`halfvec_cosine_ops`, migration 0003). If the query operator and the index's operator class differ, Postgres **silently** ignores
  the index and falls back to a sequential scan.
- **No vector index in migration 0002, on purpose.** With 17 budgets / 60 chunks the sequential scan answers in a
  few hundred ms, and it was the baseline the live session measured HNSW against. The final state of that session
  lives in migration `0003_session8_hnsw_halfvec` (see below). Metadata filters and hybrid search remain out of scope.
- `embedding` is nullable (insert now, embed later in future async ingestion; here both land atomically) and
  `vector(1536)` is hardcoded to `text-embedding-3-small` (changing it means re-embedding the whole corpus).
- Alembic stays sync (psycopg) like session 6 and registers the `vector` type for reflection; the request path
  uses an asyncpg engine whose URL is derived from the same `DATABASE_URL`, so one variable configures both.

#### Session 8 live: HNSW on halfvec, tuning and operations

Migration `0003_session8_hnsw_halfvec` creates `chunks_embedding_halfvec_idx`: HNSW (`m = 16`, `ef_construction =
128`) on the expression `(embedding::halfvec(1536))` with `halfvec_cosine_ops`. The column stays `vector(1536)`;
only the index is half precision (about half the size, indistinguishable results for normalized embeddings).
It is an **expression index**, so `PostgresChunkStore.search` orders by the same `halfvec` cast; a plain
`embedding <=> q` silently falls back to a sequential scan. A unit test pins the compiled SQL.

`estimator-postgres` in `docker-compose.yml` carries build-tuning flags (`shm_size`, `shared_buffers`,
`maintenance_work_mem`, `max_parallel_maintenance_workers`). They are conservative dev values; in production they
scale with the host RAM. Recreate the container after pulling them: `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d estimator-postgres`.

Measurement and maintenance tools live in `scripts/s08/` (dev tools, never part of pytest or CI). Run them from the
repo root with the schema migrated (`uv run alembic upgrade head`) and `OPENAI_API_KEY` set. Those that embed the
benchmark queries or synthetic chunks make **billed** embedding calls.

| Script | What it does |
|---|---|
| `measure_baseline_s08.py` | SQL-only latency of the 5 benchmark queries (1 warm-up + 2 runs), plus a pgvector literal for the psql demos. |
| `sweep_ef_search_s08.py` | Sweeps `hnsw.ef_search`, measures latency and recall against a forced sequential scan, and marks the sweet spot. |
| `compare_indexes_s08.py` | Full-precision vs halfvec index on the 5 queries: top-5, overlap and latency (needs `sql/01_create_hnsw.sql` first). |
| `report_index_sizes_s08.py` | Type, size, `idx_scan` and last use of every index on `chunks` (read-only, no billed calls). |
| `insert_synthetic_chunks_s08.py` | Inserts synthetic chunks with real embeddings (`count`, default 100; `30000` fattens the corpus). Clean up with `DELETE FROM documents WHERE document_type = 'synthetic_test';`. |

SQL snippets in `scripts/s08/sql/` run in psql, which lives in the Postgres container (`docker compose` needs `AI_SERVICE_TOKEN`, exported or in `.env`):

```bash
docker compose exec -T estimator-postgres psql -U estimator -d estimator < scripts/s08/sql/01_create_hnsw.sql
docker compose exec estimator-postgres psql -U estimator -d estimator   # interactive: paste blocks
```

| Order | Snippet | Topic |
|---|---|---|
| 1 | `01_create_hnsw.sql` | Teaching step: full-precision HNSW (`vector_cosine_ops`, `chunks_embedding_idx`) |
| 2 | `02_test_antipatron.sql` | Silent antipattern: `<=>` vs `<->` (and the missing cast) with `EXPLAIN ANALYZE` |
| 3 | `03_create_halfvec.sql` | The halfvec index (already created by the migration; `IF NOT EXISTS`) and size comparison |
| 4 | `04_monitoring_queries.sql` | Monitoring with `pg_stat_user_indexes` |
| 5 | `05_maintenance_cycle.sql` | ANALYZE, VACUUM, REINDEX CONCURRENTLY |
| 99 | `99_revert_live_session.sql` | Rehearsal cleanup: drops the teaching index and extra synthetic rows, keeps the migration's index |

The canonical monitoring query:

```sql
SELECT indexrelname, idx_scan, last_idx_scan,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE relname = 'chunks'
ORDER BY idx_scan DESC;
```

A vector index with `idx_scan = 0` after serving semantic queries almost surely means the query does not match the
index (wrong operator class, or the `halfvec` cast is missing). For a no-index baseline, use `SET enable_indexscan =
off;` in a psql session instead of dropping the migration's index.

## Tests

```bash
pnpm test            # API (pytest) then UI (Vitest)
pnpm test:api        # API only
pnpm test:web        # UI only
pnpm lint            # ESLint
```

Tests never call a real LLM, Redis, Postgres or the spaCy model. The pre-commit hook runs the same checks as CI.
`tests/integration/` drives whole session flows over HTTP with `httpx.AsyncClient`; its fake
LLM answers from the prompt it receives, so they prove that context reaches the model and flows
across turns, not how well a real model uses it.

## Evals

A golden dataset (`evals/golden_dataset.json`: varied project types, detail levels, formats, ES and EN,
plus an insufficient-information case) is run through the real estimation pipeline and scored with
deterministic metrics: schema adherence (the production output check), total hours within the case
bounds (parsed from the Markdown total) and keyword recall.

```bash
pnpm evals                                         # all cases
uv run python -m evals.run --case mobile-delivery-detailed-en --threshold 0.8 --prompt-version v3
```

**Cost warning:** every case is a real, billed LLM call using your `.env` keys and `LLM_MODELS`.
The response caches are never used, so each run reaches the model. The command exits non-zero when
the aggregate score is below `--threshold` (default 0.8). `pytest` never runs evals.

## Stress tests

`evals/stress/` holds the CAG stress-test harness (scenarios, metrics and a runner). Results and
conclusions are in [evals/stress/REPORT.md](evals/stress/REPORT.md).

```bash
uv run python -m evals.stress.run --help
```

**Cost warning:** it makes real, billed LLM calls; it is never part of pytest or CI.

## Retrieval evaluation (hybrid search + reranking)

`POST /search` accepts `"mode": "vector" | "hybrid"` and `"rerank": true | false` (defaults: `SEARCH_MODE`,
`RERANK_ENABLED`). `evals/retrieval/` compares the four combinations on a hand-labelled golden set (precision@5 and
latency). Results and conclusions: [evals/retrieval/REPORT.md](evals/retrieval/REPORT.md).

```bash
uv run python -m app.embedding_pipeline.verify_reranker   # downloads and checks the cross-encoder
uv run python -m evals.retrieval.run --repeats 10         # needs Postgres (migrated + ingested) and OPENAI_API_KEY
```

## RAG generation evaluation (RAGAS)

`evals/generation/` scores the RAG estimate generator (`POST /api/v1/estimate/rag`) on queries q1-q5 of the same golden set
(each has a `ground_truth` derived from the recorded budget hours) with faithfulness, answer relevancy, context precision
and context recall. Method and (pending) results: [evals/generation/REPORT.md](evals/generation/REPORT.md).

```bash
uv run python -m evals.generation.ragas_run   # BILLED; needs Postgres with the corpus, OPENAI_API_KEY and the LLM_MODELS keys
uv run python -m evals.generation.ragas_run --gate --config full   # BILLED; exit 1 on a regression vs evals/generation/baseline.json
uv run python -m evals.generation.ragas_run --compare               # BILLED; every stage config (baseline, gate, augment, full)
```

`scripts/s11/demo_dangling_citation.py` shows the citation check offline (no LLM, no DB).

## Evaluation and monitoring of the running service (session 16)

`evals/deployed/` has a golden set that is sent over HTTP to a running service (local or deployed), and a dashboard with the
latency, cost and error rate read from its logs. How to run and read them: [docs/evaluation.md](docs/evaluation.md).

```bash
uv run python -m evals.deployed.run --base-url http://localhost:8000 --limit 1      # BILLED: one estimate per case
uv run python -m evals.deployed.dashboard --log-file ai.log --html dashboard.html   # free
```

## Estimation agent (session 12)

A hand-written agent loop (no framework) over the OpenAI Responses API turns a meeting transcript into an estimate. It
decides per component how many `search_budgets` calls to make (vector + rerank over the corpus), costs them with the
deterministic `calculate_estimate`, checks with `validate_estimate`, and returns the estimate plus a trace (reasoning
summary, action, observation per step). Code: `app/services/agent/`; settings `AGENT_MODEL` (default `openai/gpt-6.2-sol`),
`AGENT_REASONING_EFFORT` (`medium`), `AGENT_MAX_ITERATIONS` (10, the loop guard), `AGENT_SEARCH_K` (5).

```bash
# BILLED; needs Postgres with the corpus ingested and OPENAI_API_KEY. Cheap loop debugging first:
uv run python scripts/s12/run_agent.py data/transcripts/session12_simple.txt --model openai/gpt-6.1-terra --effort low
uv run python scripts/s12/run_agent.py data/transcripts/session12_complex.txt --out docs/session-12-trace-complex.txt
```

### The agent in the estimation wizard (session 12 live)

The agent also drives the two wizard steps around the human review gate, as two endpoints under `/api/v1/estimate/agent`:

| Endpoint | What it does |
|---|---|
| `POST /structure` | One reasoned turn, no tools, no hours: decomposes a brief (`description`, 20-20000 chars) into modules and tasks. Returns the tree, `confidence`, `reasoning` and the one-step `agent_trace`. |
| `POST /hours` | HYBRID. The deterministic per-task consensus (`/estimate/tasks/hours`) runs first; only the tasks it could not ground (no match, contradicting neighbours, reliability under `AGENT_RECOVERY_MIN_RELIABILITY`) go to the agent, which reformulates searches over the historical tasks and derives hours with the same deterministic consensus (`derive_task_hours`). Returns the per-task rows, `agent_trace`, `flagged`, `recovered` and `stopped_reason`; the agent is not called when nothing is flagged. |

Both are **off by default**: with `AGENT_ENDPOINT_ENABLED=false` they answer 404, because a billed agent loop must not be
exposed without auth. The input guardrails run on the brief, the optional `persona` and every task text (400 on a prompt
injection). Other new settings: `AGENT_SEARCH_DISTANCE_THRESHOLD` (0.6) and `AGENT_RECOVERY_MIN_RELIABILITY` (0.35).
`uv run python scripts/s12/run_agent.py data/transcripts/session12_meridiano.txt --wizard` runs both phases from the CLI (billed).

## Estimation graph (session 13)

The estimation flow as a multi-agent LangGraph `StateGraph` (`app/services/graph/`) with two human gates, a per-task
fan-out and retry / timeout / fallback robustness.

```
START -> classifier_agent ==Command==> structure_agent -> human_gate_structure (interrupt #1)
  -- fan_out_hours --> Send(estimate_task_hours) x N tasks | recover_and_handover (no tasks) | END (rejected)
  estimate_task_hours -> recover_and_handover (join) ==Command==> analysis_agent
  -> human_gate_analysis (interrupt #2) -- route_after_gate2 --> proposal_agent -> END | END
  any LLM / retrieval node, once its retries are exhausted -> fallback (needs_review) -> END
```

- `classifier_agent`: one structured call, returns the complexity and a reformulated brief; hands over with `Command(goto=...)`.
- `structure_agent`: the session 12 `StructureAgent` (module -> task tree, no hours); its reasoning effort comes from the
  complexity (`GRAPH_STRUCTURE_EFFORT_BY_COMPLEXITY`).
- **Gate 1** (`structure_review`): the run pauses with the structure. Resume with
  `{"approved": bool, "modules": [{"name", "tasks": [{"name", "description"}]}]}` (`approved` defaults to true; `modules`
  is the edited tree, omit it to accept the proposal). Not approved ends the run with `status = "rejected"`.
- `estimate_task_hours`: one parallel branch per approved task (`Send`), a deterministic vector lookup
  (`TaskHoursEstimator.estimate_one`); the keyed `merge_task_hours` reducer keeps one row per `(module, task)`.
- `recover_and_handover` (join): flags the rows with no match / contradicting analogs / low reliability (the wizard's rules,
  `services/agent/hours_merge.py`) and runs the session 12 recovery agent ONCE over them, only when something is flagged.
  Recovered analogs that still contradict each other keep an `hours_range`. Builds the estimate (hours, days = hours / 8 with halves rounded up and at least 1, grounded ratio, confidence) and hands over to `analysis_agent`.
- `analysis_agent`: a reliability report (weak points, summary) for an informed review; the grounded ratio is deterministic.
- **Gate 2** (`final_review`): pauses with the estimate, the report and the errors so far. Resume with
  `{"validated": bool, "estimate_overrides": {...}, "want_proposal": bool}`; overrides are merged over the estimate and the
  totals recomputed. Text edited at either gate goes through the input guardrails (400, still paused). `status` becomes `validated` or `needs_review`.
- `proposal_agent`: a commercial proposal, only when `want_proposal` and `GRAPH_PROPOSAL_ENABLED`.

**Contract change.** `POST /api/v1/estimate/graph` no longer returns a finished estimate: it runs to the first gate and
returns a run state; the client drives the rest with `resume`. The pre-work response (requirements, components, budget
matches) is gone.

| Endpoint | What it does |
|---|---|
| `POST /api/v1/estimate/graph` | `{transcript, estimation_id?}` -> `GraphRunState` paused at gate 1. `estimation_id` is the checkpointer `thread_id` (random when omitted; no slashes or control characters, 422). 409 when it already has a run, except one cut short by a restart: the same request continues it. |
| `POST /api/v1/estimate/graph/{id}/resume` | `{decision}` -> the next `GraphRunState` (paused at gate 2, or completed). 409 when nothing is pending (completed or unknown id) or another request for the id is running; 422 for an invalid decision (unknown field, empty `modules`, negative hours, missing names), and the run stays paused. |
| `GET /api/v1/estimate/graph/{id}/state` | The current snapshot, so a client can recover a paused run. 404 for an unknown id. |
| `POST /api/v1/estimate/graph/{id}/proposal` | Drafts a commercial proposal from the run's estimate. Stateless: the graph is not mutated. 409 without an estimate, 404 for an unknown id or when `GRAPH_PROPOSAL_ENABLED=false`. |

`GraphRunState`: `state` (`running` / `paused` / `completed`), `status` (`validated` / `needs_review` / `rejected` / null),
`pending_gate {gate, estimation_id, payload}`, `complexity`, `structure`, `task_hours`, `estimate`, `analysis_report`,
`proposal`, `errors`.

**Robustness** (`services/graph/resilience.py`, native LangGraph per node): every attempt of an LLM / retrieval node is
capped by `GRAPH_NODE_TIMEOUT_SECONDS`; transient failures (`LLMProviderError`, `RetrievalError`, timeouts) are retried with
exponential backoff (`GRAPH_RETRY_MAX_ATTEMPTS`, `GRAPH_RETRY_INITIAL_INTERVAL`); when retries run out an error handler turns
the failure into a `Command`: the run goes to the `fallback` node and ends `needs_review` with the error in `errors` (a 200,
not a 502). A task whose lookup keeps failing degrades to an unmatched row (flagged for recovery) so its siblings continue;
a failed proposal only records an error and keeps the validated status.

**Off by default**: `GRAPH_ENDPOINT_ENABLED=false` answers 404 on every route (billed LLM calls, no auth). Input guardrails on
the transcript (400 on a prompt injection); 503 when the graph could not be built at startup.

| Setting | Default | Meaning |
|---|---|---|
| `GRAPH_ENDPOINT_ENABLED` | `false` | Gates the endpoints; the Postgres checkpointer and the graph are only opened when `true`. |
| `GRAPH_CLASSIFIER_MODEL` | `openai/gpt-4o-mini` | `<provider>/<model>` of the classifier agent. |
| `GRAPH_ANALYSIS_MODEL` | `openai/gpt-4o` | `<provider>/<model>` of the analysis agent. |
| `GRAPH_PROPOSAL_MODEL` | `openai/gpt-4o` | `<provider>/<model>` of the proposal agent. |
| `GRAPH_PROPOSAL_ENABLED` | `true` | Allows the proposal node and `POST /graph/{id}/proposal`. |
| `GRAPH_STRUCTURE_EFFORT_BY_COMPLEXITY` | `{"low":"low","medium":"medium","high":"high"}` | JSON: reasoning effort of the structure agent per complexity. |
| `GRAPH_RETRY_MAX_ATTEMPTS` | `3` | Attempts (first included) of an LLM / retrieval node before the fallback. |
| `GRAPH_RETRY_INITIAL_INTERVAL` | `0.5` | Seconds before the first retry; doubles each time. |
| `GRAPH_NODE_TIMEOUT_SECONDS` | `120` | Cap on one attempt of a node. |
| `GRAPH_CHECKPOINTER_CONNECT_TIMEOUT` | `5` | Seconds before an unreachable Postgres fails the checkpointer at startup. |
| `LOGFIRE_SERVICE_NAME` | `estimator-cag` | Service name of the traces. |
| `LOGFIRE_TOKEN` | unset | Read by the Logfire SDK: traces are exported only when it is set. |

The graph also reads `AGENT_MODEL`, `AGENT_RECOVERY_MIN_RELIABILITY`, `AGENT_SEARCH_*` and the `TASK_HOURS_*` settings.
`GRAPH_EXTRACTION_MODEL`, `GRAPH_CLASSIFICATION_MODEL` and `GRAPH_SEARCH_K` (pre-work) were removed.

**Checkpointer.** `AsyncPostgresSaver` on the project Postgres (the DSN is derived from `DATABASE_URL`; it creates its own
`checkpoints*` tables next to the pgvector ones, `setup()` runs at startup). A failure to open it is logged
(`graph_init_failed`) and never blocks boot. **Logfire** (`app/observability.py`): one trace per request with one span per
node, plus FastAPI and httpx instrumentation (and LiteLLM when the optional `logfire[litellm]` extra is installed).
Nothing is sent without `LOGFIRE_TOKEN`.

```bash
# BILLED; needs Postgres with the corpus ingested and OPENAI_API_KEY. Runs to gate 1 and prints the pause payload.
uv run python scripts/s13/run_graph.py --memory                                   # stops at gate 1
uv run python scripts/s13/run_graph.py --memory --auto-approve --proposal         # plays the human at both gates
LOGFIRE_TOKEN=... uv run python scripts/s13/run_graph.py --auto-approve           # Postgres checkpointer + exported trace
```

## Supervisor graph (session 14 pre-work)

A second, independent graph (`app/services/graph/supervisor/`) hand-built with `StateGraph` + `Command`: a **supervisor** LLM
decides which of four specialised agents acts next, each agent can only reach its own tool, and a **human review gate**
pauses the run when the estimate is not reliable. The S13 graph and its endpoints are untouched.

```
START -> supervisor --Command(goto)--> requirements_extractor | budget_searcher | estimate_generator | coherence_validator
          ^                                (each agent has a static edge back to the supervisor)
          \-- "finish" --> human_review_gate --> END   (interrupt() when a review signal fires)
```

| Agent | Tool (least privilege) | What it does |
|---|---|---|
| `supervisor` | none | Picks the next agent from a compact state digest (`SupervisorDecision`). |
| `requirements_extractor` | none | Two structured LLM calls: requirements, then components. |
| `budget_searcher` | `search_budgets` | One historical search per component. |
| `estimate_generator` | `calculate_estimate` | Deterministic hours (median reference + 15% contingency); no LLM, hours never come from model text. |
| `coherence_validator` | `validate_estimate` | Guardrails plus a deterministic confidence score; writes facts, never the verdict. |

**The model routes, but fenced.** Step budget (`SUPERVISOR_MAX_STEPS`, then it finishes), a legality guard (inputs must exist and
an agent that already acted, even with an empty result, is never re-dispatched) and a deterministic fallback ladder when the
model fails or proposes something illegal. Every decision is a row of `routing_history` (step, agent, reason, source
`llm`/`fallback`/`limit`), a `supervisor_route` log event and a Logfire span.

**Least privilege + audit.** Every tool call goes through `guarded_dispatch`: a call outside the agent's allowlist is never
executed, is logged at error level (`agent_privilege_denied`) and recorded as a `denied` contribution (with
`SUPERVISOR_PRIVILEGE_STRICT=true` it raises `PrivilegeViolation`). Every action emits an `agent_action` event and an
`agent_contributions` row (agent, tool, sha256 args digest, outcome, duration), so a run is reconstructible from the state or the log.

**Review gate.** The gate pauses (`interrupt()`) when the confidence is below `SUPERVISOR_CONFIDENCE_THRESHOLD`, an estimate is
outside its historical range, or fewer than `SUPERVISOR_MIN_GROUNDED_RATIO` of the components have a precedent; otherwise the run
completes unattended. Resume with `approve`, `adjust` (overrides merged, total and summary recomputed, the old range dropped) or `reject`.

| Endpoint | |
|---|---|
| `POST /api/v1/estimate/supervisor` | `{transcript, estimation_id?}` -> `SupervisorRunState`: `completed`, or `paused` with `status: "awaiting_human_review"` (derived, never stored) and `pending_review`. Same rules for `estimation_id` and for a run cut short as the graph above. |
| `POST /api/v1/estimate/supervisor/{id}/resume` | `{decision: approve\|adjust\|reject, estimate_overrides?, note?}` -> the final state. 409 when not paused or another request for the id is running, 422 for invalid hours, an unknown field, empty `components` or overrides without `adjust`, 404 for an unknown id. |
| `GET /api/v1/estimate/supervisor/{id}/state` | The current snapshot: `running`, `paused` or `completed` (routing history, audit trail, privilege violations). 404 for an unknown id. |

**Off by default**: `SUPERVISOR_ENDPOINT_ENABLED=false` answers 404 on every route (billed LLM calls, no auth). Guardrails on the
transcript (400), 503 when the graph could not be built. Both graphs share ONE checkpointer, opened when either flag is on;
the supervisor's thread ids are `s14:<estimation_id>`. Retries and timeouts reuse the `GRAPH_*` settings.

| Setting | Default | Meaning |
|---|---|---|
| `SUPERVISOR_ENDPOINT_ENABLED` | `false` | Gates the endpoints. |
| `SUPERVISOR_ROUTER_MODEL` | `openai/gpt-4o-mini` | `<provider>/<model>` of the supervisor's routing call. |
| `SUPERVISOR_EXTRACTION_MODEL` | `openai/gpt-4o-mini` | `<provider>/<model>` of the extractor's two calls. |
| `SUPERVISOR_MAX_STEPS` | `8` | Supervisor decisions before it is forced to finish. |
| `SUPERVISOR_CONFIDENCE_THRESHOLD` | `0.6` | Confidence under which the gate pauses. |
| `SUPERVISOR_MIN_GROUNDED_RATIO` | `0.5` | Fraction of components with a precedent under which the gate pauses. |
| `SUPERVISOR_PRIVILEGE_STRICT` | `false` | Raise on a privilege violation instead of denying and recording it. |
| `SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS` | `200` | Length of the args preview in the audit log. |
| `SUPERVISOR_COMPETITION_ENABLED` | `false` | Session 14 live: price two stances and synthesize a range (below). |
| `SUPERVISOR_DIVERGENCE_PENALTY` | `0.4` | Confidence lowered by `penalty * divergence ratio` (ratio capped at 1). |
| `SUPERVISOR_PERSISTENCE_ENABLED` | `false` | Session 14 live: sandboxed `persistence_agent` after an approving gate; the gate then always pauses. |

### Session 14 live: competition, write sandbox, edge cases, failure modes

Everything below is behind flags that default to off: with both off the pre-work graph, endpoints and tests behave the same.

* **Competition** (`competition.py`, `SUPERVISOR_COMPETITION_ENABLED`). Inside `estimate_generator`, a small subgraph prices the same
  budget matches twice in ONE superstep (two edges from `START`, fan-in by an `operator.add` reducer): a **conservative** stance
  (75th percentile of the references + 30% contingency) and an **aggressive** one (25th percentile + 5%), against the baseline
  median + 15%. Both are deterministic: hours never come from model text. `compute_divergence` is pure arithmetic
  (`spread / midpoint`); the range is `[aggressive total, conservative total]`, never an average. One LLM call (`synthesize_*.j2`)
  writes only the assumptions and open questions, and its failure keeps the range with an empty narrative. The ratio lowers the
  deterministic confidence by `SUPERVISOR_DIVERGENCE_PENALTY * ratio`, so a wide spread can trip the review gate alone. The
  response carries `proposals`, `divergence`, `competition` (range, assumptions, open questions) and `estimate.range`.
* **Write sandbox** (`sandbox.py`, `store.py`, `SUPERVISOR_PERSISTENCE_ENABLED`). The one write lives in its own agent,
  `persistence_agent`, which runs after the gate (`gate -> persistence_agent -> END`). Three layers: grants with a risk
  (`READ`/`WRITE`/`IRREVERSIBLE`, verified when the graph is built), a pure `guard_action` (granted tool, allowlisted arguments,
  `estimation_id` equal to the run, a recorded human approve/adjust for an irreversible tool) and an audit of every intent, the
  denied and deferred ones included (`agent_privilege_denied` / `agent_action_deferred` / `agent_action`, redacted preview + full
  sha256). With persistence on, the gate always pauses: the pause authorizes the write. A rejected run is never saved
  (`persistence.error = awaiting_human_approval`). The target is the injected `EstimateStore` Protocol (in-process, write-once and
  idempotent per run); there is no migration and no process isolation (session 15).
* **HITL edge cases**: `data/transcripts/s14_edge_cases/{low_confidence,no_precedent,out_of_historical_range}.txt`, each built to
  trip one review trigger; `tests/test_supervisor_edge_cases.py` asserts which reason fires (with fakes).
* **Failure modes**: `scripts/s14/failure_modes/` (routing that never converges, a channel without a reducer, an interrupt resumed
  on another thread), each showing the broken and the fixed behaviour, pinned by `tests/test_supervisor_failure_modes.py`.

```bash
# BILLED; needs Postgres with the corpus ingested and OPENAI_API_KEY. data/transcripts has an edge case (pauses) and a happy path.
uv run python scripts/s14/run_supervisor.py --memory                                   # edge case: stops at the gate
uv run python scripts/s14/run_supervisor.py data/transcripts/sample_transcript_happy_path.txt --memory
uv run python scripts/s14/run_supervisor.py --memory --decision approve --note "ok"   # plays the human at the gate
uv run python scripts/s14/run_supervisor.py data/transcripts/s14_edge_cases/no_precedent.txt --memory --compete --persist --decision approve
```

## Project structure

```
app/            # FastAPI: routers, schemas, services (LLM, cache, guardrails, ingestion), persistence (Postgres + pgvector), prompts, embedding_pipeline/
alembic/        # database migrations
data/           # ingestion catalog, seed files and budgets_sample.json (embedding pipeline)
web/src/        # React UI: api client, components, hooks
tests/          # pytest
evals/          # golden dataset, metrics and CLI runner (real LLM calls; dev tool); stress/ harness; deployed/ golden set over HTTP and log dashboard
gateway/        # nginx gateway image (serves web/dist, proxies the API, injects the service token)
scripts/        # dev runner, CI scripts, ingestion/ demos and preflight, compare.py (cosine similarity), query_examples.py (semantic search), s08/ (HNSW measurement and maintenance tools), s12/ (agent runner, billed), s13/ (graph runner, billed), s14/ (supervisor runner, billed; failure_modes/ reproductions), s15/ (container failure modes), deploy/ (corpus dump and restore, server deploy, smoke test)
deploy/         # production server: Caddyfile, bootstrap, systemd unit, .env template (with docker-compose.prod.yml)
docs/           # deployment, CI/CD, runbook, evaluation, UI-API contract, architecture diagrams, screenshots, sample descriptions
```

## Contributing

Layers, conventions, recipes, the PR flow (protected `main`, CodeRabbit) and the definition of
done live in [AGENTS.md](AGENTS.md).
