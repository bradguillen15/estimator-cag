# Session 10 live: advanced retrieval port

Branch: `session-10/live` (stacked on `session-10/pre-work`, PR #15). PR base: `session-10/pre-work`.

## Objective

Port the reference live session 10 (`../ai-engineering`, `origin/session_10` → `origin/session_10_live`, under
`estimator/`) into our layout: round-robin fusion, temporal decay, query transformation, multi-index collections with a
rule/LLM router, the advanced retrieval pipeline and endpoint, the extended retrieval eval and task-level hours.

## Why

Keep one stacked PR per course session (10 pre → 10 live → 11 pre → 11 live) so each is reviewable on its own, and
have the retrieval stack session 11 builds on.

## Scope and constraints

- Retrieval code lands in `app/embedding_pipeline/` (course reference layout, AGENTS §7 #12); persistence in
  `app/persistence/`; LLM SDK calls only in `app/services/llm/`; settings in `app/config.py` + `.env.example`.
- Skipped (no host in our app, they depend on the reference session 9 RAG estimator): `estimate_stages` (`/structure`,
  `include_hours`), `rag/estimator.py`, `prompt_builder.py`, `runtime_config.py` + config API, auth key and rate limiter
  on the advanced router, UI toggles.
- Multi-index decision: keep the existing `chunks` table as the budget collection (no rename to `budget_chunks`) and add
  `transcript_chunks` + `technical_doc_chunks` in migration `0005`. Same behaviour as the reference, without touching the
  HNSW `halfvec` index and the `0004` generated column. Reference `0004_session10_multi_index` collides with our `0004`.
- Tests never touch Postgres, Redis or real LLM/embedding APIs (fakes, patched `litellm`).
- About 400 authored lines per task is a planning heuristic only; generated data (`task_corpus.json`) is excluded.

## TDD

Mode: off (no project/session configuration enables it). Ordinary functional checks per task.
Runner: `pnpm test:api` (`scripts/ci/api.sh`, `uv run pytest`). Pre-commit runs the same scripts (needs Node 24 on PATH).

## Tasks

- [x] T1 Round-robin fusion + temporal decay (pure) — `fusion.py`, `temporal.py`, optional `document_date` on `SearchHit`; tests ported. Route: delegated writer. Commit: b46534c. Evidence: `pnpm test:api` green (pre-commit), 13 new tests pass; `sigmoid` helper lives in `temporal.py`.
- [x] T2 Query-transform heuristics, schemas and new settings — `query_transform.py`, `config.py`, `.env.example`. Route: delegated writer. Commit: f04c7ff. Evidence: `pnpm test:api` green (pre-commit), 5 new tests. `.env.example` NOT updated: write blocked by a permission deny rule; the 8 new vars must be added by the user (see Progress).
- [x] T3 Structured-output LLM method in `app/services/llm/` (JSON schema via LiteLLM) and LLM transform path. Route: delegated writer. Commit: d5c52c0. Evidence: `uv run pytest` all green, pre-commit green; `StructuredLLMProvider.complete_structured` + sync `transform_query(query, provider, ...)`.
- [x] T4 Multi-index persistence — migration `0005`, models, repository, `ChunkStore` collection/filter params, fakes and tests. Route: delegated writer. Commit: 35299c0. Evidence: `uv run pytest` all green; `alembic upgrade 0004:head --sql` and downgrade `--sql` render; NOT run against a live Postgres (manual check pending). `Collection` enum in `embedding_pipeline/schemas.py`; `collection=`/`chunk_types=` kwargs on `search`/`search_lexical`, `collection=`/`chunk_type=` on `add_document_with_chunks`.
- [x] T5 Collections registry + router (explicit → rules → LLM classifier → all). Route: delegated writer. Commit: 805f551. Evidence: `uv run pytest` all green; 11 new tests (`test_collections.py`, `test_collection_router.py`). `collections.py` (specs, `HardFilters`, `match_rules`) and `collection_router.py` (sync `route(query, provider, explicit=, enabled=, max_targets=, model=)` -> `RoutingDecision`, level explicit/rules/classifier/fallback/disabled).
- [x] T6 Multi-index corpus — `transcripts_sample.json`, `technical_docs_sample.json`, ingest script. Route: delegated writer. Commit: fb59bd9. Evidence: `uv run pytest` all green; 3 new tests (`test_multi_index_corpus.py`: json -> chunks, ingest through `FakeChunkStore` with fake embedder, idempotent re-run). Samples copied verbatim (English, 5 transcripts TR-*, 4 docs DOC-*). Script `scripts/s10/build_multi_index_corpus.py` NOT run (billed embeddings, needs Postgres).
- [x] T7 Advanced pipeline + endpoint (route → transform → per-collection hybrid → fuse → rerank → decay). Route: delegated writer. Commit: 0da5c67. Evidence: `uv run pytest` all green; 18 new tests (`test_advanced_pipeline.py`: fusion helpers, stage wiring with fakes, `POST /search/advanced`). `retriever.recall_one` + `CollectionHits` extracted (SemanticRetriever behaviour unchanged); `advanced_pipeline.py` (`StageConfig`, `advanced_retrieve`, `AdvancedRetriever`), `advanced_search_router.py`, `get_advanced_retriever` in `dependencies.py`. Hard filters accepted but NOT applied (store cannot filter on metadata), reported in `ignored_filters`.
- [x] T8 Retrieval eval extension (configs E–H, golden Q6–Q8, `relevant_source_ids`, REPORT). Route: delegated writer. Commit: see git log. Evidence: `uv run pytest` all green; `evals/retrieval/run.py` now `NamedConfig`/`StageConfig` A–H through `AdvancedRetriever`, end-to-end latency, `relevant_ids`/`source_id_of` helpers; golden q6–q8 added (existing 5 intact); REPORT.md has an E–H section marked results pending. Eval NOT run (billed, needs Postgres).
- [x] T9 Task-level hours — task corpus generator + data, `chunk_type` filter, `task_hours.py`, router, schemas. Route: delegated writer. Commit: see git log. Evidence: `uv run pytest` all green; `scripts/s10/build_task_corpus.py` (offline, seeded; 60 projects / 1543 tasks, deterministic re-run byte-identical), `task_hours.py` (`_consensus`, `TaskHoursEstimator`, vector k-NN `chunk_types=['historical_task']`, threshold drops neighbours), `POST /estimate/tasks/hours`, `get_task_hours_estimator`, settings `task_hours_top_k`/`task_hours_distance_threshold`. Added optional `BudgetComponent.module` (chunk text + metadata) and widened `Sector` to 8 values (generated corpus needs them). Ingest NOT run (billed, Postgres). `.env.example` pending: TASK_HOURS_TOP_K=5, TASK_HOURS_DISTANCE_THRESHOLD=0.45.

Delegation trigger evidence: understanding needed 4+ files (mapping delegated); each task touches 2+ non-trivial files.

## Acceptance criteria

- Each task: its tests pass and `pnpm test:api` is green; one Conventional Commit per task.
- `uv run alembic upgrade head` applies `0005` on a live Postgres (manual check, not CI).
- README/AGENTS updated for new endpoints, settings and modules.

## Progress

- Branch created from `session-10/pre-work`. Mapping done (reference diff vs our layout).
- T1 done (b46534c).
- T3 done (d5c52c0).
- T4 done (35299c0).
- T5 done (805f551). T6 done (fb59bd9). T7 done (see git log).
- T8 done, T9 done (see git log).
- T2 done (f04c7ff); `.env.example` edited by the user (agent access to `.env.*` is denied by user settings), committed with user permission in b600ad9: RETRIEVAL_ROUTING_ENABLED=true, QUERY_TRANSFORM_ENABLED=true, TEMPORAL_DECAY_ENABLED=false, TEMPORAL_DECAY_HALF_LIFE_DAYS=900, ROUTER_MODEL=openai/gpt-4o-mini, QUERY_TRANSFORM_MODEL=openai/gpt-4o-mini, QUERY_MAX_SUBQUERIES=4, ROUTER_MAX_TARGETS=3.

## Next step

manual checks (alembic 0005 on live Postgres, billed eval run) and PR.
