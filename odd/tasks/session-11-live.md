# Session 11 live: RAG quality port

Branch: `session-11/live` (stacked on `session-11/pre-work`, PR #17). PR base: `session-11/pre-work`.

## Objective

Port the reference live session 11 (`../ai-engineering`, `origin/session_11` → `origin/session_11_live`, under
`estimator/`) into our layout: context augmentation (extractive compress + edge-loaded reorder), a hallucination gate
(numeric anchor + batched judge), dispersion-based hour ranges for task hours, corpus expansion as a background job with
stats, the contradictions fixture, and staged/gated generation evals.

## Why

One stacked PR per course session; session 12 builds on the quality layer of the RAG generator.

## Scope and constraints

- Skipped (depend on things we never ported): `estimate_stages` `/verify` and assemble flags, `runtime_config` + config
  API (toggles become plain settings), auth/rate limit, Rails UI, the reference `0005_session11_hnsw_multi_index`
  migration (our `0003` and `0005_session10_multi_index` already create HNSW `halfvec` indexes on all three chunk tables),
  LLM-phrased synthesis reason and LLM compression.
- Decisions (sensible defaults, no product fork): the gate verdict is surfaced as an optional, additive
  `hallucination_report` on the RAG response; judge default `openai/gpt-4o-mini` (matches the other small-model
  settings); corpus expansion writes budgets into `chunks` only (stats read all three tables); `hours_range` added to
  `TaskHoursEstimate` as nullable (additive contract change).
- Layering per AGENTS.md: services get provider/settings by constructor injection; LLM only via
  `StructuredLLMProvider.complete_structured`; retrieval code in `app/embedding_pipeline/`.
- Billed scripts/evals (contradictions ingest, gated RAGAS runs) never run in tests/CI.
- `.env.example` is not accessible to agents: new settings are listed for the user.

## TDD

Mode: off. Runner: `pnpm test:api` (`uv run pytest`); pre-commit runs the CI scripts (Node 24 on PATH).

## Tasks

- [x] L1 Settings: gate, augmentation and synthesis flags/thresholds in `config.py`. Route: delegated writer. Folded into the L2 commit (no consumer on its own); evidence: 9 settings added, `uv run pytest` green.
- [x] L2 Augmentation (`app/services/rag/augmentation.py`) wired between retrieval and context assembly. Route: delegated writer. Evidence: `tests/test_rag_augmentation.py` (7 tests), full suite green; estimator constructor flags default off, DI passes settings. Commit: 383dbb1 (L1+L2).
- [x] L3 Hallucination gate (`app/services/rag/hallucination.py`, schemas, estimator wiring, `hallucination_report`). Route: delegated writer. Evidence: `tests/test_rag_hallucination.py` (10 tests), full suite green. Verdicts keyed by `line_index` (component names can repeat); `HallucinationReport.judge_used` added. Commit: ab1fb7c.
- [x] L4 Synthesis: `HourRange` / `hours_range` for dispersed task-hour neighbours. Route: delegated writer. Evidence: `tests/test_task_hours_synthesis.py` (4 tests), suite green; `_consensus` dispersion is the same coefficient of variation as the reference. Commit: 32cbc64.
- [x] L5 Corpus index infra: `set_documents_count` on jobs repos, `corpus_stats` on the chunk store. Route: delegated writer. Evidence: `CollectionStats` schema, in-memory/Sql `set_documents_count`, `ChunkStore.corpus_stats` (Postgres: index lookup `{table}_embedding_halfvec_idx`), fake store updated; tests in `test_ingestion_jobs.py`, `test_corpus_stats.py`; the Postgres query is not exercised (tests never touch Postgres). Commit: 4fbf0f9.
- [x] L6 Corpus expansion service + router (`/embeddings/index/runs`, `/jobs/{id}`, `/stats`). Route: delegated writer. Evidence: `tests/test_corpus_index.py` (9 tests), suite green; README + AGENTS updated (also the L3/L4 README rows). Job lifecycle lives in `CorpusIndexService` (injected `JobsScope`) so the router has no DB access; no `chunk_type` in the request (budgets only). Commit: a919201.
- [x] L7 Contradictions fixture + `scripts/s11/build_contradictions.py`. Route: delegated writer. Evidence: `tests/test_contradictions_fixture.py` (4 tests); fixture copied verbatim (its recorded `total_estimated_hours` 88/72 differs from the component sums, left as in the reference); script validates by default, `--ingest` is billed and never run. Commit: 199c254.
- [x] L8 Generation eval stages: `--config`, `--gate`, `--monitor`, `--compare`, baseline from our RESULTS.md. Route: delegated writer. Evidence: `tests/test_generation_stages.py` (13 tests), suite green; `baseline.json` holds our 0.537/0.431/1.000/0.900 with tolerance 0.05; billed modes not run. Synthesis is not a stage (it only affects task hours): `full` = gate + augmentation. Commit: e174c22.

Delegation trigger evidence: mapping needed 4+ files (delegated); each task touches 2+ non-trivial files.

## Acceptance criteria

- Each task: tests pass, `pnpm test:api` green, one Conventional Commit.
- Gate degrades a line whose hours stray from the cited chunks' anchor and lowers confidence; judge failure falls back to
  anchor-only.
- README/AGENTS updated for new endpoints, settings and modules.

## Progress

- Branch created from `session-11/pre-work`. Mapping done. L1-L8 implemented, one commit each (L1 folded into L2), `uv run pytest` green after each. Billed paths (contradictions `--ingest`, gated RAGAS runs) were never run. Verified live (2026-12-01): API boots, `/health` ok, `GET /embeddings/index/stats` against Postgres (17 budgets / 60 chunks, HNSW detected on all three tables), `POST /embeddings/index/runs` with a duplicate budget completes with documents_processed=1 (SQL `set_documents_count`).

- Fix (2026-12-02): corpus expansion skipped duplicates by `source_path` only, so a budget already seeded as `data/budgets_sample.json::BUD-x` was indexed again as `corpus-expansion::BUD-x` (found by the session 12 agent run: every search returned the same budget twice). Now it also checks `budget_id` in the document metadata (`find_document_id_by_budget_id`); regression test in `tests/test_corpus_index.py`, lookup verified against live Postgres.

## Next step

User: add the new settings to `.env.example` (listed in the writer report), review, push and open the PR against `session-11/pre-work`.
