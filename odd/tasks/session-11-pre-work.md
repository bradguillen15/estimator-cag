# Session 11 pre-work: verifiable line-level citations and RAGAS baseline

Branch: `session-11/pre-work` (stacked on `session-10/live`, PR #16). PR base: `session-10/live`.

## Objective

Course exercise 11 ("RAG avanzado: generación y calidad"): every estimate line cites the historical budget chunk it was
derived from, citations are verified programmatically against the retrieved context (dangling citations flagged and
logged), and generation quality is measured with the four RAGAS metrics on the golden set.

## Problem and why

The exercise assumes the reference session 9 structured RAG generator (JSON estimate, mandatory citation,
insufficient-context policy). Our session 9 was a docs-only diagnosis, so `/search` (retrieval) and `/estimate` (CAG)
never meet: there is no generator that receives identified chunks. That prerequisite is built first, in its own commits,
on this same branch (user decision), then the exercise on top.

## Scope and constraints

- Reference (read-only, never fetched): `../ai-engineering`, `origin/session_10_live` → `origin/session_11` for the
  exercise solution; session 9 generator files (`app/generation/rag/{schemas,prompt_builder,context_assembler,estimator,validation}.py`)
  as guide for the prerequisite.
- The structured call goes through our `StructuredLLMProvider.complete_structured` (LiteLLM, strict JSON schema
  `response_format`), not `client.responses.parse` directly: AGENTS keeps the SDK inside `app/services/llm/`.
  Deviation from the exercise's stack note, same contract (strict schema, Pydantic v2 validation).
- The CAG `/estimate` flow stays untouched; the RAG generator is a separate endpoint and service.
- Retrieval for the generator: configuration C from the session 10 report (vector + rerank) via the existing retriever.
- RAGAS and the generator eval are billed (LLM judge + embeddings, needs Postgres with the corpus): never in tests/CI.
  The metrics table stays "pending" until the user runs it; numbers are never invented.
- `.env.example` is not accessible to agents (user deny rule): new settings are listed for the user to add.

## TDD

Mode: off (no project/session configuration enables it). Runner: `pnpm test:api` (`uv run pytest`); pre-commit runs
the CI scripts (Node 24 on PATH).

## Tasks

- [x] P1 Structured RAG estimate: schemas (estimate, lines, insufficient context), context assembler with chunk ids, versioned RAG prompt. Route: delegated writer. Evidence: `uv run pytest` green, tests/test_rag_building_blocks.py (15 tests). Commit: 403b545.
- [x] P2 RAG estimation service + endpoint (retrieve → assemble → structured generation), DI, error mapping, tests with fakes. Route: delegated writer. Evidence: `uv run pytest` green, tests/test_rag_estimation.py (10 tests). Commit: 2855a97.
- [x] E1 Line-level sources: `SourceReference`, `EstimateLineItem.grounded/sources` + integrity validator; prompt forces per-line attribution with verbatim `evidence`. Route: delegated writer. Evidence: `uv run pytest` green (730 tests); new prompt folder `app/prompts/rag/v2/` (v1 intact), default `RAG_PROMPT_VERSION` now v2. Decision: ungrounded line => `hours` null + `sources` empty (strict-schema friendly, no invented numbers); a sufficient estimate needs >= 1 grounded line. Commit: see git log (`feat(s11): add line-level citations to the RAG estimate`).
- [x] E2 `verify_citations(estimate, retrieved_chunk_ids) -> CitationReport` (grounded / dangling / insufficient), structlog with `request_id`, surfaced in the response; demo script that injects a dangling citation. Route: delegated writer. Evidence: `uv run pytest` green (736), tests/test_rag_citations.py (6), demo `uv run python scripts/s11/demo_dangling_citation.py` flags chunk 999. `request_id` comes from the existing middleware contextvars and is repeated as an explicit log field. UI does not mirror the RAG response, so `web/` untouched. E1 commit: cbdca89. Commit: see git log.
- [x] E3 Golden set: `ground_truth` per session 10 query (q1–q5), derived from the relevant budgets' recorded hours. Route: delegated writer. Evidence: `uv run pytest` green; `ground_truth` added in place to q1-q5 of `evals/retrieval/golden_set.json` (retrieval loader ignores extra keys; one source of truth for queries). Derivation: the text lists each relevant budget with its recorded `total_estimated_hours` and per-component `estimated_hours` from `data/budgets_sample.json`, plus the min-max range of those totals; nothing invented, a test cross-checks every figure. E2 commit: 0370c16. Commit: see git log.
- [x] E4 RAGAS eval script (faithfulness, answer_relevancy, context_precision, context_recall; judge chat model + `text-embedding-3-small`), per-query table + average, report with the 2–3 sentence note left for real numbers. Route: delegated writer. Evidence: `uv run pytest` green (745); `uv add --dev ragas` ok (ragas 0.4.4, no conflicts), runner uses ragas.metrics.collections async API, ragas imported lazily (test asserts it); NOT run end to end (billed, needs Postgres): results stay pending in `evals/generation/REPORT.md`. E3 commit: 47eb351. Commit: see git log.

## Acceptance criteria

- Every `grounded=True` line cites at least one chunk that was in the retrieved context.
- `verify_citations` flags a deliberately injected dangling citation (test + demo script).
- Unsupported lines are `grounded=False` with no invented hours.
- RAGAS script computes the four metrics for five queries plus an average (when run by the user).

## Progress

- Branch created from `session-10/live`.
- P1, P2 done (writer). `.env.example` pending (user): RAG_PROMPT_VERSION=v2 (default changed from v1 in E1), RAG_RETRIEVAL_K=8.
- E1 done (writer, cbdca89).
- E2 done (writer, 0370c16).
- E3 done (writer, 47eb351).
- E4 done (writer). RAGAS run pending (user): `uv run python -m evals.generation.ragas_run`, then fill the note in evals/generation/REPORT.md.
- RAGAS run on 2026-12-01 (5 queries, generator claude-sonnet-5-5, judge gpt-4o-mini): faithfulness 0.537, answer_relevancy 0.431, context_precision 1.000, context_recall 0.900 (evals/generation/REPORT.md). Fixes found by the run: LiteLLM >=1.112 (1.83 forced tool_choice for Anthropic structured output, rejected by sonnet-5-5, so every call fell back), judge max_tokens 4096, ground_truth rephrased as a reference answer (meta phrasing gave context_precision 0.0).

## Next step

session-11/live port.
