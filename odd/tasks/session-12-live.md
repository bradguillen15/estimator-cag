# Session 12 live: agent in the estimation wizard

Branch: `session-12/live` (stacked on `session-12/pre-work`). PR base: `session-12/pre-work`.

## Objective

Port the reference live session 12 (`../ai-engineering`, `origin/session_12` -> `origin/session_12_live`, under
`estimator/`, Python only) into our layout. The live session stops running the agent as one autonomous shot over a
transcript and makes it drive the two wizard phases around the human review gate:

1. Phase 1, structure: a single reasoned turn (no tools, no hours) decomposes the brief into modules -> tasks.
2. Phase 2, hours, HYBRID: the deterministic per-task consensus (session 10) runs first; the reason -> act -> observe loop
   only re-searches the tasks it could not ground (no match, contradicting neighbours, low reliability) with the same
   distance-weighted consensus as its `derive_task_hours` tool, and the recovered hours are merged back.

Both phases are served by `POST /api/v1/estimate/agent/{structure,hours}`.

## Why

One stacked PR per course session. The pre-work agent proves the loop; the live version puts it where it earns its keep
(only the hard tasks) and keeps the deterministic path as the baseline and fallback.

## Scope and constraints

- Mapping reference -> ours: `generation/agentic/*` -> `app/services/agent/*`; `generation/rag/agent_retrieval.py` ->
  `app/embedding_pipeline/agent_retrieval.py` (historical-task search over `ChunkStore`); the conductor
  `domain/agent_estimation.py` -> `app/services/agent/wizard.py`; `api/routers/estimate_agent.py` ->
  `app/routers/agent_estimations.py`; request/response models -> `app/schemas/agent_estimation.py`.
- Extend, do not duplicate: the pre-work one-shot `EstimationAgent` (+ `scripts/s12/run_agent.py`, its tests) stays; the
  loop's tool-call execution is extracted and shared by the new hours loop. Our empty sector-filter observation and the
  schema example steering to `null` are kept in the new search tool.
- Layering per AGENTS.md: LLM only through `ResponsesLLMProvider` (no raw OpenAI SDK, unlike the reference); services never
  import fastapi; settings in `config.py`, injected by DI.
- Skipped / not ported: Rails UI, auth and rate limiting (we have none; the endpoint is gated instead), runtime retrieval
  config (`get_runtime_retrieval_config`), the `exercises/session-12` student stub (`--stub`), the reference mapping of the
  structure onto the heavy RAG `Estimate` / `GenerateResult` (we skipped the stages API in session 11; the structure comes
  back as its own small response), per-request `model` / `search_top_k` / `search_distance_threshold` overrides (a caller
  must not pick the billed model; thresholds come from settings).
- Decisions (no product fork): endpoint gated by `AGENT_ENDPOINT_ENABLED` (default false -> 404, a billed gpt-5 loop is not
  exposed by default); input guardrails (injection reject, PII redaction, moderation) run on the brief, the persona and
  every task name/description before the agent runs; `/structure` takes a free-text `description` (transcript or brief).
- Billed paths (real gpt-5 loops) never run in tests/CI. `.env.example` is not accessible to agents: new settings are listed
  for the user.

## TDD

Mode: off (project config). Runner: `uv run pytest` (`pnpm test:api`); pre-commit runs the CI scripts (Node 24 on PATH).

## Tasks

- [x] L1 Hours tools: `derive_task_hours` + `search_historical_tasks` tools, schemas, `HistoricalTaskSearcher`, public consensus alias, settings. Route: delegated writer. Evidence: `tests/test_agent_hours_tools.py` (7 tests), full suite green. Commit: b22fe3a.
- [x] L2 Phase agents: structure turn + hours recovery loop, prompts and loader, shared tool-call execution. Route: delegated writer. Evidence: `tests/test_agent_phases.py` (7 tests), full suite green; `EstimationAgent` now delegates to the shared `run_tool_calls` (its 7 loop tests unchanged). Commit: d5cf225.
- [x] L3 Wizard service (hybrid) + API schemas + router + gate + guardrails + DI + main. Route: delegated writer. Evidence: `tests/test_agent_wizard.py` (12 tests: merge only grounded tasks, agent never invoked when nothing flagged, 404 gate even with invalid body, 400 injection on brief/persona/task text, 502/500 mapping, DI wiring), full suite green. Recovered rows also take the agent's own neighbours and dispersion (stale baseline range dropped). Commit: 3e9ef08.
- [x] L4 Runner wizard mode + Meridiano transcript. Route: delegated writer. Evidence: `--wizard` in `scripts/s12/run_agent.py` (structure, then recovery over every proposed task; billed, never run), transcript copied verbatim (`cmp` identical) to `data/transcripts/session12_meridiano.txt`, render/flatten covered in `tests/test_agent_runner.py`, suite green. Commit: 67b8df4.
- [x] L5 Docs (README agent section + wizard table, AGENTS §1 flow paragraph and §3.1 tree) and commit hashes. Route: inline. Commit: this docs commit (`docs(s12): ...`, last on the branch).

Delegation trigger evidence: single writer; each task touches 2+ non-trivial files.

## Acceptance criteria

- Each task: `uv run pytest` green, one Conventional Commit, no AI attribution.
- Endpoint 404 when disabled (even for an invalid body); 400 on injection; 502 on LLM failure; structure has no tools.
- Hours: the agent is never invoked when nothing is flagged; only flagged tasks are merged; recovered hours come from
  `derive_task_hours` (deterministic), never from model text.
- No real LLM/embedding/DB call in tests.

## Progress

- Reference diff and our modules mapped; feature doc created before the first source write. L1-L4 implemented, one commit each (b22fe3a, d5cf225, 3e9ef08, 67b8df4), `uv run pytest` green after each. Billed paths (real gpt-5 structure/recovery loops, `--wizard`) were never run.
- New settings (user adds to `.env.example`): `AGENT_ENDPOINT_ENABLED=false`, `AGENT_SEARCH_DISTANCE_THRESHOLD=0.6`, `AGENT_RECOVERY_MIN_RELIABILITY=0.35`.
- Unverified: live behaviour of the hours loop against Postgres with real embeddings, and `text_format=AgentStructure` strict-schema acceptance by `litellm.aresponses` (unit-tested with fakes only).

## Next step

User: add the new settings to `.env.example`, run a billed `--wizard` pass on a small model to verify the structure schema and the recovery loop live, review and push.
