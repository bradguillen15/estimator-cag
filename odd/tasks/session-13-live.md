# Session 13 live: multi-agent estimation graph with human gates and robustness

Branch: `session-13/live` (stacked on `session-13/pre-work`). PR base: `session-13/pre-work`.

## Objective

Port the reference live session 13 (`../ai-engineering`, diff `origin/session_13..origin/session_13_live`, under
`estimator/`, Python only) into our layout, and add the robustness the course announced but the reference did not ship.

```
START → classifier_agent ==Command==> structure_agent → human_gate_structure (interrupt #1)
  ─ fan_out_hours ─▶ Send(estimate_task_hours) × N tasks   (0 tasks → recover_and_handover)
  estimate_task_hours → recover_and_handover (join) ==Command==> analysis_agent
  → human_gate_analysis (interrupt #2) ─ route_after_gate2 ─▶ proposal_agent → END | END
```

## Why

One stacked PR per course session. The user chose "reference + robustness" (2026-12-08): the reference rewrote the graph
as a multi-agent flow with two `interrupt()` gates and a Send fan-out per task, but has no retries, fallback or timeouts.

## Scope and constraints

- Mapping reference -> ours: `domain/graph/agents/*` -> `app/services/graph/agents/`; `_common.py` helpers ->
  `app/services/graph/estimate.py` (pure); state/schemas extended in place; router/schemas extended in place.
- Reuse, do not duplicate: `StructureAgent` / `HoursRecoveryAgent` (`services/agent/phases.py`), `TaskHoursEstimator`
  (`embedding_pipeline/task_hours.py`), the flag/merge logic of `services/agent/wizard.py` (extract the pure helpers and
  share them). All collaborators injected through an extended `GraphDeps`; nodes never import `app.dependencies`.
- The pre-work five-node component pipeline is replaced (no dead code left); its tests are rewritten for the new graph.
- Robustness (own design, not in the reference): LangGraph `RetryPolicy` with backoff on LLM / retrieval nodes, a per-node
  timeout, and a fallback path that ends the run with `status = "needs_review"` plus an error instead of a 502.
- HTTP: `POST /api/v1/estimate/graph` now runs to the first gate and returns the run state (contract change, documented);
  `POST /graph/{id}/resume` (409 when not paused), `GET /graph/{id}/state` (404 unknown thread),
  `POST /graph/{id}/proposal` (409 without estimate). Same `GRAPH_ENDPOINT_ENABLED` gate and guardrails.
- Skipped: Rails UI, API-key auth, rate limiting, background "stream" + activity feed (polling UI only), Matrix personas.
- Prompts versioned under `app/prompts/graph/v1/`. Settings lowercase in `config.py`; `.env.example` listed for the user.
- No commits by the agent (user rule).

## TDD

Mode: off (project config). Runner: `uv run pytest` (`pnpm test:api`).

## Tasks

- [x] L1 State + pure estimate helpers (keyed `merge_task_hours` reducer, new fields, recompute totals, build estimate,
  shared flag/merge helpers extracted from the wizard).
- [x] L2 Agent nodes + new topology (classifier, structure, gates with `interrupt()`, Send hours branch + join, analysis,
  proposal) with injected deps; pause/resume tests on `InMemorySaver`.
- [x] L3 Robustness: retry policy, timeouts, fallback to `needs_review`; flaky/timeout tests.
- [x] L4 Router + schemas: run-to-gate, resume, state, proposal; endpoint tests rewritten.
- [x] L5 Runner (auto-approve gates option), docs (README, AGENTS §1/§3.1), settings list.

Commits: e42ca06 (shared hours_merge refactor), e897921 (L1-L5 code and tests), then the docs and `.env.example` commits.

Route: one delegated writer (2+ non-trivial files per task).

## Acceptance criteria

- The graph pauses at both gates, resumes with `Command(resume=...)` from the checkpoint, fans out one hours branch per
  approved task, recovers flagged tasks once, recomputes totals after human overrides, and produces a proposal on demand.
- A transient LLM/retrieval failure is retried; a persistent one ends in `needs_review` with an error, not a crash.
- `uv run pytest` green; no real LLM/embedding/DB call in tests.

## Progress

- Reference mapped (the announced parallel/retry/HITL items: only HITL is in the reference); scope chosen by the user.
- L1-L5 implemented by one delegated writer (2026-12-09). No commits made (user rule); the old graph files were `git rm`-ed (staged deletions only).

### Evidence

- `uv run pytest`: 888 passed (graph: `tests/test_graph.py`, `test_graph_estimate.py`, `test_graph_resilience.py`, `test_graph_endpoint.py`; helper fakes in `tests/graph_fakes.py`).
- `uv run python -c "import app.main"` OK; TestClient `/health` -> `{"status": "ok"}`; `scripts/s13/run_graph.py --help` OK.
- Route per task: delegated writer (all of L1-L5).

### Decisions

- Gate 1 not approved -> run ends `status = "rejected"` (final human decision, not a failure to fall back from). `approved` defaults to true when omitted.
- Statuses: `validated` / `needs_review` (gate 2 or fallback) / `rejected` (gate 1). `GraphRunState.state`: `running` / `paused` / `completed`.
- Retry, timeout and fallback use LangGraph 1.2.25 native `retry_policy`, `timeout` (async nodes) and `error_handler` (fires after retries are exhausted, or at once for a non-retryable error) instead of hand-written wrappers. Retry only `LLMProviderError`, `RetrievalError`, `TimeoutError`, `NodeTimeoutError`. Mechanism in `app/services/graph/resilience.py`.
- Handlers: classifier / structure / recover_and_handover / analysis -> `Command(goto="fallback")` (status needs_review + error); `estimate_task_hours` -> that task becomes an unmatched row + error and the join continues (siblings unaffected, flagged for recovery); `proposal_agent` -> error only, keeps `validated`.
- Timeout: native per-attempt `timeout=GRAPH_NODE_TIMEOUT_SECONDS`; a sync SDK call in `asyncio.to_thread` stops being awaited but its worker thread finishes in the background.
- Shared flag/merge rules extracted to `app/services/agent/hours_merge.py` (`flag_reason`, `flag_tasks`, `merge_recovered`); the wizard uses them (its tests stay green; `tests/test_agent_wizard.py` imports `flag_reason` from the new module).
- `GraphDeps` moved to `app/services/graph/deps.py` (agents typed as Protocols); `app.dependencies._get_agent_phases` builds the structure + recovery agents for both the wizard and the graph.
- `POST /graph/{id}/proposal` answers 404 when `GRAPH_PROPOSAL_ENABLED=false` (added beyond the spec), 409 without an estimate, 404 for an unknown id; stateless via `get_proposal_builder`.

### Settings (for `.env.example`; the agent could not touch it)

Added: `GRAPH_CLASSIFIER_MODEL=openai/gpt-4o-mini`, `GRAPH_ANALYSIS_MODEL=openai/gpt-4o`, `GRAPH_PROPOSAL_MODEL=openai/gpt-4o`, `GRAPH_PROPOSAL_ENABLED=true`,
`GRAPH_STRUCTURE_EFFORT_BY_COMPLEXITY={"low":"low","medium":"medium","high":"high"}` (JSON), `GRAPH_RETRY_MAX_ATTEMPTS=3`, `GRAPH_RETRY_INITIAL_INTERVAL=0.5`, `GRAPH_NODE_TIMEOUT_SECONDS=120`.
Removed (pre-work, unused): `GRAPH_EXTRACTION_MODEL`, `GRAPH_CLASSIFICATION_MODEL`, `GRAPH_SEARCH_K`. Kept: `GRAPH_ENDPOINT_ENABLED`, `GRAPH_CHECKPOINTER_CONNECT_TIMEOUT`.

### Unverified

- No billed path run: real LLM / embedding / Postgres checkpointer behaviour of the new nodes, and the structured-output schemas (`ComplexityClassification`, `ReliabilityReport`, `CommercialProposal`) against the real provider.
- Verified (2026-12-09): real `AsyncPostgresSaver` pause / resume across three separate processes with fake deps on the dev Postgres: start paused at `structure_review`, resume gate 1 paused at `final_review` with 3 task rows, resume gate 2 completed `validated` (test rows deleted).

- Retry jitter is on in production (LangGraph adds a random delay); tests switch it off via `GraphDeps.retry_jitter`.

## Next step

Push and open the PR against `session-13/pre-work`; a billed `--auto-approve` run to verify the structured schemas live.
