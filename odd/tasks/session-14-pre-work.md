# Session 14 pre-work: hand-built supervisor with least-privilege agents and HITL

Branch: `session-14/pre-work` (stacked on `session-13/live`). PR base: `session-13/live`. The user only wants the
pre-work for session 14 (no `session-14/live`).

## Objective

Port the session 14 exercise (`../ai-engineering`, diff `origin/session_13_live..origin/session_14`, under `estimator/`):
a supervisor graph built by hand with `StateGraph` + `Command` that coordinates four specialised agents, each limited to
its own tools, plus a human review gate (`interrupt()`) when the estimate is not reliable.

```
START -> supervisor --Command(goto)--> requirements_extractor | budget_searcher | estimate_generator | coherence_validator
          ^                                (each agent has a static edge back to the supervisor)
          \-- "finish" --> human_review_gate --> END   (interrupt when a review signal fires)
```

## Why

Pre-work deliverable of course session 14: Levels 1 and 2 are mandatory, Level 3 (action validation + audit) is the
optional extension, which the reference also ships.

## Scope and constraints

- Additive: the S13 graph and its endpoints stay untouched; the supervisor is a second compiled graph.
- Layout: `app/services/graph/supervisor/` (`state`, `schemas`, `deps`, `privilege`, `supervisor`, `agents`, `gate`,
  `build`); prompts `app/prompts/supervisor/v1/`; router `app/routers/supervisor_estimations.py`; schemas
  `app/schemas/supervisor_estimation.py`; runner `scripts/s14/run_supervisor.py`.
- Collaborators injected through `SupervisorDeps` (structured LLM provider, `AgentTools`, models, thresholds, flags);
  nodes never import `app.dependencies`; wiring in `app/dependencies.py`.
- Supervisor routing: LLM-decided (`SupervisorDecision`) but fenced: step budget, legality check keyed on
  `routing_history` (an empty search must not loop), deterministic fallback ladder; every decision is a `Command` whose
  update appends a `routing_history` row (step, next agent, reason, source llm/fallback/limit), plus a structlog event and
  a Logfire span.
- Least privilege: supervisor and requirements_extractor have no business tool; budget_searcher `search_budgets`;
  estimate_generator `calculate_estimate`; coherence_validator `validate_estimate`. Every tool call goes through
  `guarded_dispatch` (allowlist check, then `AgentTools.dispatch`); a denied call never executes, is logged and recorded.
- Units: hours. estimate_generator uses the deterministic `calculate_estimate` (no LLM consolidation, hours never come
  from model text); confidence is computed deterministically in the validator.
- Gate triggers (pure `review_reasons`): confidence below `SUPERVISOR_CONFIDENCE_THRESHOLD`, estimate out of the
  historical range, grounded ratio below `SUPERVISOR_MIN_GROUNDED_RATIO` (no precedent). `interrupt()` first; resume
  decision `approve | adjust | reject` (+ overrides, note) folded into state.
- HTTP: `POST /api/v1/estimate/supervisor` (status `awaiting_human_review` when paused, derived, never stored),
  `POST /api/v1/estimate/supervisor/{id}/resume`, `GET /api/v1/estimate/supervisor/{id}/state`; gated by
  `SUPERVISOR_ENDPOINT_ENABLED` (404); guardrails on the transcript; shared checkpointer with thread ids `s14:<id>`.
- Level 3: structlog audit row per agent action (agent, tool, args digest/preview, outcome, duration) reconstructing a run;
  strict mode raises on violation.
- Transcripts `sample_transcript_edge_case.txt` / `sample_transcript_happy_path.txt` copied verbatim to `data/transcripts/`.
- Skipped: Rails, API key auth, rate limiting. `.env.example` listed for the user. No commits by the agent (user rule).

## TDD

Mode: off (project config). Runner: `uv run pytest` (`pnpm test:api`).

## Tasks

- [x] S1 Foundations: state (keyed reducers), schemas, deps, privilege + audit, settings, transcripts.
- [x] S2 Supervisor router (brakes, Command, routing history) + prompt.
- [x] S3 Four agents with guarded dispatch + prompts.
- [x] S4 Gate + build (star topology, resilience reuse); graph integration tests (happy, pause, resume, adjust, reject).
- [x] S5 HTTP + lifespan (shared checkpointer, either flag), runner, docs (README, AGENTS).

Route: one delegated writer (2+ non-trivial files per task).

## Acceptance criteria

- Supervisor hand-built with `StateGraph` + `Command`; every routing decision in the trace and in `routing_history`.
- Each agent only reaches its tools; the extractor uses none; a forbidden call is rejected and logged.
- Typed state extended from the S13 state with accumulator reducers; agents return partial updates.
- The gate pauses on the confidence signal and persists in the checkpoint; the endpoint returns `awaiting_human_review`;
  resume continues from the checkpoint with the human decision in state.
- `uv run pytest` green; no real LLM/embedding/DB call in tests.

## Progress

- Reference mapped; branch and this document created before the first source write.
- S1-S5 implemented by one delegated writer (route: delegated direct, triggers: 2+ non-trivial files, mapping of 15+ files).
  - S1: `app/services/graph/supervisor/{state,schemas,deps,privilege}.py`, settings in `app/config.py`, transcripts copied verbatim to
    `data/transcripts/` (sha256 equal to `origin/session_14:estimator/exercises/session-14/`). Tests: `test_supervisor_state.py`,
    `test_supervisor_privilege.py`.
  - S2: `supervisor.py` (+ prompts `app/prompts/supervisor/v1/router_*.j2`, loader `render_supervisor_*`). Tests: `test_supervisor_routing.py`.
  - S3: `agents.py` (four agents, all tool calls through `guarded_dispatch`). Covered by `test_supervisor_graph.py`.
  - S4: `gate.py`, `build.py`; `resilience.py` generalised (`RetryKnobs` Protocol, new `needs_review_handler`). Tests: `test_supervisor_gate.py`,
    `test_supervisor_graph.py` (real graph on `InMemorySaver`: model-driven order, audit rows, pause, resume without duplicate rows, adjust, reject,
    broken router, step budget, retries, soft failures).
  - S5: `schemas/supervisor_estimation.py`, `routers/supervisor_estimations.py`, `dependencies.py` (`require_supervisor_endpoint`,
    `get_supervisor_deps`, `get_safe_supervisor_request`), `main.py` (`_init_graphs`: ONE checkpointer if either flag is on, each graph in its own
    try/except), `scripts/s14/run_supervisor.py`, README section, AGENTS.md paragraph + tree. Tests: `test_supervisor_endpoint.py` (incl. S13 regression
    with both flags and the lifespan wiring).

## Decisions taken while implementing

- Layout: package `app/services/graph/supervisor/`; `SupervisorState` subclasses `EstimationState`; keyed reducers for `routing_history` (step),
  `agent_contributions` (step, agent, action, args_digest) and `budget_matches`; `supervisor_steps` has no reducer.
- Hours end to end. Estimate shape `{components: [{name, category, estimated_hours, reference_amounts, reference_count, unbudgeted}], total_hours,
  contingency_factor, summary}`. `estimate_generator` calls the deterministic `calculate_estimate` (no LLM consolidation).
- Confidence is deterministic: `0.9 * grounded/total - 0.1 * issues`, clamped to 0..1. `out_of_range` comes from the `validate_estimate` issues.
  A fact the validator never wrote (`None`) is "not evaluated", not a gate trigger; a run that finishes without validation falls through the gate
  with `status = "needs_review"` (never reported as validated).
- Agent audit `step` equals the `routing_history` step of the decision that dispatched it (`supervisor_steps - 1`); the human row uses the finish step.
- Resilience: `needs_review_handler` returns `Command(goto="supervisor", update={errors, status: needs_review})`. The explicit `goto` is needed
  because a failed node writes nothing, so its static return edge does not fire. A failed agent is already in `routing_history`, so the ladder never
  re-dispatches it and the run ends at the gate with partial artifacts.
- Strict privilege mode raises `PrivilegeViolation` inside the node; the error handler turns it into a `needs_review` error like any other failure.
- Resume contract: unknown id -> 404, completed -> 409 (the S13 endpoint answers 409 for both). `recursion_limit = 2*max_steps + 10` is set
  explicitly on every call (`supervisor_recursion_limit`), because the LangGraph default of 25 could trip before the step budget.
- Separate `SUPERVISOR_EXTRACTION_MODEL` (default `openai/gpt-4o-mini`); retries/timeouts/checkpointer connect timeout reuse the `GRAPH_*` settings.

## Settings to add to `.env.example` (the writer could not read or edit it)

```
SUPERVISOR_ENDPOINT_ENABLED=false
SUPERVISOR_ROUTER_MODEL=openai/gpt-4o-mini
SUPERVISOR_EXTRACTION_MODEL=openai/gpt-4o-mini
SUPERVISOR_MAX_STEPS=8
SUPERVISOR_CONFIDENCE_THRESHOLD=0.6
SUPERVISOR_MIN_GROUNDED_RATIO=0.5
SUPERVISOR_PRIVILEGE_STRICT=false
SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS=200
```

## Unverified

- No billed run: the real router prompt, the extractor prompts and `AgentTools.search_budgets` against the live corpus were not exercised
  (only fakes).

## Verified by the parent (2026-12-09)

- `uv run pytest`: 952 tests, 0 failures, 0 errors (junit XML), 19 s.
- Real `AsyncPostgresSaver` on the dev Postgres, two separate processes, fake deps, thread `s14:pg-check`: start paused at `human_review_gate`
  (5 routing rows, 6 audit rows); resume with `adjust` completed `validated` with 7 audit rows (the human row) and no routing row re-appended.
  Test rows deleted afterwards.

## Next step

Commits: c901499 (resilience refactor), 3f70669 (S1-S4 supervisor core and tests), 85faaa8 (S5 endpoints, lifespan, runner), then docs and `.env.example`. Next: push + PR against `session-13/live`; billed run over the edge-case transcript for the trace link.
