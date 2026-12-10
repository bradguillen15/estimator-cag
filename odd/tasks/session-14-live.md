# Session 14 live: competition, write sandbox, HITL edge cases and failure modes

Branch: `session-14/live` (stacked on `session-14/pre-work`). PR base: `session-14/pre-work`.

## Objective

Port the session 14 live additions (`../ai-engineering`, diff `origin/session_14..origin/session_14_live`, under
`estimator/`) onto our supervisor graph (`app/services/graph/supervisor/`):

1. Competition pattern: two estimators with different priors run in the same superstep, then a synthesizer turns
   their disagreement into a range, assumptions and open questions (never an average). Divergence is pure arithmetic
   and lowers the deterministic confidence, so it can trip the human gate on its own.
2. Write sandbox: a write-capable `persistence_agent` and `save_estimate` tool, with three layers: grants with a risk
   dimension checked at build time, argument validation before execution (allowlist, `estimation_id` matches the run,
   irreversible writes need a recorded human approval), and an audit of every write intent (allowed, denied, deferred).
3. HITL edge cases: low confidence, no precedent, out of historical range, each with a transcript and a test.
4. Failure-mode reproductions: routing that never converges, state clobber on a parallel channel, interrupt resumed on
   a different thread. Each shows the broken and the fixed behaviour, pinned by tests.

## Why

Live-session deliverable of course session 14, after the pre-work (PR #23).

## Scope and constraints

- Additive and flag-gated: `SUPERVISOR_COMPETITION_ENABLED=false`, `SUPERVISOR_DIVERGENCE_PENALTY=0.4`,
  `SUPERVISOR_PERSISTENCE_ENABLED=false`. With both flags off the pre-work graph, router and tests behave the same.
- Hours never come from model text (project rule since S12). Deviation from the reference: the two estimators are
  deterministic aggregations of the budget matches with different priors (conservative and aggressive); the LLM
  synthesizer only writes assumptions and open questions. The range comes from arithmetic.
- The write target is an injected Protocol (`EstimateStore`) with an in-process implementation. There is no new
  migration.
- Collaborators come through `SupervisorDeps`. Nodes never import `app.dependencies`. Settings live in `config.py`; the
  user edits `.env.example` (agents cannot read it).
- Failure modes live as tests plus small scripts under `scripts/s14/failure_modes/`. They are not app code.
- No Rails, no process isolation (session 15).

## TDD

Off (no project or session configuration enables it). Runner: `uv run pytest`. Functional checks per task.

## Tasks

- [x] T1 Competition subgraph (`competition.py`), deterministic divergence, synthesizer prompt, divergence penalty in
      confidence, wired behind `SUPERVISOR_COMPETITION_ENABLED`; tests.
- [x] T2 Write sandbox (`sandbox.py`): grants + risk, `verify_tool_grants` at build, `guard_action`, `execute_guarded`
      audit, `persistence_agent` after an approving gate behind `SUPERVISOR_PERSISTENCE_ENABLED`; tests.
- [x] T3 HITL edge-case transcripts (`data/transcripts/s14_edge_cases/`) + tests asserting which review reason fires.
- [x] T4 Failure-mode reproductions + tests (broken and fixed).
- [x] T5 Runner flags (`--compete`, `--persist`), README/AGENTS.md, settings list for `.env.example`.

Route: delegated direct (one writer; T1–T5 touch 10+ non-trivial files; mapping the reference needs 4+ files).

## Acceptance

- `uv run pytest` green; the pre-work supervisor tests are unchanged.
- With the flags on, an edge-case run pauses at the gate with the expected reasons. An approve with persistence writes
  exactly once; a mismatched `estimation_id` or a missing approval is refused and audited.

## Progress / evidence

Observed (writer, no commits made):

- `uv run pytest tests/test_supervisor_*.py -q`: all green (127 passed).
- `uv run pytest -q -p no:cacheprovider --junitxml=...`: 1015 tests, 0 failures, 0 errors, 0 skipped.
- The three failure-mode scripts run standalone and print the broken and fixed behaviour.

Files created: `app/services/graph/supervisor/{competition,sandbox,store}.py`, `app/prompts/supervisor/v1/synthesize_{system,user}.j2`,
`data/transcripts/s14_edge_cases/*.txt` (byte-identical to the reference), `scripts/s14/failure_modes/{README.md,routing_no_converge,
state_clobber,interrupt_no_resume}.py`, `tests/test_supervisor_{competition,sandbox,edge_cases,failure_modes,live_endpoint}.py`.
Files modified: `app/config.py`, `app/dependencies.py`, `app/prompts/loader.py`, `app/routers/supervisor_estimations.py`,
`app/schemas/supervisor_estimation.py`, `app/services/graph/supervisor/{agents,build,deps,gate,privilege,schemas,state}.py`,
`scripts/s14/run_supervisor.py`, `tests/supervisor_fakes.py`, `README.md`, `AGENTS.md`.
Pending for the user: `.env.example` (3 new settings, defaults in the final report).
Route per task: delegated direct (one writer). Review assessment: not run by the writer.

## Next step

Done. Commits: `65b6271` feat (competition + sandbox), `d2e837b` test (edge cases + failure modes), `f1c8ac7` feat (runner flags), `94a996b` docs, `0932cc2` chore (`.env.example`). PR base `session-14/pre-work`. Not run: billed runs with `--compete`/`--persist` and their Logfire traces.
