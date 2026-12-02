# Session 12 pre-work: hand-written estimation agent

Branch: `session-12/pre-work` (stacked on `session-11/live`).

## Objective

Port the session 12 exercise (`../ai-engineering`, `origin/session_12`, under `estimator/`): a manual agent loop, no
framework, over the OpenAI Responses API (`gpt-5`, reasoning effort `medium`). It turns a meeting transcript into an
estimate using `search_budgets` (wraps OUR retrieval: vector + cross-encoder rerank, config C), `calculate_estimate`
(deterministic arithmetic) and an optional `validate_estimate`, and returns a trace per step (reasoning summary, action,
observation) with a max-iterations guard.

## Why

Pre-work deliverable of the course session 12: the agent decides, per component of a real transcript, how many
searches to run, instead of the fixed retrieve-then-generate pipeline.

## Scope and constraints

- Layering per AGENTS.md: the Responses API is reached only from `app/services/llm/` behind a Protocol (LiteLLM
  `aresponses`; the reference calls the raw OpenAI SDK, which our layering forbids). SDK types never leave the
  provider: it returns normalized dataclasses (tool calls, reasoning summary, text, usage).
- Agent code lives in `app/services/agent/` (schemas, tools, loop); services never import fastapi; settings only in
  `config.py`, injected through constructors.
- `search_budgets` wraps the injected retriever (`SemanticRetriever.search`, vector + rerank), not a re-implementation.
- Billed runs (the real gpt-5 call) never run in tests/CI. Tests use a scripted fake provider and a fake retriever.
- HTTP endpoint is optional: only if cheap and clean.
- `.env.example` is not accessible to agents: new settings are listed for the user.

## TDD

Mode: off. Runner: `uv run pytest` (`pnpm test:api`); pre-commit runs the CI scripts (Node 24 on PATH).

## Tasks

- [x] A1 Responses API seam: `ResponsesLLMProvider` Protocol + normalized `ResponsesTurn`/`ToolCall` in `llm/base.py`, `LiteLLMResponsesProvider` (`llm/responses.py`) over `litellm.aresponses` (verified in the installed 1.112 source: accepts `previous_response_id`, `reasoning`, `store`, `text_format`, `instructions`), errors to `LLMProviderError`, conftest blocks `responses`/`aresponses`, settings `agent_*`, `get_responses_provider`. Route: delegated writer. Evidence: `tests/test_litellm_responses.py` (5 tests), full suite green. Reasoning summary: `reasoning={effort, summary: auto}`, read from `reasoning` output items. Commit: see git log (`feat(s12): add Responses API provider seam`).
- [x] A2 Agent schemas + tools (`app/services/agent/{schemas,tools}.py`): flat strict tool schemas, `search_budgets` over the injected retriever (vector + rerank; sector filter applied on chunk metadata `client_sector`, `component_type` appended to the query), pure `calculate_estimate` (median + 15% contingency, empty refs flagged) and `validate_estimate`, never-raising `AgentTools.dispatch`. Route: delegated writer. Evidence: `tests/test_agent_tools.py` (8 tests), full suite green. Commit: `feat(s12): add agent tools and schemas`.
- [x] A3 Agent loop (`services/agent/loop.py`, prompts `app/prompts/agent/v1/` + `render_agent_prompt`): `EstimationAgent.run` with `previous_response_id` chaining, `call_id` echo, tool errors as observations, trace, max-iterations guard (`stopped_reason=max_iterations`, no final call, pending calls not executed), final turn with `text_format=AgentEstimate` and no tools (invalid output = `no_final_estimate`), total recomputed from lines, token totals. Route: delegated writer. Evidence: `tests/test_agent_loop.py` (7 tests), full suite green. Commit: `feat(s12): add the manual agent loop`.
- [x] A4 Runner `scripts/s12/run_agent.py` (billed; `--model/--effort/--max-iterations/--out`), transcripts copied verbatim to `data/transcripts/session12_{simple,complex}.txt`, DI `get_estimation_agent`, README + AGENTS. Route: delegated writer. HTTP endpoint skipped on purpose: a billed gpt-5 loop with no auth/rate limit, plus the input guardrails would need a transcript-sized variant (not cheap or clean). Evidence: `tests/test_agent_runner.py` (3 tests), full suite green. Commit: `feat(s12): add agent runner, transcripts and docs`.

Delegation trigger evidence: each task touches 2+ non-trivial files; single writer, no parallel writers.

## Acceptance criteria

- Each task: `uv run pytest` green, one Conventional Commit (`feat(s12): ...`).
- Loop: multi-step tool calls, `call_id` echoed, `previous_response_id` chaining, guard trips with a clear terminal state
  (`max_iterations`), unknown tool and tool errors are fed back as observations, trace has reasoning + action + observation.
- No real LLM/embedding/DB call in tests.

## Progress

- Reference and our retrieval/provider code mapped. Feature doc created before the first source write. A1-A4 implemented, one commit each, `uv run pytest` green after each. The real gpt-5 run (billed) was never executed.

## Next step

User: add the new settings to `.env.example`, run the billed script on the simple then complex transcript to produce the trace deliverable, review, push and open the PR against `session-11/live`.
