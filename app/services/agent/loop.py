"""The hand-written agent loop (session 12): reason -> act -> observe, no framework.

Mechanics (stateful chaining over the Responses API):

1. First turn: the transcript plus the tool schemas. The model emits reasoning and ``function_call`` items and stops.
2. Each ``function_call`` runs its Python tool; one ``function_call_output`` per ``call_id`` goes back.
3. The next turn chains on ``previous_response_id`` with only the new outputs (the server keeps the prior items).
4. Repeat until a turn has no function call (natural stop) or ``max_iterations`` round-trips were made (guard).
5. One last turn, with the response schema and no tools, yields the validated ``AgentEstimate``.

Every tool call becomes an ``AgentStep`` (reasoning summary, action, observation). The model reasons once per turn, so
its summary goes on the turn's first step and parallel sibling calls point back to it.
"""

import json
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from pydantic import ValidationError

from app.exceptions import LLMProviderError
from app.prompts.loader import render_agent_final_instruction, render_agent_prompt
from app.services.agent.schemas import AgentEstimate, AgentRunResult, AgentStep, AgentTrace, StopReason
from app.services.agent.tools import TOOL_SCHEMAS, AgentTools
from app.services.llm.base import ResponsesLLMProvider, ResponsesTurn, ToolCall

log = structlog.get_logger()

_OBSERVATION_MAX_CHARS = 600


Dispatch = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


async def run_tool_calls(turn: ResponsesTurn, trace: AgentTrace, dispatch: Dispatch) -> list[dict[str, Any]]:
    """Runs every function call of a turn, appends one ``AgentStep`` each and returns the ``function_call_output`` items.

    Shared by every loop of the agent (one-shot estimate, hours recovery): the model reasons once per turn, so its summary
    goes on the turn's first step and parallel sibling calls point back to it. ``dispatch`` never raises.
    """
    outputs: list[dict[str, Any]] = []
    first_step = len(trace.steps) + 1
    for call in turn.tool_calls:
        step_no = len(trace.steps) + 1
        reasoning = (
            turn.reasoning_summary if step_no == first_step else f"(parallel tool call of the turn of STEP {first_step})"
        )
        args, result = await _execute(call, dispatch)
        observation = str(result.get("summary") or result.get("error") or json.dumps(result))[:_OBSERVATION_MAX_CHARS]
        trace.steps.append(
            AgentStep(step=step_no, reasoning_summary=reasoning, tool=call.name, tool_args=args, observation=observation)
        )
        outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
    return outputs


async def _execute(call: ToolCall, dispatch: Dispatch) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        args = json.loads(call.arguments)
        if not isinstance(args, dict):
            raise TypeError("arguments must be a JSON object")
    except (json.JSONDecodeError, TypeError) as exc:
        return {}, {"error": f"Arguments of {call.name} were not a valid JSON object: {exc}"}
    return args, await dispatch(call.name, args)


class EstimationAgent:
    """Runs the loop with its collaborators bound; model, effort and the guard come from settings (injected)."""

    def __init__(
        self,
        provider: ResponsesLLMProvider,
        tools: AgentTools,
        *,
        model: str,
        reasoning_effort: str = "medium",
        max_iterations: int = 10,
    ) -> None:
        self._provider = provider
        self._tools = tools
        self._model = model
        self._effort = reasoning_effort
        self._max_iterations = max_iterations

    async def run(self, transcript: str) -> AgentRunResult:
        """Raises ``LLMProviderError`` when a model turn fails; tool failures never raise."""
        system, user = render_agent_prompt(transcript)
        trace = AgentTrace()
        tokens = [0, 0]
        stopped: StopReason = "completed"

        def count(turn: ResponsesTurn) -> ResponsesTurn:
            tokens[0] += turn.input_tokens or 0
            tokens[1] += turn.output_tokens or 0
            return turn

        log.info("agent_run_start", model=self._model, effort=self._effort, max_iterations=self._max_iterations)
        turn = count(
            await self._provider.create_response(
                model=self._model,
                input=[{"role": "user", "content": user}],
                instructions=system,
                tools=TOOL_SCHEMAS,
                reasoning_effort=self._effort,
            )
        )
        iterations = 1

        while turn.tool_calls:
            if iterations >= self._max_iterations:
                stopped = "max_iterations"
                log.warning("agent_max_iterations_reached", iterations=iterations, pending_calls=len(turn.tool_calls))
                break
            outputs = await self._run_calls(turn, trace)
            turn = count(
                await self._provider.create_response(
                    model=self._model,
                    input=outputs,
                    instructions=system,
                    tools=TOOL_SCHEMAS,
                    reasoning_effort=self._effort,
                    previous_response_id=turn.response_id,
                )
            )
            iterations += 1

        estimate: AgentEstimate | None = None
        if stopped == "completed":
            estimate = await self._final_estimate(turn, system, count)
            iterations += 1
            if estimate is None:
                stopped = "no_final_estimate"

        log.info(
            "agent_run_done",
            iterations=iterations,
            steps=len(trace.steps),
            stopped_reason=stopped,
            total_hours=estimate.total_hours if estimate else None,
        )
        return AgentRunResult(
            estimate=estimate,
            trace=trace,
            iterations=iterations,
            stopped_reason=stopped,
            input_tokens=tokens[0],
            output_tokens=tokens[1],
        )

    async def _run_calls(self, turn: ResponsesTurn, trace: AgentTrace) -> list[dict[str, Any]]:
        return await run_tool_calls(turn, trace, self._tools.dispatch)

    async def _final_estimate(self, turn: ResponsesTurn, system: str, count: Any) -> AgentEstimate | None:
        """The structured answer, or ``None`` when it cannot be obtained or does not validate (a stop reason, not a crash)."""
        try:
            final = count(
                await self._provider.create_response(
                    model=self._model,
                    input=[{"role": "user", "content": render_agent_final_instruction()}],
                    instructions=system,
                    reasoning_effort=self._effort,
                    previous_response_id=turn.response_id,
                    text_format=AgentEstimate,
                )
            )
            estimate = AgentEstimate.model_validate_json(final.text)
        except (LLMProviderError, ValidationError) as exc:
            log.error("agent_final_estimate_failed", error_type=type(exc).__name__)
            return None
        # The total is arithmetic, not model judgment: recompute it from the lines.
        return estimate.model_copy(update={"total_hours": round(sum(c.estimated_hours for c in estimate.components), 1)})
