"""The agent's two wizard phases (session 12 live), around the human review gate.

* ``StructureAgent``: ONE reasoned turn, no tools, no hours. Decomposes the brief into modules -> tasks (grounding the
  structure in budgets would impoverish the tree); the human then reviews/edits it.
* ``HoursRecoveryAgent``: the reason -> act -> observe loop, run ONLY over the tasks the deterministic per-task pass could
  not ground. It reformulates searches and derives hours through the deterministic ``derive_task_hours`` tool; the numbers
  come from tool outputs, never from model text, so there is no final structured turn (unlike ``EstimationAgent``).

Both reach the model only through ``ResponsesLLMProvider``. The loop mechanics (chaining on ``previous_response_id``,
``call_id`` echo, errors as observations, guard) are the ones of ``EstimationAgent``; the tool-call execution is shared.
"""

import json
from typing import Any, Protocol

import structlog
from pydantic import ValidationError

from app.exceptions import LLMProviderError
from app.prompts.loader import render_agent_hours_prompt, render_agent_structure_prompt
from app.services.agent.loop import run_tool_calls
from app.services.agent.schemas import (
    AgentStep,
    AgentStructure,
    AgentTaskDerivation,
    AgentTaskHoursRun,
    AgentTaskRef,
    AgentTrace,
    HoursStopReason,
)
from app.services.agent.tools import HOURS_TOOL_SCHEMAS
from app.services.llm.base import ResponsesLLMProvider, ResponsesTurn

log = structlog.get_logger()


class _Dispatching(Protocol):
    """The recovery loop's tools (``TaskHoursTools`` satisfies it); ``dispatch`` never raises."""

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]: ...


class StructureAgent:
    def __init__(self, provider: ResponsesLLMProvider, *, model: str, reasoning_effort: str = "medium") -> None:
        self._provider = provider
        self._model = model
        self._effort = reasoning_effort

    async def run(
        self, brief: str, *, persona: str | None = None, reasoning_effort: str | None = None
    ) -> tuple[AgentStructure, AgentTrace]:
        """Raises ``LLMProviderError`` when the turn fails or its answer does not validate."""
        system, user = render_agent_structure_prompt(brief, persona)
        effort = reasoning_effort or self._effort
        log.info("agent_structure_start", model=self._model, effort=effort, persona=bool(persona))
        turn = await self._provider.create_response(
            model=self._model,
            input=[{"role": "user", "content": user}],
            instructions=system,
            reasoning_effort=effort,
            text_format=AgentStructure,
        )
        try:
            structure = AgentStructure.model_validate_json(turn.text)
        except ValidationError as exc:
            log.error("agent_structure_invalid", error_count=exc.error_count())
            raise LLMProviderError("El agente no devolvió una estructura válida. Inténtalo de nuevo.") from exc
        tasks = sum(len(module.tasks) for module in structure.modules)
        trace = AgentTrace(
            steps=[
                AgentStep(
                    step=1,
                    reasoning_summary=turn.reasoning_summary,
                    tool="propose_structure",
                    tool_args={"modules": len(structure.modules), "tasks": tasks},
                    observation=(
                        f"decomposed into {len(structure.modules)} modules / {tasks} tasks "
                        f"(confidence={structure.confidence})"
                    ),
                )
            ]
        )
        log.info("agent_structure_done", modules=len(structure.modules), tasks=tasks, confidence=structure.confidence)
        return structure, trace


class HoursRecoveryAgent:
    """Runs the recovery loop with its collaborators bound; ``tools`` is anything with ``dispatch`` (``TaskHoursTools``)."""

    def __init__(
        self,
        provider: ResponsesLLMProvider,
        tools: _Dispatching,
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

    async def run(
        self,
        flagged: list[AgentTaskRef],
        *,
        persona: str | None = None,
        reasoning_effort: str | None = None,
        max_iterations: int | None = None,
    ) -> AgentTaskHoursRun:
        """Raises ``LLMProviderError`` when a model turn fails; tool failures never raise."""
        if not flagged:
            return AgentTaskHoursRun(trace=AgentTrace(), iterations=0)
        effort = reasoning_effort or self._effort
        limit = max_iterations or self._max_iterations
        system, user = render_agent_hours_prompt(
            [
                {"module": t.module, "task": t.task, "description": t.description, "flagged": t.reason}
                for t in flagged
            ],
            persona,
        )
        trace = AgentTrace()
        derivations: dict[tuple[str, str], AgentTaskDerivation] = {}
        allowed = {(t.module, t.task) for t in flagged}
        found: dict[int, int] = {}  # chunk_id -> hours the searches of this run returned
        tokens = [0, 0]
        stopped: HoursStopReason = "completed"

        def count(turn: ResponsesTurn) -> ResponsesTurn:
            tokens[0] += turn.input_tokens or 0
            tokens[1] += turn.output_tokens or 0
            return turn

        log.info("agent_hours_recovery_start", model=self._model, effort=effort, flagged=len(flagged), max_iterations=limit)
        turn = count(
            await self._provider.create_response(
                model=self._model,
                input=[{"role": "user", "content": user}],
                instructions=system,
                tools=HOURS_TOOL_SCHEMAS,
                reasoning_effort=effort,
            )
        )
        iterations = 1
        while turn.tool_calls:
            if iterations >= limit:
                stopped = "max_iterations"
                log.warning("agent_max_iterations_reached", iterations=iterations, pending_calls=len(turn.tool_calls))
                break
            outputs = await run_tool_calls(turn, trace, self._tools.dispatch)
            _collect_derivations(turn, outputs, derivations, allowed, found)
            turn = count(
                await self._provider.create_response(
                    model=self._model,
                    input=outputs,
                    instructions=system,
                    tools=HOURS_TOOL_SCHEMAS,
                    reasoning_effort=effort,
                    previous_response_id=turn.response_id,
                )
            )
            iterations += 1

        log.info(
            "agent_hours_recovery_done",
            iterations=iterations,
            steps=len(trace.steps),
            derived=len(derivations),
            stopped_reason=stopped,
        )
        return AgentTaskHoursRun(
            derivations=list(derivations.values()),
            trace=trace,
            iterations=iterations,
            stopped_reason=stopped,
            input_tokens=tokens[0],
            output_tokens=tokens[1],
        )


def _collect_derivations(
    turn: ResponsesTurn,
    outputs: list[dict[str, Any]],
    derivations: dict[tuple[str, str], AgentTaskDerivation],
    allowed: set[tuple[str, str]],
    found: dict[int, int],
) -> None:
    """Keep every successful ``derive_task_hours`` result: the conductor merges these back over the baseline.

    Only for a flagged task and only from analogs the searches really returned: the neighbours are model-written arguments.
    """
    for call, output in zip(turn.tool_calls, outputs, strict=True):
        if call.name == "search_historical_tasks":
            found.update({i["chunk_id"]: i["estimated_hours"] for i in json.loads(output["output"]).get("items") or []})
    for call, output in zip(turn.tool_calls, outputs, strict=True):
        if call.name != "derive_task_hours":
            continue
        result = json.loads(output["output"])
        if "error" in result:
            continue
        key = (str(result.get("module", "")), str(result.get("task", "")))
        args = json.loads(call.arguments)  # valid: the dispatch above succeeded on it
        if key not in allowed or any(found.get(n.get("source_id")) != n["estimated_hours"] for n in args["neighbors"]):
            log.warning("agent_derivation_rejected", module=key[0], task=key[1], reason="unflagged task or unknown analogs")
            continue
        derivations[key] = AgentTaskDerivation(
            module=key[0],
            task=key[1],
            estimated_hours=result.get("estimated_hours"),
            reliability=result.get("reliability"),
            dispersion=result.get("dispersion"),
            has_match=bool(result.get("has_match", False)),
            neighbors=args.get("neighbors", []),
        )
