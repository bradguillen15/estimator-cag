"""Use cases of the agent in the estimation wizard (session 12 live). Knows nothing about HTTP.

* ``propose_structure``: phase 1, the agent decomposes the brief (no tools, no hours).
* ``estimate_hours``: phase 2, HYBRID. The deterministic per-task consensus (session 10) runs first; only the tasks it
  could not ground (no match, contradicting neighbours, low reliability) go to the recovery loop, and what the agent
  recovers is merged over the baseline. The agent is never invoked when nothing is flagged: zero extra cost on the
  happy path.
"""

from __future__ import annotations

from typing import Protocol

import structlog

from app.embedding_pipeline.schemas import TaskHoursModuleInput, TaskHoursResult
from app.exceptions import RetrievalError
from app.schemas.agent_estimation import AgentHoursResponse, AgentStructureResponse
from app.services.agent.hours_merge import flag_tasks, merge_recovered
from app.services.agent.phases import HoursRecoveryAgent, StructureAgent
from app.services.agent.schemas import AgentTrace
from app.services.graph.estimate import with_unique_task_names

log = structlog.get_logger()


class TaskHoursBaseline(Protocol):
    async def estimate_all(self, modules: list[TaskHoursModuleInput]) -> TaskHoursResult: ...


class AgentWizardService:
    def __init__(
        self,
        *,
        structure_agent: StructureAgent,
        recovery_agent: HoursRecoveryAgent,
        baseline: TaskHoursBaseline,
        min_reliability: float = 0.35,
        contradiction_threshold: float | None = None,
    ) -> None:
        self._structure_agent = structure_agent
        self._recovery_agent = recovery_agent
        self._baseline = baseline
        self._min_reliability = min_reliability
        self._contradiction_threshold = contradiction_threshold

    async def propose_structure(
        self, description: str, *, persona: str | None = None, reasoning_effort: str | None = None
    ) -> AgentStructureResponse:
        """``description`` and ``persona`` must already have passed the input guardrails. Raises ``LLMProviderError``."""
        structure, trace = await self._structure_agent.run(description, persona=persona, reasoning_effort=reasoning_effort)
        confidence = structure.confidence if structure.modules else "low"
        return AgentStructureResponse(
            modules=structure.modules, confidence=confidence, reasoning=structure.reasoning, agent_trace=trace
        )

    async def estimate_hours(
        self,
        modules: list[TaskHoursModuleInput],
        *,
        persona: str | None = None,
        reasoning_effort: str | None = None,
        max_iterations: int | None = None,
    ) -> AgentHoursResponse:
        """Raises ``RetrievalError`` when the deterministic pass fails and ``LLMProviderError`` when the agent's turn does."""
        try:
            base = await self._baseline.estimate_all(modules)
        except Exception as exc:  # noqa: BLE001 — embeddings-API or database failures
            log.error("agent_hours_baseline_failed", error_type=type(exc).__name__, error=str(exc)[:300])
            raise RetrievalError("No se pudo recuperar el contexto histórico.") from exc

        # Recovered hours are matched by (module, task): a repeated name gets a number so it keeps its own hours.
        modules = [TaskHoursModuleInput(**m) for m in with_unique_task_names([m.model_dump() for m in modules])]
        rows = with_unique_task_names([{"name": row.module, "tasks": [{"name": row.task}]} for row in base.tasks])
        base = TaskHoursResult(tasks=[r.model_copy(update={"task": u["tasks"][0]["name"]}) for r, u in zip(base.tasks, rows, strict=True)])
        descriptions = {(m.name, t.name): t.description for m in modules for t in m.tasks}
        flagged = flag_tasks(base.tasks, descriptions, self._min_reliability)
        if not flagged:
            return AgentHoursResponse(tasks=base.tasks, agent_trace=AgentTrace(), flagged=0, recovered=0)

        log.info("agent_hours_flagged", flagged=len(flagged), total=len(base.tasks))
        run = await self._recovery_agent.run(
            flagged, persona=persona, reasoning_effort=reasoning_effort, max_iterations=max_iterations
        )
        merged, recovered = merge_recovered(base.tasks, run.derivations, self._contradiction_threshold)
        log.info("agent_hours_merged", flagged=len(flagged), recovered=recovered, stopped_reason=run.stopped_reason)
        return AgentHoursResponse(
            tasks=merged,
            agent_trace=run.trace,
            flagged=len(flagged),
            recovered=recovered,
            stopped_reason=run.stopped_reason,
        )
