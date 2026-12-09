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

from app.embedding_pipeline.schemas import (
    TaskHoursEstimate,
    TaskHoursModuleInput,
    TaskHoursResult,
    TaskNeighbor,
)
from app.exceptions import RetrievalError
from app.schemas.agent_estimation import AgentHoursResponse, AgentStructureResponse
from app.services.agent.phases import HoursRecoveryAgent, StructureAgent
from app.services.agent.schemas import AgentTaskRef, AgentTrace

log = structlog.get_logger()


class TaskHoursBaseline(Protocol):
    async def estimate_all(self, modules: list[TaskHoursModuleInput]) -> TaskHoursResult: ...


def flag_reason(estimate: TaskHoursEstimate, min_reliability: float) -> str | None:
    """Why (if at all) a deterministic estimate is worth handing to the agent."""
    if not estimate.has_match:
        return "no historical analog under the distance threshold"
    if estimate.hours_range is not None:
        return "historical analogs contradict (a range, not a point)"
    if estimate.reliability is not None and estimate.reliability < min_reliability:
        return f"low reliability ({estimate.reliability})"
    return None


class AgentWizardService:
    def __init__(
        self,
        *,
        structure_agent: StructureAgent,
        recovery_agent: HoursRecoveryAgent,
        baseline: TaskHoursBaseline,
        min_reliability: float = 0.35,
    ) -> None:
        self._structure_agent = structure_agent
        self._recovery_agent = recovery_agent
        self._baseline = baseline
        self._min_reliability = min_reliability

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

        descriptions = {(m.name, t.name): t.description for m in modules for t in m.tasks}
        flagged: list[AgentTaskRef] = []
        for estimate in base.tasks:
            reason = flag_reason(estimate, self._min_reliability)
            if reason is not None:
                flagged.append(
                    AgentTaskRef(
                        module=estimate.module,
                        task=estimate.task,
                        description=descriptions.get((estimate.module, estimate.task)),
                        reason=reason,
                    )
                )
        if not flagged:
            return AgentHoursResponse(tasks=base.tasks, agent_trace=AgentTrace(), flagged=0, recovered=0)

        log.info("agent_hours_flagged", flagged=len(flagged), total=len(base.tasks))
        run = await self._recovery_agent.run(
            flagged, persona=persona, reasoning_effort=reasoning_effort, max_iterations=max_iterations
        )
        # Overwrite only the tasks the agent actually grounded; the rest keep their deterministic row.
        recovered = {
            (d.module, d.task): d for d in run.derivations if d.has_match and d.estimated_hours is not None
        }
        merged: list[TaskHoursEstimate] = []
        for estimate in base.tasks:
            derivation = recovered.get((estimate.module, estimate.task))
            if derivation is None:
                merged.append(estimate)
                continue
            merged.append(
                estimate.model_copy(
                    update={
                        "estimated_hours": derivation.estimated_hours,
                        "reliability": derivation.reliability,
                        "dispersion": derivation.dispersion,
                        "has_match": True,
                        # The agent recovered a point estimate from its own analogs: the baseline range and neighbours are stale.
                        "hours_range": None,
                        "neighbors": [
                            TaskNeighbor(
                                source_id=n.source_id,
                                budget_id=n.budget_id,
                                estimated_hours=n.estimated_hours,
                                distance=n.distance,
                            )
                            for n in derivation.neighbors
                            if n.source_id is not None
                        ],
                    }
                )
            )
        log.info("agent_hours_merged", flagged=len(flagged), recovered=len(recovered), stopped_reason=run.stopped_reason)
        return AgentHoursResponse(
            tasks=merged,
            agent_trace=run.trace,
            flagged=len(flagged),
            recovered=len(recovered),
            stopped_reason=run.stopped_reason,
        )
