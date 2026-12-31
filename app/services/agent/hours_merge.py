"""Pure helpers shared by the wizard's hours step and the estimation graph's join (sessions 12 and 13).

Both flows run the deterministic per-task pass first, hand only the tasks it could not ground to the recovery agent,
and merge what the agent derived over the baseline rows. The rules live here once so the two cannot drift.
"""

from collections.abc import Iterable, Mapping

from app.embedding_pipeline.schemas import TaskHoursEstimate, TaskNeighbor
from app.embedding_pipeline.synthesis import synthesize_range
from app.services.agent.schemas import AgentTaskDerivation, AgentTaskRef


def flag_reason(estimate: TaskHoursEstimate, min_reliability: float) -> str | None:
    """Why (if at all) a deterministic estimate is worth handing to the agent."""
    if not estimate.has_match:
        return "no historical analog under the distance threshold"
    if estimate.hours_range is not None:
        return "historical analogs contradict (a range, not a point)"
    if estimate.reliability is not None and estimate.reliability < min_reliability:
        return f"low reliability ({estimate.reliability})"
    return None


def flag_tasks(
    estimates: Iterable[TaskHoursEstimate],
    descriptions: Mapping[tuple[str, str], str | None],
    min_reliability: float,
) -> list[AgentTaskRef]:
    """The doubtful rows as recovery-agent inputs, in row order. ``descriptions`` is keyed by ``(module, task)``."""
    flagged: list[AgentTaskRef] = []
    for estimate in estimates:
        reason = flag_reason(estimate, min_reliability)
        if reason is not None:
            flagged.append(
                AgentTaskRef(
                    module=estimate.module,
                    task=estimate.task,
                    description=descriptions.get((estimate.module, estimate.task)),
                    reason=reason,
                )
            )
    return flagged


def merge_recovered(
    estimates: list[TaskHoursEstimate],
    derivations: Iterable[AgentTaskDerivation],
    contradiction_threshold: float | None = None,
) -> tuple[list[TaskHoursEstimate], int]:
    """Overwrite only the rows the agent actually grounded; the rest keep their deterministic row.

    Returns ``(merged rows in the input order, number of rows recovered)``. The agent's point estimate comes from its
    own analogs, so the baseline range and neighbours are replaced; analogs that still disagree keep a range
    (``contradiction_threshold``; ``None`` = synthesis off).
    """
    recovered = {(d.module, d.task): d for d in derivations if d.has_match and d.estimated_hours is not None}
    merged: list[TaskHoursEstimate] = []
    used = 0
    for estimate in estimates:
        derivation = recovered.get((estimate.module, estimate.task))
        if derivation is None:
            merged.append(estimate)
            continue
        used += 1
        neighbors = [
            TaskNeighbor(source_id=n.source_id, budget_id=n.budget_id, estimated_hours=n.estimated_hours, distance=n.distance)
            for n in derivation.neighbors
            if n.source_id is not None
        ]
        merged.append(
            estimate.model_copy(
                update={
                    "estimated_hours": derivation.estimated_hours,
                    "reliability": derivation.reliability,
                    "dispersion": derivation.dispersion,
                    "has_match": True,
                    "hours_range": None
                    if contradiction_threshold is None
                    else synthesize_range(neighbors, derivation.dispersion, threshold=contradiction_threshold),
                    "neighbors": neighbors,
                }
            )
        )
    return merged, used
