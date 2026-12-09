"""``structure_agent``: the module -> task breakdown, by reusing the session 12 ``StructureAgent`` as is.

The classifier's complexity picks the reasoning effort through a settings mapping (data, not a branch); an unknown
complexity falls back to the agent's own default. The agent is natively async, so it is awaited directly.
"""

from typing import Any

import logfire
import structlog

from app.services.graph.deps import GraphDeps
from app.services.graph.state import EstimationState

log = structlog.get_logger()


async def structure_agent(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    with logfire.span("node: structure_agent"):
        brief = state.get("reformulated_transcript") or state.get("transcript") or ""
        effort = deps.effort_by_complexity.get(state.get("complexity") or "medium")
        structure, _trace = await deps.structure_agent.run(brief, reasoning_effort=effort)
        log.info(
            "graph_structure_done",
            modules=len(structure.modules),
            tasks=sum(len(m.tasks) for m in structure.modules),
            effort=effort,
        )
        return {"structure": structure.model_dump()}
