"""The hours branch: a Send fan-out of deterministic per-task lookups, then one join that recovers the doubtful rows.

* ``estimate_task_hours`` is the FAN-OUT BRANCH. ``fan_out_hours`` (build.py) dispatches one ``Send`` per approved task,
  so many copies of this node run in parallel, each doing ONE deterministic vector search over the historical-task corpus
  (the session 10 ``estimate_one``). The ``Send`` argument is the node's whole input (``{"module", "task", "description"}``),
  NOT the graph state. Each branch returns a one-element ``task_hours`` list that ``merge_task_hours`` merges by key.
* ``recover_and_handover`` is the JOIN, run once after the branches settle. It flags the doubtful rows (no match,
  contradicting analogs, low reliability) and, only if any, runs the session 12 recovery loop ONCE over the batch (one
  gpt-5 loop rather than one per branch bounds its concurrency; zero extra cost when nothing is flagged). The flag and merge
  rules are the wizard's (``services/agent/hours_merge.py``). It builds the estimate and hands over to ``analysis_agent``
  with ``Command(goto=..., update=...)``.

A failing lookup (embeddings API or database) raises ``RetrievalError`` so the retry policy can retry it; if it still fails,
the branch's error handler (``resilience.py``) degrades ONLY that task to an unmatched row, so one bad task does not abort
its siblings and the join flags it for recovery.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import Command

from app.embedding_pipeline.schemas import TaskHoursEstimate
from app.exceptions import RetrievalError
from app.services.agent.hours_merge import flag_tasks, merge_recovered
from app.services.graph.deps import GraphDeps
from app.services.graph.estimate import build_estimate
from app.services.graph.state import EstimationState

log = structlog.get_logger()


async def estimate_task_hours(state: dict[str, Any], deps: GraphDeps) -> dict[str, Any]:
    with logfire.span("node: estimate_task_hours"):
        module, task, description = state["module"], state["task"], state.get("description")
        try:
            estimate = await deps.hours_estimator.estimate_one(module, task, description)
        except Exception as exc:  # noqa: BLE001 - embeddings-API or database failures
            log.warning("graph_task_hours_failed", module=module, task=task, error_type=type(exc).__name__)
            raise RetrievalError("No se pudo recuperar el contexto histórico.") from exc
        log.info("graph_task_hours_branch", module=module, task=task, has_match=estimate.has_match, hours=estimate.estimated_hours)
        return {"task_hours": [estimate.model_dump()]}


async def recover_and_handover(state: EstimationState, deps: GraphDeps) -> Command[Any]:
    with logfire.span("node: recover_and_handover"):
        approved = state.get("approved_modules") or []
        rows = state.get("task_hours") or []
        estimates = [TaskHoursEstimate.model_validate(row) for row in rows]
        descriptions = {(m.get("name"), t.get("name")): t.get("description") for m in approved for t in m.get("tasks") or []}
        flagged = flag_tasks(estimates, descriptions, deps.min_reliability)

        recovered = 0
        if flagged:
            log.info("graph_recovery_start", flagged=len(flagged), total=len(estimates))
            run = await deps.recovery_agent.run(flagged)
            estimates, recovered = merge_recovered(estimates, run.derivations, deps.contradiction_threshold)
        merged = [estimate.model_dump() for estimate in estimates]
        estimate = build_estimate(approved, merged)
        log.info(
            "graph_recovery_done",
            flagged=len(flagged),
            recovered=recovered,
            total_engineer_hours=estimate["total_engineer_hours"],
        )
        return Command(goto="analysis_agent", update={"estimate": estimate, "task_hours": merged})
