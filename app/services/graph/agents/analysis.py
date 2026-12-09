"""``analysis_agent``: a reliability report over the estimate, for an informed gate 2.

It never changes a number: it tells the human HOW MUCH to trust the estimate and WHERE it is soft. The grounded-task ratio
is computed deterministically and overrides whatever the model echoed.
"""

import asyncio
from typing import Any

import logfire
import structlog

from app.prompts.loader import render_graph_analysis_prompt
from app.services.graph.deps import GraphDeps
from app.services.graph.estimate import grounded_ratio
from app.services.graph.schemas import ReliabilityReport
from app.services.graph.state import EstimationState

log = structlog.get_logger()


async def analysis_agent(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    with logfire.span("node: analysis_agent"):
        estimate = state.get("estimate") or {}
        ratio = grounded_ratio(estimate)
        system, user = render_graph_analysis_prompt(estimate)
        report = await asyncio.to_thread(deps.provider.complete_structured, system, user, ReliabilityReport, deps.analysis_model)
        report.grounded_task_ratio = ratio
        log.info("graph_analysis_done", confidence=report.overall_confidence, ratio=ratio, weak_points=len(report.weak_points))
        return {"analysis_report": report.model_dump()}
