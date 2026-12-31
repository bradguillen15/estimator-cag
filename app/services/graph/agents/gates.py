"""The two human gates: ``interrupt()`` pauses the run, ``Command(resume=<decision>)`` continues it.

A gate PAUSES the graph and surfaces a payload for a human. The state is held durably by the checkpointer until the
backend resumes it; ``interrupt`` then RETURNS the decision and the node finishes. Discipline: ``interrupt()`` is the
FIRST statement (on resume LangGraph re-executes the node from the top, and ``GraphInterrupt`` must not cross a span as
if it were an error) and only plain last-write-wins fields are written afterwards, never a reducer channel.

Gate 1 decision: ``{"approved": bool, "modules": [{"name", "tasks": [{"name", "description"}]}]}``. ``approved``
defaults to true when omitted; ``modules`` is the human-edited tree (omit it to accept the proposed structure). A run
that is NOT approved ends with ``status = "rejected"`` (``fan_out_hours`` routes it to END): rejecting a structure is a
final human decision, not a failure to fall back from; start a new run to try again.

Gate 2 decision: ``{"validated": bool, "estimate_overrides": {...}, "want_proposal": bool}``. Overrides are merged over
the estimate and the totals recomputed; ``status`` becomes ``validated`` or ``needs_review``.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import interrupt

from app.services.graph.deps import GraphDeps
from app.services.graph.estimate import apply_overrides, modules_from_structure, with_unique_task_names
from app.services.graph.state import EstimationState

log = structlog.get_logger()

STRUCTURE_GATE = "structure_review"
FINAL_GATE = "final_review"


async def human_gate_structure(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:  # noqa: ARG001 - uniform node signature
    decision = interrupt(
        {
            "gate": STRUCTURE_GATE,
            "estimation_id": state.get("estimation_id"),
            "complexity": state.get("complexity"),
            "structure": state.get("structure"),
        }
    )
    with logfire.span("node: human_gate_structure"):
        decision = decision or {}
        approved = bool(decision.get("approved", True))
        modules = with_unique_task_names(decision.get("modules") or modules_from_structure(state.get("structure")))
        log.info("graph_gate_structure_resumed", approved=approved, modules=len(modules))
        update: dict[str, Any] = {"approved_modules": modules, "gate1_decision": decision}
        if not approved:
            update["status"] = "rejected"
        return update


async def human_gate_analysis(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:  # noqa: ARG001
    decision = interrupt(
        {
            "gate": FINAL_GATE,
            "estimation_id": state.get("estimation_id"),
            "estimate": state.get("estimate"),
            "analysis_report": state.get("analysis_report"),
            "errors": state.get("errors") or [],
        }
    )
    with logfire.span("node: human_gate_analysis"):
        decision = decision or {}
        overrides = decision.get("estimate_overrides") or {}
        estimate = apply_overrides(state.get("estimate"), overrides)
        status = "validated" if decision.get("validated") else "needs_review"
        log.info(
            "graph_gate_analysis_resumed",
            validated=bool(decision.get("validated")),
            want_proposal=bool(decision.get("want_proposal")),
            overrides=len(overrides),
        )
        return {"estimate": estimate, "gate2_decision": decision, "status": status}
