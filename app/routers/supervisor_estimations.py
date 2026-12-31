"""The session 14 supervisor flow over HTTP: start, resume, read state.

Drives the compiled supervisor graph built at startup (``app.state.supervisor_graph``). Gated by
``SUPERVISOR_ENDPOINT_ENABLED`` (404 when off, before body validation): billed LLM calls, no auth here. The input guardrails
run in ``get_safe_supervisor_request`` (400 on rejection). 503 when the graph could not be built at startup. The thread id is
``s14:<estimation_id>``: both graphs share ONE checkpointer table, and the namespace keeps the same id sent to ``/graph`` and
to ``/supervisor`` from interleaving two incompatible states. A node failure is degraded by the graph itself
(``status = "needs_review"``); an LLM / retrieval error that still escapes is mapped by main.py (502).
"""

from typing import Annotated, Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command

from app.config import settings
from app.dependencies import get_safe_supervisor_request, require_supervisor_endpoint
from app.routers.run_guard import exclusive_run
from app.schemas.supervisor_estimation import (
    PendingReview,
    SupervisorEstimateRequest,
    SupervisorResumeRequest,
    SupervisorRunState,
)
from app.services.graph.supervisor.build import supervisor_recursion_limit
from app.services.graph.supervisor.state import privilege_violations

logger = structlog.get_logger()

router = APIRouter(prefix="/estimate/supervisor", tags=["estimate-supervisor"], dependencies=[Depends(require_supervisor_endpoint)])

SafeRequest = Annotated[SupervisorEstimateRequest, Depends(get_safe_supervisor_request)]

THREAD_PREFIX = "s14"


def _require_graph(request: Request) -> Any:
    graph = getattr(request.app.state, "supervisor_graph", None)
    if graph is None:
        logger.error("supervisor_failed", reason="supervisor_graph_unavailable")
        raise HTTPException(status_code=503, detail="Supervisor graph is not available.")
    return graph


def _config(estimation_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": f"{THREAD_PREFIX}:{estimation_id}"},
        "recursion_limit": supervisor_recursion_limit(settings.supervisor_max_steps),
    }


def _is_unknown(snapshot: Any) -> bool:
    return not snapshot.created_at and not snapshot.values


def _pending_review(estimation_id: str, snapshot: Any) -> PendingReview | None:
    interrupts = list(snapshot.interrupts or ()) or [i for task in snapshot.tasks for i in task.interrupts]
    if not snapshot.next or not interrupts:
        return None
    value = interrupts[0].value or {}
    return PendingReview(
        gate=value.get("gate", "low_confidence_review"),
        estimation_id=estimation_id,
        reasons=value.get("reasons") or [],
        confidence=value.get("confidence"),
        threshold=value.get("threshold"),
        estimate=value.get("estimate"),
        validation=value.get("validation"),
        divergence=value.get("divergence"),
        persist_requested=bool(value.get("persist_requested")),
    )


def _run_state(estimation_id: str, snapshot: Any) -> SupervisorRunState:
    """A LangGraph ``StateSnapshot`` as the public ``SupervisorRunState``."""
    values = snapshot.values or {}
    pending = _pending_review(estimation_id, snapshot)
    return SupervisorRunState(
        estimation_id=estimation_id,
        state="completed" if not snapshot.next else ("paused" if pending else "running"),
        # Derived, never stored: while paused the run is mid-node.
        status="awaiting_human_review" if pending else "running" if snapshot.next else (values.get("status") or "needs_review"),
        pending_review=pending,
        estimate=values.get("estimate"),
        confidence=values.get("confidence"),
        requirements=values.get("requirements") or [],
        components=values.get("components") or [],
        budget_matches=values.get("budget_matches") or [],
        validation=values.get("validation"),
        human_decision=values.get("human_decision"),
        proposals=values.get("proposals") or [],
        divergence=values.get("divergence"),
        competition=values.get("synthesis"),
        persistence=values.get("saved"),
        routing_history=values.get("routing_history") or [],
        agent_contributions=values.get("agent_contributions") or [],
        privilege_violations=privilege_violations(values),
        errors=values.get("errors") or [],
    )


@router.post("", response_model=SupervisorRunState)
async def start_supervisor(request: Request, body: SafeRequest) -> SupervisorRunState:
    """Start a run; it completes, or pauses at the review gate."""
    graph = _require_graph(request)
    estimation_id = body.estimation_id or str(uuid4())
    config = _config(estimation_id)
    with exclusive_run(config["configurable"]["thread_id"]):
        snapshot = await graph.aget_state(config)
        if not _is_unknown(snapshot):
            # A run cut short (API restart): nothing waits for a human, so the same project continues where it stopped.
            if not snapshot.next or _pending_review(estimation_id, snapshot) or snapshot.values.get("transcript") != body.transcript:
                raise HTTPException(status_code=409, detail="This estimation_id already has a run; use a new id.")
            await graph.ainvoke(None, config)
        else:
            await graph.ainvoke({"transcript": body.transcript, "estimation_id": estimation_id}, config)
        return _run_state(estimation_id, await graph.aget_state(config))


@router.post("/{estimation_id}/resume", response_model=SupervisorRunState)
async def resume_supervisor(request: Request, estimation_id: str, body: SupervisorResumeRequest) -> SupervisorRunState:
    """Resume a paused run with the reviewer's decision; it continues to the end."""
    graph = _require_graph(request)
    config = _config(estimation_id)
    with exclusive_run(config["configurable"]["thread_id"]):
        snapshot = await graph.aget_state(config)
        if _is_unknown(snapshot):
            raise HTTPException(status_code=404, detail="Unknown estimation_id.")
        if not snapshot.next:
            raise HTTPException(status_code=409, detail="No pending human review for this estimation_id (already completed).")
        await graph.ainvoke(Command(resume=body.model_dump(exclude_unset=True)), config)
        return _run_state(estimation_id, await graph.aget_state(config))


@router.get("/{estimation_id}/state", response_model=SupervisorRunState)
async def supervisor_state(request: Request, estimation_id: str) -> SupervisorRunState:
    """Read the current snapshot of a run (pending review and artifacts)."""
    graph = _require_graph(request)
    snapshot = await graph.aget_state(_config(estimation_id))
    if _is_unknown(snapshot):
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    return _run_state(estimation_id, snapshot)
