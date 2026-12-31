"""The multi-agent estimation graph over HTTP (session 13): start, resume, read state, stateless proposal.

Drives the compiled graph built at startup (``app.state.graph``) with the ``estimation_id`` as the checkpointer
``thread_id``. Gated by ``GRAPH_ENDPOINT_ENABLED`` (404 when off, before body validation): billed LLM calls, no auth here.
The input guardrails run in ``get_safe_graph_request`` (400 on rejection). 503 when the graph could not be built at
startup (e.g. the checkpointer's Postgres was unreachable). The graph degrades a failing node to ``status =
"needs_review"`` itself; an LLM / retrieval error that still escapes (the proposal endpoint) is mapped by main.py (502).
"""

from typing import Annotated, Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command
from pydantic import ValidationError

from app.config import settings
from app.dependencies import get_proposal_builder, get_safe_graph_request, guard_modules, require_graph_endpoint
from app.routers.run_guard import exclusive_run
from app.schemas.graph_estimation import (
    FinalDecision,
    GraphEstimateRequest,
    GraphProposalResponse,
    GraphResumeRequest,
    GraphRunState,
    PendingGate,
    StructureDecision,
)
from app.services.graph.agents.proposal import ProposalBuilder

logger = structlog.get_logger()

router = APIRouter(prefix="/estimate", tags=["estimate-graph"], dependencies=[Depends(require_graph_endpoint)])

SafeRequest = Annotated[GraphEstimateRequest, Depends(get_safe_graph_request)]


def _require_graph(request: Request) -> Any:
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        logger.error("graph_failed", reason="graph_unavailable")
        raise HTTPException(status_code=503, detail="Estimation graph is not available.")
    return graph


def _config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": estimation_id}}


def _pending_gate(estimation_id: str, snapshot: Any) -> PendingGate | None:
    interrupts = list(snapshot.interrupts or ()) or [i for task in snapshot.tasks for i in task.interrupts]
    if not snapshot.next or not interrupts:
        return None
    value = interrupts[0].value or {}
    return PendingGate(
        gate=value.get("gate", "unknown"),
        estimation_id=estimation_id,
        payload={k: v for k, v in value.items() if k not in ("gate", "estimation_id")},
    )


def _run_state(estimation_id: str, snapshot: Any) -> GraphRunState:
    """A LangGraph ``StateSnapshot`` as the public ``GraphRunState``."""
    values = snapshot.values or {}
    gate = _pending_gate(estimation_id, snapshot)
    return GraphRunState(
        estimation_id=estimation_id,
        state="completed" if not snapshot.next else ("paused" if gate else "running"),
        status=values.get("status"),
        pending_gate=gate,
        complexity=values.get("complexity"),
        structure=values.get("structure"),
        task_hours=values.get("task_hours") or [],
        estimate=values.get("estimate"),
        analysis_report=values.get("analysis_report"),
        proposal=values.get("proposal"),
        errors=values.get("errors") or [],
    )


@router.post("/graph", response_model=GraphRunState)
async def start_graph(request: Request, body: SafeRequest) -> GraphRunState:
    """Start the flow and run it to the first human gate."""
    graph = _require_graph(request)
    estimation_id = body.estimation_id or str(uuid4())
    config = _config(estimation_id)
    with exclusive_run(config["configurable"]["thread_id"]):
        snapshot = await graph.aget_state(config)
        if snapshot.values:
            # A run cut short (API restart): nothing waits for a human, so the same project continues where it stopped.
            if not snapshot.next or _pending_gate(estimation_id, snapshot) or snapshot.values.get("transcript") != body.transcript:
                raise HTTPException(status_code=409, detail="This estimation_id already has a run; use a new id.")
            await graph.ainvoke(None, config)
        else:
            await graph.ainvoke({"transcript": body.transcript, "estimation_id": estimation_id}, config)
        return _run_state(estimation_id, await graph.aget_state(config))


@router.post("/graph/{estimation_id}/resume", response_model=GraphRunState)
async def resume_graph(request: Request, estimation_id: str, body: GraphResumeRequest) -> GraphRunState:
    """Resume a paused run with the human's decision; it continues to the next gate or to the end."""
    graph = _require_graph(request)
    config = _config(estimation_id)
    with exclusive_run(config["configurable"]["thread_id"]):
        snapshot = await graph.aget_state(config)
        if not snapshot.next:
            raise HTTPException(status_code=409, detail="No pending human gate for this estimation_id (completed or unknown).")
        model = StructureDecision if "human_gate_structure" in snapshot.next else FinalDecision
        try:
            decision = model.model_validate(body.decision).model_dump(exclude_unset=True)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_input=False, include_url=False, include_context=False)) from exc
        for edited in (decision, decision.get("estimate_overrides") or {}):
            if edited.get("modules"):
                edited["modules"] = guard_modules(edited["modules"])
        await graph.ainvoke(Command(resume=decision), config)
        return _run_state(estimation_id, await graph.aget_state(config))


@router.get("/graph/{estimation_id}/state", response_model=GraphRunState)
async def graph_state(request: Request, estimation_id: str) -> GraphRunState:
    """Read the current snapshot of a run (pending gate and artifacts)."""
    graph = _require_graph(request)
    snapshot = await graph.aget_state(_config(estimation_id))
    if not snapshot.created_at and not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    return _run_state(estimation_id, snapshot)


@router.post("/graph/{estimation_id}/proposal", response_model=GraphProposalResponse)
async def graph_proposal(
    request: Request, estimation_id: str, build: Annotated[ProposalBuilder, Depends(get_proposal_builder)]
) -> GraphProposalResponse:
    """Draft a commercial proposal from the run's current estimate. Stateless: the graph is read, never mutated."""
    if not settings.graph_proposal_enabled:
        raise HTTPException(status_code=404, detail="Not Found")
    graph = _require_graph(request)
    snapshot = await graph.aget_state(_config(estimation_id))
    if not snapshot.created_at and not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    values = snapshot.values or {}
    if not values.get("estimate"):
        raise HTTPException(status_code=409, detail="This run has no estimate yet.")
    proposal = await build(values["estimate"], values.get("analysis_report"))
    return GraphProposalResponse(**proposal.model_dump())
