"""``POST /api/v1/estimate/graph`` (session 13): the estimation flow as a LangGraph run.

Drives the compiled graph built at startup (``app.state.graph``) with the request's ``estimation_id`` as the checkpointer
``thread_id``. Gated by ``GRAPH_ENDPOINT_ENABLED`` (404 when off, before body validation): billed LLM calls, no auth
here. The input guardrails run in ``get_safe_graph_request`` (400 on rejection). 503 when the graph could not be built
at startup (e.g. the checkpointer's Postgres was unreachable); LLM / retrieval failures are mapped by main.py handlers.
"""

from typing import Annotated
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from app.dependencies import get_safe_graph_request, require_graph_endpoint
from app.schemas.graph_estimation import GraphEstimateRequest, GraphEstimateResponse

logger = structlog.get_logger()

router = APIRouter(prefix="/estimate", tags=["estimate-graph"], dependencies=[Depends(require_graph_endpoint)])

SafeRequest = Annotated[GraphEstimateRequest, Depends(get_safe_graph_request)]


@router.post("/graph", response_model=GraphEstimateResponse)
async def estimate_graph(request: Request, body: SafeRequest) -> GraphEstimateResponse:
    """Run the graph over a transcript and return the estimate and its status."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        logger.error("graph_failed", reason="graph_unavailable")
        raise HTTPException(status_code=503, detail="Estimation graph is not available.")
    estimation_id = body.estimation_id or str(uuid4())
    result = await graph.ainvoke(
        {"transcript": body.transcript, "estimation_id": estimation_id},
        {"configurable": {"thread_id": estimation_id}},
    )
    return GraphEstimateResponse(
        estimation_id=estimation_id,
        status=result.get("status") or "needs_review",
        estimate=result.get("estimate"),
        requirements=result.get("requirements") or [],
        components=result.get("components") or [],
        budget_matches=result.get("budget_matches") or [],
        errors=result.get("errors") or [],
    )
