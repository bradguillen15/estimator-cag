"""HTTP layer for per-task hours (session 10 live): ``POST /estimate/tasks/hours``.

Same mounting style as ``/search`` (no ``/api/v1``, AGENTS 7 #12). No auth or rate limiter yet. Validation lives in
``TaskHoursRequest`` (422); the consensus lives in ``task_hours``.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_task_hours_estimator
from app.embedding_pipeline.schemas import TaskHoursRequest, TaskHoursResult
from app.embedding_pipeline.task_hours import TaskHoursEstimator

log = structlog.get_logger()

router = APIRouter(prefix="/estimate/tasks", tags=["estimate-tasks"])


@router.post("/hours", response_model=TaskHoursResult)
async def hours(
    request: TaskHoursRequest,
    estimator: TaskHoursEstimator | None = Depends(get_task_hours_estimator),
) -> TaskHoursResult:
    """Estimate hours for every submitted task from the historical task corpus."""
    if estimator is None:
        log.error("task_hours_failed", reason="estimator_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")
    try:
        return await estimator.estimate_all(request.modules)
    except Exception as exc:  # noqa: BLE001 — embeddings-API or database failures become a 500.
        log.error("task_hours_failed", reason="estimate_error", error_type=type(exc).__name__, error=str(exc)[:300])
        raise HTTPException(status_code=500, detail="Failed to estimate task hours.") from exc
