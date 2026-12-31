"""Readiness probe. Liveness (``GET /health``, in ``main.py``) touches nothing; this one checks the backing services.

It never calls the LLM: a billed or rate-limited probe would turn a provider problem into an outage of ours.
"""

from collections.abc import Callable
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Response, status

from app.dependencies import get_readiness_checks
from app.schemas.health import DependencyCheck, ReadinessResponse

logger = structlog.get_logger()
router = APIRouter(tags=["health"])


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(
    response: Response, checks: Annotated[dict[str, tuple[Callable[[], None], bool]], Depends(get_readiness_checks)]
) -> ReadinessResponse:
    """200 when every required dependency answers, 503 otherwise; the body names the one that failed."""
    results = {name: _run(check, required) for name, (check, required) in checks.items()}
    ready = all(result.ok for result in results.values() if result.required)
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        logger.warning("readiness_failed", **{name: result.detail for name, result in results.items()})
    return ReadinessResponse(status="ready" if ready else "not_ready", checks=results)


def _run(check: Callable[[], None], required: bool) -> DependencyCheck:
    try:
        check()
    except Exception as exc:  # noqa: BLE001 - any failure means "not reachable"; only the type is exposed.
        return DependencyCheck(ok=False, required=required, detail=type(exc).__name__)
    return DependencyCheck(ok=True, required=required, detail="ok")
