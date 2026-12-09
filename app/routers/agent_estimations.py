"""The agent in the estimation wizard (session 12 live): ``POST /api/v1/estimate/agent/{structure,hours}``.

Two endpoints, one per wizard step the agent conducts around the human review gate. ``/structure`` returns the agent's
module -> task tree; ``/hours`` runs the deterministic per-task pass and the agent recovers only the tasks it could not
ground. Both are gated by ``AGENT_ENDPOINT_ENABLED`` (404 when off): a billed gpt-5 loop with no auth here. The input
guardrails run in the ``get_safe_*`` dependencies, before the agent starts.
"""

from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import (
    get_agent_wizard_service,
    get_safe_agent_hours_request,
    get_safe_agent_structure_request,
    require_agent_endpoint,
)
from app.schemas.agent_estimation import (
    AgentHoursRequest,
    AgentHoursResponse,
    AgentStructureRequest,
    AgentStructureResponse,
)
from app.services.agent.wizard import AgentWizardService

logger = structlog.get_logger()

# The gate is the first dependency, so a disabled endpoint answers 404 even for a malformed or hostile body.
router = APIRouter(prefix="/estimate/agent", tags=["estimate-agent"], dependencies=[Depends(require_agent_endpoint)])

SafeStructureRequest = Annotated[AgentStructureRequest, Depends(get_safe_agent_structure_request)]
SafeHoursRequest = Annotated[AgentHoursRequest, Depends(get_safe_agent_hours_request)]
Service = Annotated[AgentWizardService | None, Depends(get_agent_wizard_service)]


def _require(service: AgentWizardService | None) -> AgentWizardService:
    if service is None:
        # No OPENAI_API_KEY: neither the embedder nor the Responses provider can be built.
        logger.error("agent_failed", reason="service_unavailable")
        raise HTTPException(status_code=500, detail="Agent service is not available.")
    return service


# Domain errors (LLMProviderError -> 502, RetrievalError -> 502, ...) are mapped by the handlers in main.py.
@router.post("/structure", response_model=AgentStructureResponse)
async def propose_structure(body: SafeStructureRequest, service: Service) -> AgentStructureResponse:
    """Phase 1: the agent decomposes the brief into modules and tasks (no tools, no hours)."""
    return await _require(service).propose_structure(
        body.description, persona=body.persona, reasoning_effort=body.reasoning_effort
    )


@router.post("/hours", response_model=AgentHoursResponse)
async def estimate_hours(body: SafeHoursRequest, service: Service) -> AgentHoursResponse:
    """Phase 2: deterministic hours per task, then the agent recovers the tasks it could not ground."""
    return await _require(service).estimate_hours(
        body.modules, persona=body.persona, reasoning_effort=body.reasoning_effort, max_iterations=body.max_iterations
    )
