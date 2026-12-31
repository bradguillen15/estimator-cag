"""``proposal_agent``: a commercial proposal drafted from the validated estimate (optional).

``build_proposal`` is the reusable core: pure over its dict inputs plus an injected provider, so it powers both the graph
node and the stateless ``POST /estimate/graph/{id}/proposal`` endpoint (a proposal after the run, without touching the
graph). The graph reaches it only when ``route_after_gate2`` allows it.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import logfire
import structlog

from app.prompts.loader import render_graph_proposal_prompt
from app.services.graph.deps import GraphDeps
from app.services.graph.schemas import CommercialProposal
from app.services.graph.state import EstimationState
from app.services.llm.base import StructuredLLMProvider

log = structlog.get_logger()

# ``build_proposal`` with the provider and model bound: what the stateless endpoint depends on.
ProposalBuilder = Callable[[dict[str, Any], dict[str, Any] | None], Awaitable[CommercialProposal]]


async def build_proposal(
    provider: StructuredLLMProvider,
    model: str,
    estimate: dict[str, Any],
    analysis_report: dict[str, Any] | None,
) -> CommercialProposal:
    """Raises ``LLMProviderError`` when the call fails or its answer does not validate."""
    system, user = render_graph_proposal_prompt(estimate, analysis_report)
    proposal = await asyncio.to_thread(provider.complete_structured, system, user, CommercialProposal, model)
    # The headline is the estimate's, whatever the model echoed.
    return proposal.model_copy(update={"total_engineer_days": estimate.get("total_engineer_days")})


async def proposal_agent(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    with logfire.span("node: proposal_agent"):
        proposal = await build_proposal(
            deps.provider, deps.proposal_model, state.get("estimate") or {}, state.get("analysis_report")
        )
        log.info("graph_proposal_done", title=proposal.title, scope=len(proposal.scope))
        return {"proposal": proposal.body_markdown}
