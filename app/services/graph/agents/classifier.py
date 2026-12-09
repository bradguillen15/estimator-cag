"""``classifier_agent``: the entry agent (complexity + reformulation), then an explicit handover to ``structure_agent``.

One structured call (sync SDK, so in a worker thread). The complexity later picks the structure agent's reasoning effort;
the reformulated brief replaces the raw transcript downstream. The node hands over with ``Command(goto=..., update=...)``:
control AND the state it produced move together.
"""

import asyncio
from typing import Any

import logfire
import structlog
from langgraph.types import Command

from app.prompts.loader import render_graph_classifier_prompt
from app.services.graph.deps import GraphDeps
from app.services.graph.schemas import ComplexityClassification
from app.services.graph.state import EstimationState

log = structlog.get_logger()


async def classifier_agent(state: EstimationState, deps: GraphDeps) -> Command[Any]:
    with logfire.span("node: classifier_agent"):
        system, user = render_graph_classifier_prompt(state["transcript"])
        result = await asyncio.to_thread(
            deps.provider.complete_structured, system, user, ComplexityClassification, deps.classifier_model
        )
        log.info("graph_classifier_done", complexity=result.complexity, brief_chars=len(result.reformulated_transcript))
        return Command(
            goto="structure_agent",
            update={"complexity": result.complexity, "reformulated_transcript": result.reformulated_transcript},
        )
