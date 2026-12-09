"""The five graph nodes: ``(state, deps) -> partial update``.

Collaborators arrive through ``GraphDeps`` (bound per node in ``build.py``): nodes never import ``app.dependencies`` or
FastAPI. Every body runs inside ``with logfire.span("node: <name>")`` (a cheap no-op export-wise without a token), so one
run is one span per node.

* ``extract_requirements`` / ``classify_components``: one structured LLM call each (``complete_structured`` is sync, so
  it runs in a worker thread), prompts under ``app/prompts/graph/<version>/``.
* ``search_budgets``: per component, sequentially, the SAME search the agent uses (``AgentTools.search_budgets``:
  vector + rerank). A per-component retrieval failure is soft (appended to ``errors``, the loop continues).
* ``generate_estimate`` / ``validate_and_consolidate``: deterministic, in engineer-HOURS, reusing the agent's
  ``calculate_estimate`` (median of references + contingency) and ``validate_estimate``. Hours never come from model
  text. A component without references STAYS in the estimate at 0h flagged ``unbudgeted`` (never an invented number);
  validation then reports it and the run ends ``needs_review``.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

import logfire
import structlog

from app.prompts.loader import render_graph_classify_prompt, render_graph_extract_prompt
from app.services.agent.tools import AgentTools, BudgetRetriever, calculate_estimate, validate_estimate
from app.services.graph.schemas import ComponentClassification, RequirementsExtraction
from app.services.graph.state import BudgetMatch, Component, EstimationState
from app.services.llm.base import StructuredLLMProvider

log = structlog.get_logger()


@dataclass(frozen=True)
class GraphDeps:
    """Everything the nodes need from the outside world, injected once when the graph is built."""

    provider: StructuredLLMProvider
    retriever: BudgetRetriever
    extraction_model: str
    classification_model: str
    search_k: int = 5


async def extract_requirements(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    """Transcript -> flat list of requirements (structured LLM call)."""
    with logfire.span("node: extract_requirements"):
        system, user = render_graph_extract_prompt(state["transcript"])
        result = await asyncio.to_thread(
            deps.provider.complete_structured, system, user, RequirementsExtraction, deps.extraction_model
        )
        requirements = [r.strip() for r in result.requirements if r.strip()]
        log.info("graph_node_extract_requirements", requirements=len(requirements))
        return {"requirements": requirements}


async def classify_components(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    """Requirements -> components with a category (structured LLM call). Names are de-duplicated (case-insensitive)."""
    with logfire.span("node: classify_components"):
        system, user = render_graph_classify_prompt(state.get("requirements") or [])
        result = await asyncio.to_thread(
            deps.provider.complete_structured, system, user, ComponentClassification, deps.classification_model
        )
        components: list[Component] = []
        seen: set[str] = set()
        for item in result.components:
            name = item.name.strip()
            if name and name.lower() not in seen:
                seen.add(name.lower())
                components.append({"name": name, "category": item.category.strip()})
        log.info("graph_node_classify_components", components=len(components))
        return {"components": components}


async def search_budgets(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:
    """Retrieve historical references per component, SEQUENTIALLY. Returns only the NEW matches (the reducer appends)."""
    with logfire.span("node: search_budgets"):
        tools = AgentTools(deps.retriever, search_k=deps.search_k)
        components = state.get("components") or []
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        for component in components:
            query = f"{component['name']} ({component['category']})"
            try:
                found = await tools.search_budgets({"query": query, "filters": None})
            except Exception as exc:  # noqa: BLE001 - soft-fail one component, keep the rest of the run.
                log.warning("graph_node_search_budgets_error", component=component["name"], error=str(exc)[:200])
                errors.append(f"search_budgets failed for {component['name']!r}: {type(exc).__name__}")
                continue
            for item in found["items"]:
                if item["estimated_hours"] is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item["budget_id"],
                        "amount": float(item["estimated_hours"]),
                        "distance": float(item["distance"] or 0.0),
                    }
                )
        log.info("graph_node_search_budgets", components=len(components), matches=len(matches), errors=len(errors))
        update: dict[str, Any] = {"budget_matches": matches}
        if errors:
            update["errors"] = errors
        return update


def _references_for(component: str, matches: list[BudgetMatch]) -> list[float]:
    return [m["amount"] for m in matches if m["component"] == component]


async def generate_estimate(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:  # noqa: ARG001 - uniform node signature
    """Components + their references -> estimate in hours (median + contingency, deterministic)."""
    with logfire.span("node: generate_estimate"):
        components = state.get("components") or []
        matches = state.get("budget_matches") or []
        costed = calculate_estimate(
            {"components": [{"name": c["name"], "reference_amounts": _references_for(c["name"], matches)} for c in components]}
        )
        categories = {c["name"]: c["category"] for c in components}
        estimate = {
            "components": [{**row, "category": categories[row["name"]]} for row in costed["components"]],
            "total_hours": costed["total_hours"],
            "contingency_factor": costed["contingency_factor"],
            "summary": costed["summary"],
        }
        log.info("graph_node_generate_estimate", components=len(components), total_hours=estimate["total_hours"])
        return {"estimate": estimate}


async def validate_and_consolidate(state: EstimationState, deps: GraphDeps) -> dict[str, Any]:  # noqa: ARG001
    """Guardrails over the estimate: ``status`` is ``validated`` when clean, ``needs_review`` otherwise (issues -> ``errors``)."""
    with logfire.span("node: validate_and_consolidate"):
        estimate = state.get("estimate") or {}
        matches = state.get("budget_matches") or []
        verdict = validate_estimate(
            {
                "components": [
                    {
                        "name": row["name"],
                        "estimated_hours": row["estimated_hours"],
                        "reference_amounts": _references_for(row["name"], matches),
                    }
                    for row in estimate.get("components") or []
                ],
                "total_hours": estimate.get("total_hours") or 0.0,
            }
        )
        status = "validated" if verdict["ok"] else "needs_review"
        log.info("graph_node_validate", status=status, issues=len(verdict["issues"]))
        update: dict[str, Any] = {"status": status}
        if verdict["issues"]:
            update["errors"] = list(verdict["issues"])
        return update
