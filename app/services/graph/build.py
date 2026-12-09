"""Wire and compile the estimation graph.

    START -> extract_requirements -> classify_components -> search_budgets -> generate_estimate
          -> validate_and_consolidate -> (conditional on status) -> END

The exit is a CONDITIONAL edge: ``route_on_status`` reads the ``status`` the validation node set. Both branches end at END
for now (retry / fallback / human review branches are built in the live session); the routing already makes the split
explicit. Nodes get their collaborators through ``GraphDeps`` bound here, so they never reach for globals.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.services.graph.nodes import (
    GraphDeps,
    classify_components,
    extract_requirements,
    generate_estimate,
    search_budgets,
    validate_and_consolidate,
)
from app.services.graph.state import EstimationState

NodeFn = Callable[[EstimationState, GraphDeps], Awaitable[dict[str, Any]]]


def route_on_status(state: EstimationState) -> str:
    """Conditional-edge router: branch on the validation ``status``."""
    return "needs_review" if state.get("status") == "needs_review" else "validated"


def _bind(fn: NodeFn, deps: GraphDeps) -> Callable[[EstimationState], Awaitable[dict[str, Any]]]:
    async def node(state: EstimationState) -> dict[str, Any]:
        return await fn(state, deps)

    node.__name__ = fn.__name__
    return node


def build_graph(deps: GraphDeps, checkpointer: Any | None = None) -> Any:
    """Build and compile the graph. ``checkpointer`` persists state per ``thread_id`` (``None``: runnable, not resumable)."""
    builder = StateGraph(EstimationState)
    for fn in (extract_requirements, classify_components, search_budgets, generate_estimate, validate_and_consolidate):
        builder.add_node(fn.__name__, _bind(fn, deps))

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    builder.add_edge("classify_components", "search_budgets")
    builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")
    builder.add_conditional_edges("validate_and_consolidate", route_on_status, {"validated": END, "needs_review": END})
    return builder.compile(checkpointer=checkpointer)
