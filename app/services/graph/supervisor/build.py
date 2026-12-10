"""Wire and compile the supervisor graph (session 14 pre-work).

A STAR, not a line with more boxes::

            START
              |
              v
       +-> supervisor --Command(goto)--+--> requirements_extractor --+
       |                               +--> budget_searcher ---------+
       |                               +--> estimate_generator ------+
       +------ static return edges ----+--> coherence_validator -----+
                                       +--> human_review_gate --> END

* Dynamic edges: ``supervisor -> {4 agents, gate}``. They are not in the graph definition: ``Command(goto=...)`` draws them at
  runtime, so ``add_node(..., destinations=...)`` declares them (keeps compile-time validation and the drawn graph honest).
* Static edges: ``START -> supervisor``, the four ``agent -> supervisor`` returns and ``gate -> END``.
* Session 14 live: with ``deps.persistence_enabled`` the gate's exit edge goes to the sandboxed ``persistence_agent`` instead
  (``gate -> persistence_agent -> END``). It is a terminal leg after the human decision, so the write can never precede it and
  it is not a destination of the supervisor. ``verify_tool_grants`` runs first: an inconsistent grant table fails the build.
  Competition needs no wiring here: it runs inside ``estimate_generator``.

The agents are wrapped with the S13 robustness (``resilience.py``): a timeout per attempt, a retry policy for transient
failures and ``needs_review_handler`` once retries run out (an error + ``status = "needs_review"``; the return edge still
fires, so the run ends at the gate with its partial artifacts). The supervisor and the gate use none of it: the supervisor
already degrades to the fallback ladder and ``interrupt()`` is control flow, not a failure. A checkpointer is required for the
gate to resume. Nodes get their collaborators through ``SupervisorDeps`` bound here.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.services.graph.resilience import needs_review_handler, retry_policy
from app.services.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    estimate_generator,
    persistence_agent,
    requirements_extractor,
)
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.gate import human_review_gate
from app.services.graph.supervisor.sandbox import verify_tool_grants
from app.services.graph.supervisor.state import SupervisorState
from app.services.graph.supervisor.supervisor import GATE_NODE, supervisor

PERSISTENCE_NODE = "persistence_agent"

NodeFn = Callable[[Any, SupervisorDeps], Awaitable[Any]]

AGENT_NODES: dict[str, NodeFn] = {
    "requirements_extractor": requirements_extractor,
    "budget_searcher": budget_searcher,
    "estimate_generator": estimate_generator,
    "coherence_validator": coherence_validator,
}

# One supervisor round-trip is two supersteps (supervisor, agent); the budget-forced finish and the gate add a few more.
_RECURSION_HEADROOM = 10


def supervisor_recursion_limit(max_steps: int) -> int:
    """LangGraph ``recursion_limit`` that never trips before ``SUPERVISOR_MAX_STEPS`` does (the default of 25 could)."""
    return 2 * max_steps + _RECURSION_HEADROOM


def _bind(fn: NodeFn, deps: SupervisorDeps) -> Callable[[Any], Awaitable[Any]]:
    async def node(state: SupervisorState) -> Any:
        return await fn(state, deps)

    node.__name__ = fn.__name__
    return node


def build_supervisor_graph(deps: SupervisorDeps, checkpointer: Any | None = None) -> Any:
    """Build and compile the graph. ``checkpointer`` persists state per ``thread_id`` (required to resume the gate)."""
    verify_tool_grants()  # fail the build, not a runtime call, on an inconsistent grant table
    if deps.persistence_enabled and deps.store is None:
        raise ValueError("SUPERVISOR_PERSISTENCE_ENABLED needs an EstimateStore in SupervisorDeps.store")
    builder = StateGraph(SupervisorState)
    guarded = {"retry_policy": retry_policy(deps), "timeout": deps.node_timeout_seconds, "error_handler": needs_review_handler}

    builder.add_node("supervisor", _bind(supervisor, deps), destinations=(*AGENT_NODES, GATE_NODE))
    for name, fn in AGENT_NODES.items():
        builder.add_node(name, _bind(fn, deps), **guarded)
    builder.add_node(GATE_NODE, _bind(human_review_gate, deps))

    builder.add_edge(START, "supervisor")
    for name in AGENT_NODES:
        builder.add_edge(name, "supervisor")
    if deps.persistence_enabled:
        # No retry policy on purpose: an irreversible write is never silently re-attempted by the runtime (the store is also
        # write-once, so a replay could not duplicate it anyway).
        builder.add_node(PERSISTENCE_NODE, _bind(persistence_agent, deps))
        builder.add_edge(GATE_NODE, PERSISTENCE_NODE)
        builder.add_edge(PERSISTENCE_NODE, END)
    else:
        builder.add_edge(GATE_NODE, END)
    return builder.compile(checkpointer=checkpointer)
