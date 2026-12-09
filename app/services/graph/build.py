"""Wire and compile the multi-agent estimation graph.

    START -> classifier_agent ==Command==> structure_agent -> human_gate_structure (interrupt #1)
      -- fan_out_hours --> Send(estimate_task_hours) x N tasks | recover_and_handover (no tasks) | END (rejected)
      estimate_task_hours -> recover_and_handover (join) ==Command==> analysis_agent
      -> human_gate_analysis (interrupt #2) -- route_after_gate2 --> proposal_agent -> END | END

    any LLM / retrieval node, once its retries are exhausted -> fallback (status "needs_review") -> END

Two nodes route with ``Command(goto=..., update=...)`` (the agent handovers, so they declare ``destinations``); two call
``interrupt()`` (the human gates); the hours branch is a ``Send`` fan-out with the keyed ``merge_task_hours`` reducer. A
checkpointer is required for the gates to resume. Nodes get their collaborators through ``GraphDeps`` bound here.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.services.graph.agents.analysis import analysis_agent
from app.services.graph.agents.classifier import classifier_agent
from app.services.graph.agents.gates import human_gate_analysis, human_gate_structure
from app.services.graph.agents.hours import estimate_task_hours, recover_and_handover
from app.services.graph.agents.proposal import proposal_agent
from app.services.graph.agents.structure import structure_agent
from app.services.graph.deps import GraphDeps
from app.services.graph.resilience import (
    FALLBACK_NODE,
    degrade_task_handler,
    fallback,
    fallback_handler,
    keep_status_handler,
    retry_policy,
)
from app.services.graph.state import EstimationState

NodeFn = Callable[[Any, GraphDeps], Awaitable[Any]]


def fan_out_hours(state: EstimationState) -> list[Send] | str:
    """Conditional edge after gate 1: one ``Send`` per approved task (they run in parallel).

    A rejected structure ends the run; no approved tasks go straight to the join so the graph never stalls.
    """
    if state.get("status") == "rejected":
        return END
    sends = [
        Send("estimate_task_hours", {"module": m["name"], "task": t["name"], "description": t.get("description")})
        for m in state.get("approved_modules") or []
        for t in m.get("tasks") or []
        if t.get("name")
    ]
    return sends or "recover_and_handover"


def route_after_gate2(state: EstimationState, proposal_enabled: bool = True) -> str:
    """Conditional edge after gate 2: draft a proposal only when it is enabled AND the human asked for one."""
    wants = bool((state.get("gate2_decision") or {}).get("want_proposal"))
    return "proposal_agent" if proposal_enabled and wants else END


def _bind(fn: NodeFn, deps: GraphDeps) -> Callable[[Any], Awaitable[Any]]:
    async def node(state):  # type: ignore[no-untyped-def]  # un-annotated: the Send branch receives its raw argument
        return await fn(state, deps)

    node.__name__ = fn.__name__
    return node


def build_graph(deps: GraphDeps, checkpointer: Any | None = None) -> Any:
    """Build and compile the graph. ``checkpointer`` persists state per ``thread_id`` (required to resume the gates)."""
    builder = StateGraph(EstimationState)
    guarded = {"retry_policy": retry_policy(deps), "timeout": deps.node_timeout_seconds}

    builder.add_node(
        "classifier_agent", _bind(classifier_agent, deps), destinations=("structure_agent",), error_handler=fallback_handler, **guarded
    )
    builder.add_node("structure_agent", _bind(structure_agent, deps), error_handler=fallback_handler, **guarded)
    builder.add_node("human_gate_structure", _bind(human_gate_structure, deps))
    builder.add_node("estimate_task_hours", _bind(estimate_task_hours, deps), error_handler=degrade_task_handler, **guarded)
    builder.add_node(
        "recover_and_handover",
        _bind(recover_and_handover, deps),
        destinations=("analysis_agent",),
        error_handler=fallback_handler,
        **guarded,
    )
    builder.add_node("analysis_agent", _bind(analysis_agent, deps), error_handler=fallback_handler, **guarded)
    builder.add_node("human_gate_analysis", _bind(human_gate_analysis, deps))
    builder.add_node("proposal_agent", _bind(proposal_agent, deps), error_handler=keep_status_handler, **guarded)
    builder.add_node(FALLBACK_NODE, fallback)

    builder.add_edge(START, "classifier_agent")
    builder.add_edge("structure_agent", "human_gate_structure")
    builder.add_conditional_edges("human_gate_structure", fan_out_hours, ["estimate_task_hours", "recover_and_handover", END])
    builder.add_edge("estimate_task_hours", "recover_and_handover")
    builder.add_edge("analysis_agent", "human_gate_analysis")
    builder.add_conditional_edges(
        "human_gate_analysis",
        lambda state: route_after_gate2(state, deps.proposal_enabled),
        ["proposal_agent", END],
    )
    builder.add_edge("proposal_agent", END)
    builder.add_edge(FALLBACK_NODE, END)
    return builder.compile(checkpointer=checkpointer)
