"""Failure mode 3: ``interrupt()`` pauses, but the resume never continues the paused run.

SYMPTOM: the graph pauses at the gate, the reviewer approves, the resume call returns 200, yet the original run is still
paused. A brand new run was created on another thread.

CAUSE: the ``thread_id`` differs between the first invoke and the resume. The checkpointer keys state by thread; a
``Command(resume=...)`` on another thread answers nothing.

FIX: derive the thread id the same way in both calls, from the estimation id: ``{"configurable": {"thread_id": f"s14:{id}"}}``,
exactly what ``routers/supervisor_estimations.py`` does (``_config``).

A one-node interrupting graph, so the mechanics are visible without the supervisor.
"""

import asyncio
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict


class GateState(TypedDict, total=False):
    estimation_id: str
    decision: str
    done: bool


def _gate(state: GateState) -> dict[str, Any]:
    answer = interrupt({"gate": "review", "estimation_id": state.get("estimation_id")})  # first; the resume re-executes the node
    return {"decision": (answer or {}).get("decision", "approve"), "done": True}


def build_gate_graph() -> Any:
    builder = StateGraph(GateState)
    builder.add_node("gate", _gate)
    builder.add_edge(START, "gate")
    builder.add_edge("gate", END)
    return builder.compile(checkpointer=InMemorySaver())


def _thread(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


async def start_and_resume(graph: Any, estimation_id: str, *, start_thread: str, resume_thread: str, decision: str = "approve") -> dict[str, Any]:
    """Start on ``start_thread``, resume on ``resume_thread``; the report says whether the ORIGINAL run moved."""
    await graph.ainvoke({"estimation_id": estimation_id}, _thread(start_thread))
    await graph.ainvoke(Command(resume={"decision": decision}), _thread(resume_thread))
    original = await graph.aget_state(_thread(start_thread))
    return {
        "start_paused": bool(original.next),  # True: the original run never moved
        "start_done": bool(original.values.get("done")),
        "start_decision": original.values.get("decision"),
    }


async def _main() -> None:
    print("broken (A then B):", await start_and_resume(build_gate_graph(), "est-1", start_thread="thread-A", resume_thread="thread-B"))
    print("fixed  (same id) :", await start_and_resume(build_gate_graph(), "est-1", start_thread="s14:est-1", resume_thread="s14:est-1"))


if __name__ == "__main__":
    asyncio.run(_main())
