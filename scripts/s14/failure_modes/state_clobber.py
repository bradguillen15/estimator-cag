"""Failure mode 2: an accumulator channel without a reducer loses writes.

SYMPTOM: two nodes run in the same superstep (a fan-out) and both append to the audit trail. Without a reducer LangGraph refuses
the concurrent write with ``InvalidUpdateError``; re-entered one after the other (a resumed ``interrupt()``, a retry) a plain
channel is last-write-wins and a row silently disappears.

CAUSE: the channel was declared as a plain ``list``. A channel without a reducer has no rule for combining two writes.

FIX: annotate it, ``Annotated[list[dict], operator.add]``. The app goes one step further (``state.py``): its accumulators use KEYED
reducers, because ``interrupt()`` re-executes the node on resume and a plain concat would duplicate rows.

Both graphs fan ``a`` and ``b`` out from START into the same channel; only the annotation differs. The competition subgraph
(``services/graph/supervisor/competition.py``) relies on the fixed form for its two parallel estimators.
"""

import operator
from typing import Annotated, Any

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


class PlainState(TypedDict, total=False):
    contributions: list[dict[str, str]]  # BROKEN: no reducer


class AccumulatingState(TypedDict, total=False):
    contributions: Annotated[list[dict[str, str]], operator.add]  # FIXED: how two writes combine


def _node_a(_state: dict[str, Any]) -> dict[str, Any]:
    return {"contributions": [{"agent": "a", "action": "did work"}]}


def _node_b(_state: dict[str, Any]) -> dict[str, Any]:
    return {"contributions": [{"agent": "b", "action": "did work"}]}


def build_clobber_graph(state_cls: type) -> Any:
    builder = StateGraph(state_cls)
    builder.add_node("a", _node_a)
    builder.add_node("b", _node_b)
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    builder.add_edge("a", END)
    builder.add_edge("b", END)
    return builder.compile()


def main() -> None:
    try:
        build_clobber_graph(PlainState).invoke({"contributions": []})
        print("PlainState: no error (unexpected)")
    except Exception as exc:  # noqa: BLE001 - the point is to show the error
        print(f"PlainState: {type(exc).__name__}: {str(exc).splitlines()[0]}")
    result = build_clobber_graph(AccumulatingState).invoke({"contributions": []})
    print("AccumulatingState:", sorted(row["agent"] for row in result["contributions"]))


if __name__ == "__main__":
    main()
