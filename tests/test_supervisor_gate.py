"""The review gate: each trigger on its own, the thresholds, the three decisions and the fall-through."""

import asyncio
from typing import Any

import pytest
from langgraph.types import Command

from app.services.graph.supervisor.gate import apply_decision, human_review_gate, review_reasons
from tests.supervisor_fakes import FakeTools, config, make_deps, make_graph, start

KW = {"confidence_threshold": 0.6, "min_grounded_ratio": 0.5}
THREE = [{"name": n, "category": "backend"} for n in "ABC"]


def test_no_reasons_when_everything_is_fine() -> None:
    assert review_reasons({"confidence": 0.9, "out_of_range": False, "components": THREE, "grounded_components": 3}, **KW) == []
    assert review_reasons({}, **KW) == []  # facts never written: not evaluated, not a trigger


def test_low_confidence_trigger_and_its_threshold() -> None:
    assert len(review_reasons({"confidence": 0.59}, **KW)) == 1
    assert review_reasons({"confidence": 0.6}, **KW) == []  # strictly below
    assert review_reasons({"confidence": 0.59}, confidence_threshold=0.5, min_grounded_ratio=0.5) == []


def test_out_of_range_trigger() -> None:
    reasons = review_reasons({"confidence": 0.9, "out_of_range": True}, **KW)
    assert len(reasons) == 1 and "plausible range" in reasons[0]


def test_no_precedent_trigger_and_its_ratio() -> None:
    state = {"confidence": 0.9, "components": THREE, "grounded_components": 1}
    reasons = review_reasons(state, **KW)
    assert len(reasons) == 1 and "1/3" in reasons[0]
    assert review_reasons({**state, "grounded_components": 2}, **KW) == []  # 0.67 >= 0.5
    assert review_reasons({**state, "grounded_components": 0}, **KW)[0].startswith("only 0/3")
    assert review_reasons(state, confidence_threshold=0.6, min_grounded_ratio=0.3) == []


def test_triggers_add_up() -> None:
    state = {"confidence": 0.1, "out_of_range": True, "components": THREE, "grounded_components": 0}
    assert len(review_reasons(state, **KW)) == 3


def test_decisions() -> None:
    estimate = {"components": [{"name": "A", "estimated_hours": 10.0}, {"name": "B", "estimated_hours": 20.0}], "total_hours": 30.0}
    state: Any = {"estimate": estimate}
    assert apply_decision(state, {"decision": "approve"}) == (estimate, "validated")
    assert apply_decision(state, {}) == (estimate, "validated")  # missing verb defaults to approve
    assert apply_decision(state, {"decision": "reject", "estimate_overrides": {"total_hours": 1}}) == (estimate, "rejected")
    adjusted, status = apply_decision(
        state, {"decision": "adjust", "estimate_overrides": {"components": [{"name": "A", "estimated_hours": 50.0}, {"name": "B", "estimated_hours": 5.5}]}}
    )
    assert status == "validated" and adjusted["total_hours"] == 55.5
    assert apply_decision(state, {"decision": "adjust", "estimate_overrides": {"summary": "x"}})[0]["total_hours"] == 30.0
    assert apply_decision(state, {"decision": "shrug"})[1] == "needs_review"  # unknown verbs never approve


def test_the_node_falls_through_without_pausing_and_never_reports_an_unvalidated_run_as_validated() -> None:
    deps = make_deps()
    done = asyncio.run(human_review_gate({"confidence": 0.9, "status": "validated"}, deps))  # type: ignore[arg-type]
    assert done == {"needs_human_review": False, "review_reasons": []}
    unvalidated = asyncio.run(human_review_gate({}, deps))  # type: ignore[arg-type]
    assert unvalidated["status"] == "needs_review"


def _paused_graph() -> Any:
    # Orders backend grounded, Mobile app without precedent: confidence 0.9*0.5-0.1 = 0.35 < 0.6.
    return make_graph(make_deps(tools=FakeTools({"Orders backend": [100], "Mobile app": []})))


def test_pause_payload_and_resume_paths() -> None:
    async def scenario(decision: dict[str, Any]) -> tuple[Any, Any]:
        graph = _paused_graph()
        paused = await start(graph)
        await graph.ainvoke(Command(resume=decision), config())
        return paused, await graph.aget_state(config())

    paused, approved = asyncio.run(scenario({"decision": "approve", "note": "fine by me"}))
    assert paused.next == ("human_review_gate",)
    payload = paused.tasks[0].interrupts[0].value
    assert payload["gate"] == "low_confidence_review" and payload["threshold"] == 0.6 and payload["reasons"]
    assert payload["estimate"]["total_hours"] == 115.0 and payload["routing_history"]
    assert approved.values["status"] == "validated" and approved.values["human_decision"]["note"] == "fine by me"

    _, rejected = asyncio.run(scenario({"decision": "reject"}))
    assert rejected.values["status"] == "rejected" and rejected.values["estimate"]["total_hours"] == 115.0

    _, adjusted = asyncio.run(
        scenario({"decision": "adjust", "estimate_overrides": {"components": [{"name": "Orders backend", "estimated_hours": 90.0}]}})
    )
    assert adjusted.values["status"] == "validated" and adjusted.values["estimate"]["total_hours"] == 90.0


def test_a_gate_that_does_not_trigger_completes_the_run() -> None:
    graph = make_graph()
    snapshot = asyncio.run(start(graph))
    assert snapshot.next == () and snapshot.values["status"] == "validated" and snapshot.values["needs_human_review"] is False


def test_an_adjusted_estimate_drops_what_described_the_old_one() -> None:
    state: Any = {
        "estimate": {
            "components": [{"name": "A", "estimated_hours": 100.0}],
            "total_hours": 100.0,
            "summary": "total=100h",
            "range": {"low": 80, "high": 130},
        }
    }
    overrides = {"components": [{"name": "A", "estimated_hours": 40.0}], "range": {"low": 80, "high": 130}, "summary": "total=100h"}
    adjusted, _ = apply_decision(state, {"decision": "adjust", "estimate_overrides": overrides})
    assert adjusted["total_hours"] == 40.0 and "range" not in adjusted and "40.0h" in adjusted["summary"]
