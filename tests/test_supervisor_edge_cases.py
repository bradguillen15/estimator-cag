"""HITL edge cases (session 14 live): each transcript under data/transcripts/s14_edge_cases/ is built to trip ONE review trigger.

The collaborators are fakes (no LLM, no embeddings), so what the transcript says never reaches the model; the FACTS the fakes
return are what the real validator turns into the gate's reasons. The tests assert invariants of the run, not a path: which
reason fired, that the pause is checkpointed, that the budget held and that the human's answer resumes it.
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langgraph.types import Command

from app.services.graph.supervisor.supervisor import AGENT_ORDER
from tests.supervisor_fakes import FakeTools, ScriptedProvider, config, make_deps, make_graph, make_store

EDGE_DIR = Path(__file__).resolve().parents[1] / "data" / "transcripts" / "s14_edge_cases"
GROUNDED = {"Orders backend": [100, 120, 110], "Mobile app": [200]}


class InflatingTools(FakeTools):
    """A costing tool that overshoots: the estimate lands outside the range its references imply (the validator catches it)."""

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        result = await super().dispatch(name, raw_args)
        if name == "calculate_estimate":
            result = {**result, "components": [{**c, "estimated_hours": c["estimated_hours"] * 5} for c in result["components"]]}
            result["total_hours"] = round(sum(c["estimated_hours"] for c in result["components"]), 1)
        return result


# scenario -> (tools, the substring that MUST appear in a review reason, one that must NOT)
SCENARIOS = {
    "low_confidence": (lambda: FakeTools({"Orders backend": [100], "Mobile app": []}), "below the", "plausible range"),  # 1 of 2 grounded
    "no_precedent": (lambda: FakeTools({"Orders backend": [], "Mobile app": []}), "have any precedent", "plausible range"),
    "out_of_historical_range": (lambda: InflatingTools(GROUNDED), "outside the plausible range", "have any precedent"),
}


def _transcript(scenario: str) -> str:
    return (EDGE_DIR / f"{scenario}.txt").read_text(encoding="utf-8")


def _run(scenario: str, **deps_kw: Any) -> tuple[Any, Any]:
    tools = SCENARIOS[scenario][0]()
    graph = make_graph(make_deps(ScriptedProvider(), tools, **deps_kw))
    asyncio.run(graph.ainvoke({"transcript": _transcript(scenario), "estimation_id": scenario}, config(scenario)))
    return graph, asyncio.run(graph.aget_state(config(scenario)))


def test_the_three_transcripts_exist_and_are_real_meeting_notes() -> None:
    assert sorted(p.stem for p in EDGE_DIR.glob("*.txt")) == sorted(SCENARIOS)
    assert all(len(_transcript(name)) > 500 for name in SCENARIOS)  # also above the endpoint's 100-char minimum


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_each_scenario_pauses_for_its_own_reason(scenario: str) -> None:
    _, snapshot = _run(scenario)
    _, must, must_not = SCENARIOS[scenario]
    assert snapshot.next == ("human_review_gate",)
    payload = snapshot.interrupts[0].value
    assert payload["gate"] == "low_confidence_review"
    assert any(must in reason for reason in payload["reasons"])
    assert not any(must_not in reason for reason in payload["reasons"])


def test_no_precedent_also_drives_the_confidence_to_zero() -> None:
    _, snapshot = _run("no_precedent")
    assert snapshot.values["confidence"] == 0.0 and snapshot.values["grounded_components"] == 0
    assert snapshot.values["estimate"]["total_hours"] == 0.0  # never an invented number


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_invariants_whatever_the_path(scenario: str) -> None:
    _, snapshot = _run(scenario)
    dispatched = [row["next_agent"] for row in snapshot.values["routing_history"] if row["next_agent"] in AGENT_ORDER]
    positions = [AGENT_ORDER.index(name) for name in dispatched]
    assert positions == sorted(positions) and len(dispatched) == len(set(dispatched))  # ladder order, nobody twice
    assert snapshot.values["supervisor_steps"] <= 8
    assert snapshot.values["estimate"] is not None and snapshot.values["confidence"] is not None  # the pause is checkpointed


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_the_human_answer_resumes_the_checkpointed_run(scenario: str) -> None:
    graph, _ = _run(scenario)
    asyncio.run(graph.ainvoke(Command(resume={"decision": "approve", "note": "checked"}), config(scenario)))
    final = asyncio.run(graph.aget_state(config(scenario)))
    assert final.next == () and final.values["status"] == "validated" and final.values["human_decision"]["decision"] == "approve"


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_with_both_live_flags_on_the_same_reasons_fire_and_nothing_is_saved_before_the_decision(scenario: str) -> None:
    store = make_store()
    graph, snapshot = _run(scenario, competition_enabled=True, persistence_enabled=True, store=store)
    reasons = snapshot.interrupts[0].value["reasons"]
    assert any(SCENARIOS[scenario][1] in reason for reason in reasons) and any("irreversible" in reason for reason in reasons)
    assert len(store) == 0
    asyncio.run(graph.ainvoke(Command(resume={"decision": "reject"}), config(scenario)))
    assert len(store) == 0  # a rejected edge case is never persisted
