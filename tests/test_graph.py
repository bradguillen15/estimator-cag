"""Multi-agent estimation graph on an in-memory saver with fake collaborators (no LLM, no embeddings, no Postgres)."""

import asyncio
from typing import Any

from langgraph.types import Command, Send

from app.persistence.checkpointer import saver_conninfo
from app.services.agent.schemas import AgentTaskDerivation, AgentTaskHoursRun, AgentTaskRef, AgentTrace, DeriveTaskHoursNeighbor
from app.services.graph.agents.proposal import build_proposal
from app.services.graph.build import fan_out_hours, route_after_gate2
from tests.graph_fakes import (
    FakeHoursEstimator,
    FakeRecoveryAgent,
    FakeStructuredProvider,
    FakeStructureAgent,
    config,
    make_deps,
    make_graph,
    start,
)


def _interrupt_payload(snapshot: Any) -> dict[str, Any]:
    return snapshot.tasks[0].interrupts[0].value


async def _resume(graph: Any, decision: dict[str, Any], thread: str = "t1") -> Any:
    await graph.ainvoke(Command(resume=decision), config(thread))
    return await graph.aget_state(config(thread))


def test_pauses_at_gate_one_with_the_structure_and_nothing_billed_after() -> None:
    provider, structure, estimator = FakeStructuredProvider(), FakeStructureAgent(), FakeHoursEstimator()
    graph = make_graph(make_deps(provider, structure, estimator=estimator))
    snapshot = asyncio.run(start(graph))

    assert snapshot.next == ("human_gate_structure",)
    payload = _interrupt_payload(snapshot)
    assert payload["gate"] == "structure_review" and payload["complexity"] == "high"
    assert [m["name"] for m in payload["structure"]["modules"]] == ["Auth", "Mobile"]
    # classifier on its model; the structure agent gets the reformulated brief and the effort mapped from the complexity
    assert provider.calls[0][0] == "ComplexityClassification" and provider.calls[0][2] == "openai/classifier"
    assert structure.calls == [("Backend with login and a mobile app.", "high")]
    assert estimator.calls == []


def test_resume_fans_out_one_branch_per_task_and_recovers_the_flagged_one_once() -> None:
    estimator, recovery = FakeHoursEstimator(), FakeRecoveryAgent()
    graph = make_graph(make_deps(estimator=estimator, recovery=recovery))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    snapshot = asyncio.run(scenario())

    assert sorted(estimator.calls) == ["App", "Ghost", "Login"]  # one branch per approved task
    assert len(recovery.batches) == 1 and [t.task for t in recovery.batches[0]] == ["Ghost"]  # only the unmatched one, once
    assert recovery.batches[0][0].description == "Mystery"
    assert snapshot.next == ("human_gate_analysis",)
    payload = _interrupt_payload(snapshot)
    assert payload["gate"] == "final_review"
    tasks = {t["name"]: t for m in payload["estimate"]["modules"] for t in m["tasks"]}
    assert tasks["Ghost"]["estimated_hours"] == 60 and tasks["Ghost"]["has_match"] is True  # recovered over the baseline
    assert payload["estimate"]["total_engineer_hours"] == 134.0 and payload["estimate"]["total_engineer_days"] == 17
    assert payload["estimate"]["confidence"] == "high"
    assert len(snapshot.values["task_hours"]) == 3  # the keyed reducer: no duplicates
    # the report's ratio is the deterministic one, whatever the model echoed
    assert payload["analysis_report"]["grounded_task_ratio"] == 1.0


def test_no_recovery_when_nothing_is_flagged() -> None:
    recovery = FakeRecoveryAgent()
    graph = make_graph(make_deps(recovery=recovery))
    edited = [{"name": "Auth", "tasks": [{"name": "Login", "description": "JWT"}]}, {"name": "Mobile", "tasks": [{"name": "App"}]}]

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True, "modules": edited})

    snapshot = asyncio.run(scenario())
    assert recovery.batches == []  # zero agent cost on the happy path
    assert snapshot.values["estimate"]["total_engineer_hours"] == 74.0


def test_human_edited_tree_replaces_the_proposed_one() -> None:
    estimator = FakeHoursEstimator()
    graph = make_graph(make_deps(estimator=estimator))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"modules": [{"name": "Auth", "tasks": [{"name": "Login"}]}]})  # approved defaults to true

    snapshot = asyncio.run(scenario())
    assert estimator.calls == ["Login"]
    assert [m["name"] for m in snapshot.values["approved_modules"]] == ["Auth"]


def test_rejecting_the_structure_ends_the_run_as_rejected() -> None:
    estimator = FakeHoursEstimator()
    graph = make_graph(make_deps(estimator=estimator))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": False})

    snapshot = asyncio.run(scenario())
    assert snapshot.next == () and snapshot.values["status"] == "rejected"
    assert estimator.calls == [] and not snapshot.values.get("estimate")


def test_no_approved_tasks_goes_straight_to_the_join() -> None:
    graph = make_graph()

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True, "modules": [{"name": "Empty", "tasks": []}]})

    snapshot = asyncio.run(scenario())
    assert snapshot.next == ("human_gate_analysis",)
    assert snapshot.values["estimate"]["confidence"] == "low" and snapshot.values["estimate"]["grounded_task_ratio"] == 0.0


def _through_gate_one(graph: Any) -> Any:
    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    return asyncio.run(scenario())


def test_gate_two_overrides_recompute_totals_and_validate() -> None:
    provider = FakeStructuredProvider()
    graph = make_graph(make_deps(provider))
    _through_gate_one(graph)
    overrides = {
        "modules": [
            {"name": "Auth", "tasks": [{"name": "Login", "estimated_hours": 80}, {"name": "Ghost", "estimated_hours": 8}]},
        ]
    }
    snapshot = asyncio.run(_resume(graph, {"validated": True, "estimate_overrides": overrides}))
    assert snapshot.next == () and snapshot.values["status"] == "validated"
    estimate = snapshot.values["estimate"]
    assert estimate["total_engineer_hours"] == 88.0 and estimate["total_engineer_days"] == 11  # recomputed from the human hours
    assert provider.count("CommercialProposal") == 0 and not snapshot.values.get("proposal")  # not requested


def test_gate_two_not_validated_is_needs_review() -> None:
    graph = make_graph()
    _through_gate_one(graph)
    snapshot = asyncio.run(_resume(graph, {"validated": False}))
    assert snapshot.next == () and snapshot.values["status"] == "needs_review"


def test_proposal_only_when_requested_and_enabled() -> None:
    provider = FakeStructuredProvider()
    graph = make_graph(make_deps(provider))
    _through_gate_one(graph)
    snapshot = asyncio.run(_resume(graph, {"validated": True, "want_proposal": True}))
    assert snapshot.values["proposal"] == "# Proposal" and snapshot.values["status"] == "validated"
    assert [c[2] for c in provider.calls if c[0] == "CommercialProposal"] == ["openai/proposal"]

    off_provider = FakeStructuredProvider()
    off = make_graph(make_deps(off_provider, proposal_enabled=False))
    _through_gate_one(off)
    snapshot = asyncio.run(_resume(off, {"validated": True, "want_proposal": True}))
    assert off_provider.count("CommercialProposal") == 0 and not snapshot.values.get("proposal")


def test_route_units() -> None:
    state: Any = {"approved_modules": [{"name": "A", "tasks": [{"name": "t1", "description": "d"}, {"name": ""}, {"name": "t2"}]}]}
    sends = fan_out_hours(state)
    assert [(s.node, s.arg) for s in sends if isinstance(s, Send)] == [
        ("estimate_task_hours", {"module": "A", "task": "t1", "description": "d"}),
        ("estimate_task_hours", {"module": "A", "task": "t2", "description": None}),
    ]
    assert fan_out_hours({"approved_modules": []}) == "recover_and_handover"
    assert fan_out_hours({**state, "status": "rejected"}) == "__end__"
    assert route_after_gate2({"gate2_decision": {"want_proposal": True}}) == "proposal_agent"
    assert route_after_gate2({"gate2_decision": {"want_proposal": True}}, proposal_enabled=False) == "__end__"
    assert route_after_gate2({"gate2_decision": {}}) == "__end__"
    assert route_after_gate2({}) == "__end__"


def test_saver_conninfo_adds_a_connect_timeout() -> None:
    dsn = saver_conninfo("postgresql+psycopg://u:p@h:5432/db")
    assert dsn.startswith("postgresql://") and "connect_timeout=5" in dsn
    assert saver_conninfo("postgresql://u:p@h/db?connect_timeout=2").count("connect_timeout") == 1


def test_recovered_hours_whose_analogs_disagree_keep_a_range() -> None:
    class Disagreeing(FakeRecoveryAgent):
        async def run(self, flagged: list[AgentTaskRef]) -> AgentTaskHoursRun:
            neighbors = [
                DeriveTaskHoursNeighbor(estimated_hours=hours, distance=0.2, source_id=hours, budget_id="B") for hours in (40, 90)
            ]
            derivation = AgentTaskDerivation(
                module="Auth", task="Ghost", estimated_hours=65, reliability=0.5, dispersion=0.4, has_match=True, neighbors=neighbors
            )
            return AgentTaskHoursRun(derivations=[derivation], trace=AgentTrace(), iterations=1)

    snapshot = _through_gate_one(make_graph(make_deps(recovery=Disagreeing(), contradiction_threshold=0.3)))
    ghost = next(t for m in snapshot.values["estimate"]["modules"] for t in m["tasks"] if t["name"] == "Ghost")
    assert (ghost["hours_range"]["low"], ghost["hours_range"]["high"]) == (40, 90)


def test_the_proposal_days_are_the_ones_of_the_estimate() -> None:
    provider = FakeStructuredProvider()  # its proposal carries no days
    proposal = asyncio.run(build_proposal(provider, "m", {"modules": [], "total_engineer_days": 17}, None))
    assert proposal.total_engineer_days == 17
