"""Retry, timeout and fallback of the graph's LLM / retrieval nodes (tiny intervals injected through ``GraphDeps``)."""

import asyncio
from typing import Any

from langgraph.types import Command

from app.exceptions import LLMProviderError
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


async def _resume(graph: Any, decision: dict[str, Any]) -> Any:
    await graph.ainvoke(Command(resume=decision), config())
    return await graph.aget_state(config())


def test_a_flaky_classifier_is_retried_and_the_run_proceeds() -> None:
    provider = FakeStructuredProvider(failures={"ComplexityClassification": 2})
    snapshot = asyncio.run(start(make_graph(make_deps(provider))))
    assert provider.count("ComplexityClassification") == 3  # two failures + the success (max 3 attempts)
    assert snapshot.next == ("human_gate_structure",) and not snapshot.values.get("errors")


def test_a_persistent_classifier_failure_ends_needs_review_with_an_error() -> None:
    provider = FakeStructuredProvider(failures={"ComplexityClassification": 99})
    structure = FakeStructureAgent()
    snapshot = asyncio.run(start(make_graph(make_deps(provider, structure))))
    assert provider.count("ComplexityClassification") == 3  # retried before giving up
    assert snapshot.next == () and snapshot.values["status"] == "needs_review"
    assert snapshot.values["errors"] == ["classifier_agent failed: LLMProviderError: upstream down"]
    assert structure.calls == []


def test_a_non_transient_error_is_not_retried_but_still_falls_back() -> None:
    provider = FakeStructuredProvider(failures={"ComplexityClassification": 99}, error=ValueError("bug"))
    snapshot = asyncio.run(start(make_graph(make_deps(provider))))
    assert provider.count("ComplexityClassification") == 1
    assert snapshot.values["status"] == "needs_review"
    assert snapshot.values["errors"] == ["classifier_agent failed: ValueError"]  # no message of a non-domain error is stored


def test_a_persistent_structure_failure_falls_back() -> None:
    structure = FakeStructureAgent(error=LLMProviderError("structure down"))
    snapshot = asyncio.run(start(make_graph(make_deps(structure=structure))))
    assert len(structure.calls) == 3
    assert snapshot.next == () and snapshot.values["status"] == "needs_review"
    assert "structure_agent failed: LLMProviderError: structure down" in snapshot.values["errors"]


def test_a_flaky_hours_branch_is_retried() -> None:
    estimator = FakeHoursEstimator(failures={"Login": 2})
    graph = make_graph(make_deps(estimator=estimator))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    snapshot = asyncio.run(scenario())
    assert estimator.calls.count("Login") == 3
    assert snapshot.next == ("human_gate_analysis",) and not snapshot.values.get("errors")
    login = next(t for m in snapshot.values["estimate"]["modules"] for t in m["tasks"] if t["name"] == "Login")
    assert login["estimated_hours"] == 44


def test_a_dead_hours_branch_degrades_only_that_task() -> None:
    estimator, recovery = FakeHoursEstimator(always_fail={"Login"}), FakeRecoveryAgent()
    graph = make_graph(make_deps(estimator=estimator, recovery=recovery))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    snapshot = asyncio.run(scenario())
    assert estimator.calls.count("Login") == 3 and estimator.calls.count("App") == 1  # retried, siblings unaffected
    assert snapshot.next == ("human_gate_analysis",)  # the run still reaches the human
    assert any("estimate_task_hours failed" in e and "Login" in e for e in snapshot.values["errors"])
    assert sorted(t.task for t in recovery.batches[0]) == ["Ghost", "Login"]  # the dead task is flagged for recovery
    gate_errors = snapshot.tasks[0].interrupts[0].value["errors"]
    assert gate_errors == snapshot.values["errors"]  # the human sees them at gate 2


def test_a_persistent_recovery_failure_falls_back_with_the_estimate_unbuilt() -> None:
    class DeadRecovery:
        calls = 0

        async def run(self, flagged: Any) -> Any:
            DeadRecovery.calls += 1
            raise LLMProviderError("gpt-5 down")

    graph = make_graph(make_deps(recovery=DeadRecovery()))  # type: ignore[arg-type]

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    snapshot = asyncio.run(scenario())
    assert DeadRecovery.calls == 3 and snapshot.next == () and snapshot.values["status"] == "needs_review"
    assert snapshot.values["errors"] == ["recover_and_handover failed: LLMProviderError: gpt-5 down"]


def test_a_failing_analysis_falls_back() -> None:
    provider = FakeStructuredProvider(failures={"ReliabilityReport": 99})
    graph = make_graph(make_deps(provider))

    async def scenario() -> Any:
        await start(graph)
        return await _resume(graph, {"approved": True})

    snapshot = asyncio.run(scenario())
    assert provider.count("ReliabilityReport") == 3 and snapshot.next == ()
    assert snapshot.values["status"] == "needs_review" and snapshot.values["estimate"]  # the estimate built so far is kept


def test_a_failing_proposal_keeps_the_validated_status() -> None:
    provider = FakeStructuredProvider(failures={"CommercialProposal": 99})
    graph = make_graph(make_deps(provider))

    async def scenario() -> Any:
        await start(graph)
        await _resume(graph, {"approved": True})
        return await _resume(graph, {"validated": True, "want_proposal": True})

    snapshot = asyncio.run(scenario())
    assert provider.count("CommercialProposal") == 3 and snapshot.next == ()
    assert snapshot.values["status"] == "validated" and not snapshot.values.get("proposal")
    assert snapshot.values["errors"] == ["proposal_agent failed: LLMProviderError: upstream down"]


def test_a_node_timeout_is_retried_then_falls_back() -> None:
    provider = FakeStructuredProvider(sleep=0.3)  # the sync call blocks its worker thread; the node attempt is cut at 0.05s
    snapshot = asyncio.run(start(make_graph(make_deps(provider, node_timeout_seconds=0.05, retry_max_attempts=2))))
    assert provider.count("ComplexityClassification") == 2  # the timeout counted as a transient failure: retried once
    assert snapshot.next == () and snapshot.values["status"] == "needs_review"
    assert "classifier_agent failed: NodeTimeoutError" in snapshot.values["errors"][0]
