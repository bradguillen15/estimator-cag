"""The real supervisor graph on an in-memory saver with fakes: routing order, audit trail, pause/resume, failures."""

import asyncio
from typing import Any

from langgraph.types import Command

from app.exceptions import LLMProviderError
from app.persistence.checkpointer import saver_conninfo  # noqa: F401 - keeps the module import-safe next to the graph tests
from app.services.graph.supervisor.state import privilege_violations
from tests.supervisor_fakes import FakeTools, ScriptedProvider, config, make_deps, make_graph, start


def _routed(values: dict[str, Any]) -> list[str]:
    return [row["next_agent"] for row in values["routing_history"]]


def test_happy_path_follows_the_models_order_and_completes_without_pausing() -> None:
    provider, tools = ScriptedProvider(), FakeTools()
    snapshot = asyncio.run(start(make_graph(make_deps(provider, tools))))
    values = snapshot.values

    assert snapshot.next == ()
    assert _routed(values) == ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
    assert [row["source"] for row in values["routing_history"]] == ["llm"] * 5
    assert [row["step"] for row in values["routing_history"]] == [0, 1, 2, 3, 4] and values["supervisor_steps"] == 5
    # hours end to end, from the deterministic tool: median(100,110,120)*1.15 + 200*1.15
    assert values["estimate"]["total_hours"] == 356.5
    assert [c["estimated_hours"] for c in values["estimate"]["components"]] == [126.5, 230.0]
    assert values["requirements"] == ["Order management backend", "Customer mobile app"]  # blank dropped
    assert [c["name"] for c in values["components"]] == ["Orders backend", "Mobile app"]
    assert len(values["budget_matches"]) == 4
    assert values["status"] == "validated" and values["confidence"] == 0.9 and values["needs_human_review"] is False
    # tool usage follows the privilege table; the extractor used none
    assert tools.names() == ["search_budgets", "search_budgets", "calculate_estimate", "validate_estimate"]
    assert provider.count("RequirementsExtraction") == 1 and provider.count("ComponentClassification") == 1
    assert {c[2] for c in provider.calls if c[0] != "SupervisorDecision"} == {"openai/extraction"}


def test_the_audit_trail_has_one_row_per_action_and_no_violations() -> None:
    values = asyncio.run(start(make_graph())).values
    rows = values["agent_contributions"]
    assert [(r["agent"], r["action"]) for r in rows] == [
        ("requirements_extractor", "extract_requirements"),
        ("requirements_extractor", "classify_components"),
        ("budget_searcher", "tool:search_budgets"),
        ("budget_searcher", "tool:search_budgets"),
        ("estimate_generator", "tool:calculate_estimate"),
        ("coherence_validator", "tool:validate_estimate"),
    ]
    assert [r["step"] for r in rows] == [0, 0, 1, 1, 2, 3]  # the step of the routing row that dispatched them
    assert all(r["outcome"] == "ok" for r in rows) and privilege_violations(values) == []


def test_a_model_that_proposes_nonsense_is_corrected_and_the_run_still_completes() -> None:
    provider = ScriptedProvider(route=["coherence_validator", "budget_searcher", "estimate_generator", "coherence_validator", "finish"])
    values = asyncio.run(start(make_graph(make_deps(provider)))).values
    assert _routed(values)[:2] == ["requirements_extractor", "budget_searcher"]
    assert [r["source"] for r in values["routing_history"]][:2] == ["fallback", "llm"]
    assert values["status"] == "validated"


def test_a_completely_broken_router_still_terminates_through_the_ladder() -> None:
    provider = ScriptedProvider(router_error=LLMProviderError("down"))
    values = asyncio.run(start(make_graph(make_deps(provider)))).values
    assert _routed(values) == ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
    assert {r["source"] for r in values["routing_history"]} == {"fallback"} and values["status"] == "validated"


def test_the_step_budget_ends_a_model_that_never_finishes() -> None:
    provider = ScriptedProvider(route=["requirements_extractor"] * 50)
    graph = make_graph(make_deps(provider, max_steps=3))
    values = asyncio.run(start(graph)).values
    # every repeat is overridden by the ladder; at step 3 the budget forces the finish
    assert len(values["routing_history"]) == 4 and values["routing_history"][-1]["source"] == "limit"
    assert values["supervisor_steps"] == 4 and values["status"] == "needs_review"  # never validated: honest, not "validated"


def test_no_precedent_still_produces_an_ungrounded_estimate_and_pauses() -> None:
    tools = FakeTools({})  # the search finds nothing for any component
    snapshot = asyncio.run(start(make_graph(make_deps(tools=tools))))
    assert snapshot.next == ("human_review_gate",)
    values = snapshot.values
    assert _routed(values) == ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
    assert values["estimate"]["total_hours"] == 0.0 and all(c["unbudgeted"] for c in values["estimate"]["components"])
    assert values["grounded_components"] == 0 and values["confidence"] == 0.0
    reasons = snapshot.tasks[0].interrupts[0].value["reasons"]
    assert len(reasons) == 2 and any("0/2" in r for r in reasons)


def test_pause_and_resume_do_not_duplicate_audit_or_routing_rows() -> None:
    graph = make_graph(make_deps(tools=FakeTools({"Orders backend": [100], "Mobile app": []})))

    async def scenario() -> tuple[Any, Any]:
        paused = await start(graph)
        await graph.ainvoke(Command(resume={"decision": "approve", "note": "ok"}), config())
        return paused, await graph.aget_state(config())

    paused, done = asyncio.run(scenario())
    before, after = paused.values, done.values
    assert paused.next == ("human_review_gate",) and done.next == ()
    assert after["routing_history"] == before["routing_history"]  # nothing re-appended on resume
    new_rows = after["agent_contributions"][len(before["agent_contributions"]) :]
    assert after["agent_contributions"][: len(before["agent_contributions"])] == before["agent_contributions"]
    assert [(r["agent"], r["action"]) for r in new_rows] == [("human", "review_decision")]
    assert new_rows[0]["step"] == 4 and "ok" in new_rows[0]["summary"]
    assert after["status"] == "validated" and after["human_decision"]["decision"] == "approve"


def test_a_failing_agent_degrades_to_needs_review_and_the_run_finishes() -> None:
    provider = ScriptedProvider(extraction_failures=99)
    snapshot = asyncio.run(start(make_graph(make_deps(provider))))
    values = snapshot.values
    assert snapshot.next == ()
    assert provider.count("RequirementsExtraction") == 3  # retried (max attempts) before giving up
    assert values["status"] == "needs_review" and values["errors"] == ["requirements_extractor failed: LLMProviderError: extraction down"]
    # nothing legal after the failed extractor (no components): the ladder finishes through the gate
    assert _routed(values) == ["requirements_extractor", "finish"] and not values.get("estimate")


def test_a_transient_failure_is_retried_and_leaves_one_clean_trail() -> None:
    provider = ScriptedProvider(extraction_failures=1)
    values = asyncio.run(start(make_graph(make_deps(provider)))).values
    assert provider.count("RequirementsExtraction") == 2 and values["status"] == "validated" and not values.get("errors")


def test_a_failing_search_is_soft_for_the_other_components() -> None:
    tools = FakeTools(failing={"search_budgets"})
    values = asyncio.run(start(make_graph(make_deps(tools=tools)))).values
    assert [r["outcome"] for r in values["agent_contributions"] if r["agent"] == "budget_searcher"] == ["error", "error"]
    assert len([e for e in values["errors"] if "budget search failed" in e]) == 2
    assert values["estimate"]["total_hours"] == 0.0  # still estimated, flagged ungrounded


def test_repeated_component_names_get_a_number_so_each_keeps_its_references() -> None:
    provider = ScriptedProvider(components=[("API", "backend"), ("api ", "integration"), ("API (2)", "backend")])
    tools = FakeTools({"API": [100], "api (3)": [40], "API (2)": [60]})
    values = asyncio.run(start(make_graph(make_deps(provider, tools)))).values
    assert [c["name"] for c in values["components"]] == ["API", "api (3)", "API (2)"]
    assert [c["reference_amounts"] for c in values["estimate"]["components"]] == [[100], [40], [60]]
