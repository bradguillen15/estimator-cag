"""The supervisor node: legality, the fallback ladder, the model's choice, its overrides and the step budget."""

import asyncio
from typing import Any

from langgraph.types import Command

from app.exceptions import LLMProviderError
from app.services.graph.supervisor.supervisor import fallback_next, is_legal, supervisor
from tests.supervisor_fakes import ScriptedProvider, make_deps

COMPONENTS = [{"name": "Orders backend", "category": "backend"}]


def _state(**values: Any) -> dict[str, Any]:
    return {"transcript": "t" * 120, "estimation_id": "e1", **values}


def _ran(*agents: str) -> list[dict[str, Any]]:
    return [{"step": i, "next_agent": a} for i, a in enumerate(agents)]


def _route(state: dict[str, Any], provider: ScriptedProvider, **overrides: Any) -> Command[Any]:
    return asyncio.run(supervisor(state, make_deps(provider, **overrides)))  # type: ignore[arg-type]


def test_ladder_walks_the_dependencies_in_order() -> None:
    state = _state()
    assert fallback_next(state) == "requirements_extractor"
    state = _state(components=COMPONENTS, routing_history=_ran("requirements_extractor"))
    assert fallback_next(state) == "budget_searcher"
    state = {**state, "routing_history": _ran("requirements_extractor", "budget_searcher")}
    assert fallback_next(state) == "estimate_generator"
    state = {**state, "estimate": {"components": []}, "routing_history": _ran("requirements_extractor", "budget_searcher", "estimate_generator")}
    assert fallback_next(state) == "coherence_validator"
    state = {**state, "routing_history": _ran("requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator")}
    assert fallback_next(state) == "finish"


def test_legality_needs_inputs_and_forbids_a_second_visit() -> None:
    assert not is_legal("budget_searcher", _state())  # no components yet
    assert not is_legal("estimate_generator", _state(components=COMPONENTS))  # search not done
    assert not is_legal("coherence_validator", _state(components=COMPONENTS))  # no estimate
    assert not is_legal("requirements_extractor", _state(routing_history=_ran("requirements_extractor")))
    assert not is_legal("nobody", _state())
    assert is_legal("finish", _state())


def test_an_empty_search_does_not_loop() -> None:
    # The search ran and found nothing: budget_matches is empty, yet the searcher must not be offered again.
    state = _state(components=COMPONENTS, budget_matches=[], routing_history=_ran("requirements_extractor", "budget_searcher"))
    assert not is_legal("budget_searcher", state)
    assert is_legal("estimate_generator", state)  # an ungrounded estimate must still be produced
    assert fallback_next(state) == "estimate_generator"


def test_a_legal_model_choice_stands_and_is_recorded_as_llm() -> None:
    command = _route(_state(), ScriptedProvider(route=["requirements_extractor"]))
    assert command.goto == "requirements_extractor"
    row = command.update["routing_history"][0]
    assert row == {
        "step": 0,
        "next_agent": "requirements_extractor",
        "reason": "model picked requirements_extractor",
        "source": "llm",
        "decision_confidence": "high",
    }
    assert command.update["supervisor_steps"] == 1 and command.update["next_agent"] == "requirements_extractor"


def test_the_router_runs_on_its_model_and_reads_a_digest_not_the_transcript() -> None:
    provider = ScriptedProvider(route=["requirements_extractor"])
    _route(_state(transcript="SECRET-TRANSCRIPT-BODY " * 10), provider)
    schema, user_prompt, model = provider.calls[0]
    assert schema == "SupervisorDecision" and model == "openai/router"
    assert "SECRET-TRANSCRIPT-BODY" not in user_prompt and "transcript:" in user_prompt


def test_an_illegal_model_choice_is_overridden_by_the_ladder() -> None:
    command = _route(_state(), ScriptedProvider(route=["estimate_generator"]))  # nothing to estimate yet
    assert command.goto == "requirements_extractor"
    row = command.update["routing_history"][0]
    assert row["source"] == "fallback" and "estimate_generator" in row["reason"] and "overridden" in row["reason"]


def test_a_second_visit_to_an_agent_is_overridden() -> None:
    state = _state(components=COMPONENTS, routing_history=_ran("requirements_extractor"), supervisor_steps=1)
    command = _route(state, ScriptedProvider(route=["requirements_extractor"]))
    assert command.goto == "budget_searcher" and command.update["routing_history"][0]["source"] == "fallback"


def test_an_llm_failure_falls_back_to_the_ladder() -> None:
    command = _route(_state(), ScriptedProvider(router_error=LLMProviderError("down")))
    assert command.goto == "requirements_extractor"
    row = command.update["routing_history"][0]
    assert row["source"] == "fallback" and "LLMProviderError" in row["reason"] and row["decision_confidence"] is None


def test_finish_goes_to_the_review_gate() -> None:
    command = _route(_state(), ScriptedProvider(route=["finish"]))
    assert command.goto == "human_review_gate" and command.update["next_agent"] == "finish"


def test_the_step_budget_forces_a_finish_without_calling_the_model() -> None:
    provider = ScriptedProvider(route=["requirements_extractor"])
    command = _route(_state(supervisor_steps=3), provider, max_steps=3)
    assert command.goto == "human_review_gate"
    row = command.update["routing_history"][0]
    assert row["source"] == "limit" and row["step"] == 3 and "budget" in row["reason"]
    assert provider.calls == []
