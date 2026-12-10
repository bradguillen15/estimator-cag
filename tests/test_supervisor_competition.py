"""Competition (session 14 live): pure priors and divergence, the parallel subgraph, the range, the penalty and the gate."""

import asyncio
from typing import Any

import pytest
from langgraph.types import Command

from app.config import Settings
from app.exceptions import LLMProviderError
from app.services.graph.supervisor.agents import apply_divergence_penalty
from app.services.graph.supervisor.competition import (
    AGGRESSIVE,
    CONSERVATIVE,
    build_competition_subgraph,
    compute_divergence,
    percentile,
    price_stance,
    run_competition,
)
from app.services.agent.tools import CONTINGENCY_FACTOR
from tests.supervisor_fakes import FakeTools, ScriptedProvider, config, make_deps, make_graph, start

SPREAD_REFS = {"Orders backend": [50, 200, 400], "Mobile app": [50, 200, 400]}  # fully grounded, wildly scattered
COMPONENTS: Any = [{"name": "Orders backend", "category": "backend"}, {"name": "Mobile app", "category": "mobile"}]


def _matches(hours: dict[str, list[int]]) -> Any:
    return [{"component": n, "amount": float(h), "chunk_id": i, "reference_budget_id": f"B{i}"} for n, hs in hours.items() for i, h in enumerate(hs)]


def test_priors_straddle_the_baseline() -> None:
    assert AGGRESSIVE.percentile < 0.5 < CONSERVATIVE.percentile
    assert AGGRESSIVE.contingency < CONTINGENCY_FACTOR < CONSERVATIVE.contingency


def test_percentile_interpolates_and_handles_one_value() -> None:
    assert percentile([100.0], 0.75) == 100.0
    assert percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.25) == pytest.approx(17.5)
    assert percentile([40.0, 10.0], 0.0) == 10.0 and percentile([40.0, 10.0], 1.0) == 40.0


def test_price_stance_is_deterministic_and_flags_unbudgeted_components() -> None:
    matches = _matches({"Orders backend": [100, 200, 300]})
    conservative = price_stance(CONSERVATIVE, COMPONENTS, matches)
    aggressive = price_stance(AGGRESSIVE, COMPONENTS, matches)
    assert conservative == price_stance(CONSERVATIVE, COMPONENTS, matches)
    assert conservative["components"][0]["estimated_hours"] == round(250 * 1.30, 1)
    assert aggressive["components"][0]["estimated_hours"] == round(150 * 1.05, 1)
    assert conservative["components"][1] == {"name": "Mobile app", "estimated_hours": 0.0, "reference_count": 0, "unbudgeted": True}
    assert conservative["total_hours"] > aggressive["total_hours"]


def test_divergence_is_pure_arithmetic() -> None:
    d = compute_divergence([{"total_hours": 100}, {"total_hours": 300}])
    assert (d["low"], d["high"], d["spread"], d["ratio"], d["level"]) == (100.0, 300.0, 200.0, 1.0, "high")
    assert compute_divergence([{"total_hours": 100}, {"total_hours": 110}])["level"] == "low"
    assert compute_divergence([{"total_hours": 100}, {"total_hours": 140}])["level"] == "medium"
    assert compute_divergence([])["ratio"] == 0.0
    single = compute_divergence([{"total_hours": 80}])
    assert single["low"] == single["high"] == 80.0 and single["ratio"] == 0.0
    assert compute_divergence([{"total_hours": 0}, {"total_hours": 0}])["ratio"] == 0.0


def test_penalty_is_proportional_clamped_and_inert_without_divergence() -> None:
    assert apply_divergence_penalty(0.9, None, 0.4) == 0.9
    assert apply_divergence_penalty(0.9, {"ratio": 0.0}, 0.4) == 0.9
    assert apply_divergence_penalty(0.9, {"ratio": 0.5}, 0.4) == 0.7
    assert apply_divergence_penalty(0.9, {"ratio": 3.0}, 0.4) == 0.5  # the ratio is capped at 1
    assert apply_divergence_penalty(0.2, {"ratio": 1.0}, 0.4) == 0.0  # never negative


def test_the_subgraph_runs_both_stances_and_the_range_is_not_an_average() -> None:
    provider = ScriptedProvider()
    result = asyncio.run(run_competition(COMPONENTS, _matches(SPREAD_REFS), make_deps(provider)))
    assert [p["stance"] for p in result["proposals"]] == ["conservative", "aggressive"]
    low, high = (min(p["total_hours"] for p in result["proposals"]), max(p["total_hours"] for p in result["proposals"]))
    synthesis = result["synthesis"]
    assert (synthesis["low"], synthesis["high"]) == (low, high)
    assert synthesis["low"] != (low + high) / 2 != synthesis["high"]
    assert synthesis["assumptions"] == ["Scope stays closed"] and synthesis["open_questions"] and synthesis["narrative"] == "ok"
    assert provider.count("SynthesisNarrative") == 1  # the only LLM call of the competition
    assert {"conservative_estimator", "aggressive_estimator", "synthesizer"} <= set(build_competition_subgraph(make_deps()).get_graph().nodes)


def test_a_synthesizer_failure_keeps_the_range_and_drops_only_the_narrative() -> None:
    provider = ScriptedProvider(synthesis_error=LLMProviderError("down"))
    result = asyncio.run(run_competition(COMPONENTS, _matches(SPREAD_REFS), make_deps(provider)))
    synthesis = result["synthesis"]
    assert synthesis["narrative"] == "unavailable" and synthesis["assumptions"] == [] and synthesis["open_questions"] == []
    assert synthesis["high"] > synthesis["low"] > 0 and result["divergence"]["ratio"] > 0.9


def _run(deps_kw: dict[str, Any], hours: dict[str, list[int]] | None = None, **provider_kw: Any) -> Any:
    deps = make_deps(ScriptedProvider(**provider_kw), FakeTools(hours or SPREAD_REFS), **deps_kw)
    graph = make_graph(deps)
    return graph, asyncio.run(start(graph))


def test_flag_off_is_the_pre_work_behaviour_and_makes_no_competition_call() -> None:
    graph, snapshot = _run({})
    values = snapshot.values
    assert snapshot.next == () and values["status"] == "validated" and values["confidence"] == 0.9
    assert not values.get("proposals") and not values.get("divergence") and "range" not in values["estimate"]


def test_competition_adds_a_range_and_keeps_the_point_estimate_unchanged() -> None:
    _, off = _run({})
    _, on = _run({"competition_enabled": True})
    estimate, baseline = on.values["estimate"], off.values["estimate"]
    assert estimate["total_hours"] == baseline["total_hours"] and estimate["components"] == baseline["components"]
    assert estimate["range"]["low"] < estimate["total_hours"] < estimate["range"]["high"]
    assert estimate["assumptions"] and estimate["open_questions"]
    assert on.values["divergence"]["ratio"] > 0.9 and len(on.values["proposals"]) == 2
    rows = [r["action"] for r in on.values["agent_contributions"] if r["agent"] == "estimate_generator"]
    assert {"competition_conservative", "competition_aggressive", "competition_synthesis"} <= set(rows)


def test_a_wide_divergence_alone_trips_the_gate_and_the_penalty_knob_moves_it() -> None:
    graph, paused = _run({"competition_enabled": True})
    assert paused.next == ("human_review_gate",)  # fully grounded, no guardrail issue: only the divergence lowers confidence
    assert paused.values["confidence"] == pytest.approx(0.9 - 0.4 * min(paused.values["divergence"]["ratio"], 1.0), abs=0.001)
    assert any("below the" in r for r in paused.interrupts[0].value["reasons"])
    assert paused.interrupts[0].value["divergence"]["level"] == "high"
    asyncio.run(graph.ainvoke(Command(resume={"decision": "approve"}), config()))
    assert asyncio.run(graph.aget_state(config())).values["status"] == "validated"
    _, relaxed = _run({"competition_enabled": True, "divergence_penalty": 0.1})
    assert relaxed.next == () and relaxed.values["confidence"] > 0.8  # a smaller penalty keeps the same run unattended


def test_tight_references_do_not_trip_the_gate() -> None:
    _, snapshot = _run({"competition_enabled": True}, {"Orders backend": [100, 100, 100], "Mobile app": [200, 200]})
    assert snapshot.values["divergence"]["level"] in {"medium", "low"}
    assert snapshot.next == () and snapshot.values["confidence"] > 0.6


def test_a_synthesizer_outage_does_not_fail_the_run() -> None:
    _, snapshot = _run({"competition_enabled": True}, synthesis_error=LLMProviderError("down"))
    assert snapshot.values["estimate"]["range"]["high"] > snapshot.values["estimate"]["range"]["low"]
    assert snapshot.values["estimate"]["assumptions"] == [] and snapshot.values["synthesis"]["narrative"] == "unavailable"
    assert not snapshot.values.get("errors")


def test_settings_defaults() -> None:
    fields = Settings.model_fields
    assert fields["supervisor_competition_enabled"].default is False
    assert fields["supervisor_divergence_penalty"].default == 0.4
    assert fields["supervisor_persistence_enabled"].default is False
