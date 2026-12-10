"""The three failure-mode reproductions of scripts/s14/failure_modes/: each test pins the broken AND the fixed behaviour."""

import asyncio
import importlib.util
import operator
import sys
from pathlib import Path
from types import ModuleType

import pytest
from langgraph.errors import InvalidUpdateError

from app.services.graph.supervisor.state import merge_contributions
from app.services.graph.supervisor.supervisor import is_legal

FM_DIR = Path(__file__).resolve().parents[1] / "scripts" / "s14" / "failure_modes"
PINGPONG = ["requirements_extractor", "budget_searcher"]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"s14_fm_{name}", FM_DIR / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # LangGraph resolves the state TypedDict hints through the module
    spec.loader.exec_module(module)
    return module


# 1. routing that never converges ----------------------------------------------------------------------------------------------
def test_without_the_legality_guard_the_router_ping_pongs_until_the_budget_cuts_it() -> None:
    history = _load("routing_no_converge").run_router(PINGPONG, guard=False)
    assert history[-1]["source"] == "limit"
    assert [row["next_agent"] for row in history].count("requirements_extractor") > 1


def test_with_the_guard_it_converges_on_its_own_and_no_agent_runs_twice() -> None:
    history = _load("routing_no_converge").run_router(PINGPONG, guard=True)
    dispatched = [row["next_agent"] for row in history if row["next_agent"] != "finish"]
    assert history[-1]["source"] != "limit" and history[-1]["next_agent"] == "finish"
    assert dispatched == PINGPONG


def test_the_app_router_applies_the_same_rule() -> None:
    state = {"transcript": "x", "components": [{"name": "A", "category": "b"}], "routing_history": [{"step": 0, "next_agent": "requirements_extractor"}]}
    assert not is_legal("requirements_extractor", state)  # type: ignore[arg-type]  # already ran: never legal again
    assert is_legal("budget_searcher", state)  # type: ignore[arg-type]


# 2. an accumulator channel without a reducer ------------------------------------------------------------------------------------
def test_a_plain_channel_rejects_two_parallel_writes() -> None:
    module = _load("state_clobber")
    with pytest.raises(InvalidUpdateError):
        module.build_clobber_graph(module.PlainState).invoke({"contributions": []})


def test_a_reducer_keeps_both_writes() -> None:
    module = _load("state_clobber")
    result = module.build_clobber_graph(module.AccumulatingState).invoke({"contributions": []})
    assert sorted(row["agent"] for row in result["contributions"]) == ["a", "b"]


def test_the_apps_keyed_reducer_also_survives_a_re_execution_that_operator_add_would_duplicate() -> None:
    row = {"step": 1, "agent": "budget_searcher", "action": "tool:search_budgets", "args_digest": "abc"}
    assert len(operator.add([row], [row])) == 2  # a resumed node re-emits its rows: plain concat doubles them
    assert merge_contributions([row], [row]) == [row]


# 3. interrupt() resumed on another thread ---------------------------------------------------------------------------------------
def test_a_mismatched_thread_id_leaves_the_original_run_paused() -> None:
    module = _load("interrupt_no_resume")
    report = asyncio.run(module.start_and_resume(module.build_gate_graph(), "est-1", start_thread="thread-A", resume_thread="thread-B"))
    assert report == {"start_paused": True, "start_done": False, "start_decision": None}


def test_the_same_thread_id_resumes_the_same_run() -> None:
    module = _load("interrupt_no_resume")
    report = asyncio.run(
        module.start_and_resume(module.build_gate_graph(), "est-1", start_thread="s14:est-1", resume_thread="s14:est-1", decision="approve")
    )
    assert report == {"start_paused": False, "start_done": True, "start_decision": "approve"}
