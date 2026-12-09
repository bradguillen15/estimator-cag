"""Least privilege: the allowlist table, guarded dispatch (denied never executes), strict mode, digests and the audit rows."""

import asyncio

import pytest

from app.services.graph.supervisor.privilege import (
    AGENT_PRIVILEGES,
    PrivilegeViolation,
    allowed_tools,
    args_digest,
    guarded_dispatch,
    record_model_action,
)
from tests.supervisor_fakes import FakeTools, make_deps


def test_privilege_table() -> None:
    assert AGENT_PRIVILEGES == {
        "supervisor": frozenset(),
        "requirements_extractor": frozenset(),
        "budget_searcher": frozenset({"search_budgets"}),
        "estimate_generator": frozenset({"calculate_estimate"}),
        "coherence_validator": frozenset({"validate_estimate"}),
    }
    assert allowed_tools("ghost_agent") == frozenset()


def test_allowed_call_dispatches_and_is_audited() -> None:
    tools = FakeTools({"Orders": [10]})
    deps = make_deps(tools=tools)
    result, row = asyncio.run(
        guarded_dispatch(deps, "budget_searcher", "search_budgets", {"query": "Orders", "filters": None}, step=2, estimation_id="e1")
    )
    assert result["count"] == 1 and tools.names() == ["search_budgets"]
    assert row["outcome"] == "ok" and row["agent"] == "budget_searcher" and row["tool"] == "search_budgets"
    assert row["step"] == 2 and row["action"] == "tool:search_budgets" and row["args_digest"] and row["duration_ms"] >= 0


def test_a_denied_call_never_dispatches_and_is_recorded(capsys: pytest.CaptureFixture[str]) -> None:
    tools = FakeTools()
    deps = make_deps(tools=tools)
    result, row = asyncio.run(guarded_dispatch(deps, "requirements_extractor", "search_budgets", {"query": "x"}, step=0))
    assert tools.calls == []  # never reached the dispatcher
    assert result["error"] == "privilege_denied"
    assert row["outcome"] == "denied" and row["tool"] == "search_budgets"
    assert "NO tools" in row["summary"]
    out = capsys.readouterr().out
    assert "agent_privilege_denied" in out and "error" in out.lower()


def test_each_agent_is_denied_the_tools_of_the_others() -> None:
    tools = FakeTools()
    deps = make_deps(tools=tools)
    for agent, tool in [
        ("budget_searcher", "calculate_estimate"),
        ("estimate_generator", "validate_estimate"),
        ("coherence_validator", "search_budgets"),
        ("supervisor", "search_budgets"),
        ("unknown", "validate_estimate"),
    ]:
        _, row = asyncio.run(guarded_dispatch(deps, agent, tool, {}, step=0))
        assert row["outcome"] == "denied"
    assert tools.calls == []


def test_strict_mode_raises_and_still_never_dispatches() -> None:
    tools = FakeTools()
    deps = make_deps(tools=tools, privilege_strict=True)
    with pytest.raises(PrivilegeViolation) as raised:
        asyncio.run(guarded_dispatch(deps, "budget_searcher", "validate_estimate", {}, step=0))
    assert raised.value.agent == "budget_searcher" and raised.value.tool == "validate_estimate"
    assert tools.calls == []


def test_digest_is_stable_across_key_order_and_sensitive_to_content() -> None:
    assert args_digest({"a": 1, "b": [1, 2]}) == args_digest({"b": [1, 2], "a": 1})
    assert args_digest({"a": 1}) != args_digest({"a": 2})
    assert len(args_digest({})) == 12


def test_a_tool_error_is_an_error_outcome_not_a_crash() -> None:
    deps = make_deps(tools=FakeTools(failing={"search_budgets"}))
    result, row = asyncio.run(guarded_dispatch(deps, "budget_searcher", "search_budgets", {"query": "x"}, step=1))
    assert result["error"] and row["outcome"] == "error" and row["summary"]


def test_args_preview_is_truncated_in_the_log(capsys: pytest.CaptureFixture[str]) -> None:
    deps = make_deps(audit_args_preview_chars=10)
    asyncio.run(guarded_dispatch(deps, "budget_searcher", "search_budgets", {"query": "q" * 500}, step=0))
    assert "q" * 50 not in capsys.readouterr().out


def test_model_actions_are_audited_without_a_tool() -> None:
    row = record_model_action("requirements_extractor", "extract_requirements", step=0, summary="3 requirements", duration_ms=5)
    assert row["tool"] is None and row["outcome"] == "ok" and row["args_digest"] is None and row["summary"] == "3 requirements"
