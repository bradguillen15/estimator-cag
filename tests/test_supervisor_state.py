"""The supervisor state's keyed reducers: idempotent under re-execution, ordered, and the derived violations view."""

from app.services.graph.supervisor.state import (
    SupervisorState,
    merge_budget_matches,
    merge_contributions,
    merge_routing,
    privilege_violations,
)


def _row(step: int, agent: str = "budget_searcher", digest: str | None = "aaa", **extra: object) -> dict[str, object]:
    return {"step": step, "agent": agent, "action": "tool:search_budgets", "args_digest": digest, **extra}


def test_contributions_replay_is_idempotent() -> None:
    first = [_row(1, digest="a"), _row(1, digest="b")]
    assert merge_contributions(first, first) == first
    assert merge_contributions(merge_contributions([], first), first) == first


def test_same_step_same_tool_different_args_are_two_rows() -> None:
    merged = merge_contributions([_row(1, digest="a")], [_row(1, digest="b")])
    assert [r["args_digest"] for r in merged] == ["a", "b"]


def test_contributions_keep_first_seen_order_and_merge_a_repeated_key_in_place() -> None:
    merged = merge_contributions([_row(1, outcome="ok"), _row(2)], [_row(1, outcome="error")])
    assert [r["step"] for r in merged] == [1, 2]
    assert merged[0]["outcome"] == "error"


def test_routing_is_keyed_by_step() -> None:
    existing = [{"step": 0, "next_agent": "a"}, {"step": 1, "next_agent": "b"}]
    merged = merge_routing(existing, [{"step": 1, "next_agent": "b", "reason": "again"}, {"step": 2, "next_agent": "c"}])
    assert [r["step"] for r in merged] == [0, 1, 2] and merged[1]["reason"] == "again"


def test_budget_matches_are_keyed_so_a_rerun_replaces_instead_of_duplicating() -> None:
    match = {"component": "A", "chunk_id": 1, "reference_budget_id": "B-1", "amount": 10.0, "distance": 0.1}
    other = {**match, "chunk_id": 2}
    assert merge_budget_matches([match], [match, other]) == [match, other]
    assert merge_budget_matches(None, None) == []


def test_privilege_violations_is_a_view_over_the_trail() -> None:
    state = {"agent_contributions": [_row(0, outcome="ok"), _row(1, outcome="denied"), _row(2, outcome="error")]}
    assert [r["step"] for r in privilege_violations(state)] == [1]
    assert privilege_violations({}) == []


def test_state_declares_the_reducers_langgraph_folds_in() -> None:
    hints = SupervisorState.__annotations__
    for field in ("routing_history", "agent_contributions", "budget_matches", "errors", "requirements", "components", "supervisor_steps"):
        assert field in hints
