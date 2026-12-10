"""Write sandbox (session 14 live): grants, the pure guard, the audit, the store and the persistence leg behind the gate."""

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
from langgraph.types import Command

from app.services.graph.supervisor import sandbox
from app.services.graph.supervisor.agents import persistence_agent
from app.services.graph.supervisor.build import build_supervisor_graph
from app.services.graph.supervisor.sandbox import (
    AGENT_TOOL_GRANTS,
    TOOL_RISK,
    ActionRequest,
    GrantVerificationError,
    ToolRisk,
    execute_guarded,
    guard_action,
    redact_args,
    verify_tool_grants,
)
from app.services.graph.supervisor.state import privilege_violations
from tests.supervisor_fakes import FakeTools, ScriptedProvider, config, make_deps, make_graph, make_store, start

ESTIMATE = {"components": [{"name": "A", "estimated_hours": 10.0}], "total_hours": 10.0}
APPROVED = {"estimation_id": "run-1", "human_decision": {"decision": "approve"}}


def _req(*, agent: str = "persistence_agent", tool: str = "save_estimate", run: str = "run-1", args: Any = None) -> ActionRequest:
    return ActionRequest(agent=agent, tool=tool, args=args if args is not None else {"estimation_id": run, "estimate": ESTIMATE}, estimation_id=run, step=3)


# --- layer 1: grants -------------------------------------------------------------------------------------------------------
def test_the_real_grant_table_verifies_and_only_the_persistence_agent_can_write() -> None:
    verify_tool_grants()
    writers = [agent for agent, tools in AGENT_TOOL_GRANTS.items() if any(TOOL_RISK[t] is not ToolRisk.READ for t in tools)]
    assert writers == ["persistence_agent"] and TOOL_RISK["save_estimate"] is ToolRisk.IRREVERSIBLE


def test_a_grant_without_a_declared_risk_or_an_implementation_fails_fast() -> None:
    with pytest.raises(GrantVerificationError, match="no declared ToolRisk"):
        verify_tool_grants({"rogue": frozenset({"delete_everything"})})
    with pytest.raises(GrantVerificationError, match="not an implemented tool"):
        verify_tool_grants(known_tools={"search_budgets"})


def test_building_the_graph_runs_the_grant_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "AGENT_TOOL_GRANTS", {"rogue": frozenset({"delete_everything"})})
    with pytest.raises(GrantVerificationError):
        make_graph()


def test_persistence_without_a_store_cannot_be_built() -> None:
    with pytest.raises(ValueError, match="EstimateStore"):
        build_supervisor_graph(make_deps(persistence_enabled=True))


# --- layer 2: guard_action --------------------------------------------------------------------------------------------------
def test_an_ungranted_agent_is_denied() -> None:
    decision = guard_action(_req(agent="budget_searcher"), APPROVED)
    assert not decision.allowed and "not granted" in decision.reason


def test_an_estimation_id_that_is_not_the_run_is_denied_both_on_the_action_and_inside_the_arguments() -> None:
    assert "does not match" in guard_action(_req(run="run-1"), {"estimation_id": "run-2"}).reason
    forged = _req(args={"estimation_id": "other-run", "estimate": ESTIMATE})
    assert not guard_action(forged, APPROVED).allowed
    missing = _req(args={"estimate": ESTIMATE})
    assert not guard_action(missing, APPROVED).allowed


def test_arguments_outside_the_allowlist_or_without_components_are_denied() -> None:
    assert "unexpected argument" in guard_action(_req(args={"estimation_id": "run-1", "estimate": ESTIMATE, "sql": "drop"}), APPROVED).reason
    assert not guard_action(_req(args={"estimation_id": "run-1", "estimate": {}}), APPROVED).allowed
    assert not guard_action(_req(args="not-an-object"), APPROVED).allowed


def test_an_irreversible_write_needs_a_recorded_human_approval() -> None:
    deferred = guard_action(_req(), {"estimation_id": "run-1"})
    assert deferred.allowed and deferred.requires_human_approval and deferred.risk is ToolRisk.IRREVERSIBLE
    for decision in ("reject", "shrug", None):
        assert guard_action(_req(), {"estimation_id": "run-1", "human_decision": {"decision": decision}}).requires_human_approval
    for decision in ("approve", "adjust"):
        cleared = guard_action(_req(), {"estimation_id": "run-1", "human_decision": {"decision": decision}})
        assert cleared.allowed and not cleared.requires_human_approval


def test_the_redaction_masks_free_text_and_never_echoes_the_payload() -> None:
    redacted = redact_args({"estimation_id": "x" * 100, "estimate": ESTIMATE, "note": "secret", "transcript": "t"})
    assert redacted["note"] == redacted["transcript"] == "<redacted>"
    assert redacted["estimate"] == "<object: 2 keys>" and redacted["estimation_id"].endswith("...") and redact_args("nope") == {}


# --- layer 3: audit --------------------------------------------------------------------------------------------------------
class _Recorder:
    """Stands in for the module logger: records every event whatever the configured log level is."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def _record(self, level: str) -> Any:
        return lambda event, **kw: self.events.append({"event": event, "level": level, **kw})

    def __getattr__(self, level: str) -> Any:
        return self._record(level)


def _exec(req: ActionRequest, state: dict[str, Any], store: Any = None) -> Any:
    recorder = _Recorder()
    with patch.object(sandbox, "log", recorder):
        result = asyncio.run(execute_guarded(req, state, store if store is not None else make_store()))
    return result, recorder.events


def test_a_denied_write_is_audited_with_a_digest_and_never_reaches_the_store() -> None:
    store = make_store()
    (envelope, row), logs = _exec(_req(agent="budget_searcher"), APPROVED, store)
    assert envelope["error"] == "denied" and row["outcome"] == "denied" and len(store) == 0
    (event,) = [e for e in logs if e["event"] == "agent_privilege_denied"]
    assert event["estimation_id"] == "run-1" and len(event["args_sha256"]) == 64 and "estimate" in event["args_preview"]
    assert "10.0" not in event["args_preview"]  # the payload itself is summarised, not echoed


def test_a_deferred_write_is_audited_and_not_executed() -> None:
    store = make_store()
    (envelope, row), logs = _exec(_req(), {"estimation_id": "run-1"}, store)
    assert envelope["error"] == "awaiting_human_approval" and row["outcome"] == "deferred" and len(store) == 0
    assert [e["event"] for e in logs] == ["agent_action_deferred"]


def test_an_approved_write_executes_once_and_is_audited() -> None:
    store = make_store()
    (envelope, row), logs = _exec(_req(), APPROVED, store)
    assert envelope["ok"] and envelope["created"] and row["outcome"] == "ok" and len(store) == 1
    assert [e["event"] for e in logs] == ["agent_action"] and logs[0]["outcome"] == "ok"
    assert asyncio.run(store.get("run-1")) == ESTIMATE


def test_the_store_is_write_once_and_idempotent() -> None:
    store = make_store()
    first = asyncio.run(store.save("run-1", ESTIMATE))
    again = asyncio.run(store.save("run-1", dict(ESTIMATE)))
    other = asyncio.run(store.save("run-1", {**ESTIMATE, "total_hours": 99.0}))
    assert first["created"] is True and again == {**again, "ok": True, "created": False}
    assert other["ok"] is False and other["error"] == "conflict" and len(store) == 1


def test_a_store_failure_is_an_audited_error_not_a_crash() -> None:
    class Broken:
        async def save(self, estimation_id: str, estimate: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("disk on fire")

        async def get(self, estimation_id: str) -> dict[str, Any] | None:
            return None

    (envelope, row), _ = _exec(_req(), APPROVED, Broken())
    assert envelope["ok"] is False and envelope["error"] == "RuntimeError" and row["outcome"] == "error"


# --- the persistence leg of the graph ---------------------------------------------------------------------------------------
UNGROUNDED = {"Orders backend": [100], "Mobile app": []}


def _persisting(hours: dict[str, list[int]] | None = None, **kw: Any) -> tuple[Any, Any]:
    store = make_store()
    deps = make_deps(ScriptedProvider(), FakeTools(hours), persistence_enabled=True, store=store, **kw)
    return make_graph(deps), store


def test_flag_off_has_no_persistence_node_and_no_write() -> None:
    graph = make_graph()
    assert "persistence_agent" not in graph.get_graph().nodes
    snapshot = asyncio.run(start(graph))
    assert snapshot.next == () and snapshot.values.get("saved") is None and not snapshot.values.get("persist_requested")


def test_with_persistence_the_gate_always_pauses_even_for_a_well_grounded_run() -> None:
    graph, store = _persisting()
    paused = asyncio.run(start(graph))
    assert paused.next == ("human_review_gate",) and len(store) == 0  # nothing is written before the decision
    value = paused.interrupts[0].value
    assert value["persist_requested"] is True and any("irreversible" in r for r in value["reasons"])
    assert paused.values["confidence"] == 0.9  # the pause is the write's authorization, not a confidence problem


def test_approve_writes_exactly_once_and_the_audit_shows_it() -> None:
    graph, store = _persisting()
    asyncio.run(start(graph))
    asyncio.run(graph.ainvoke(Command(resume={"decision": "approve", "note": "ok"}), config()))
    final = asyncio.run(graph.aget_state(config()))
    assert final.next == () and final.values["status"] == "validated"
    assert final.values["saved"]["ok"] is True and len(store) == 1
    assert asyncio.run(store.get("t1")) == final.values["estimate"]
    writes = [r for r in final.values["agent_contributions"] if r["agent"] == "persistence_agent"]
    assert [(w["tool"], w["outcome"]) for w in writes] == [("save_estimate", "ok")] and not privilege_violations(final.values)


def test_adjust_saves_the_reviewers_edit() -> None:
    graph, store = _persisting()
    asyncio.run(start(graph))
    edited = {"components": [{"name": "Orders backend", "estimated_hours": 50.0}, {"name": "Mobile app", "estimated_hours": 5.0}]}
    asyncio.run(graph.ainvoke(Command(resume={"decision": "adjust", "estimate_overrides": edited}), config()))
    assert asyncio.run(store.get("t1"))["total_hours"] == 55.0


def test_reject_never_saves_and_the_deferral_is_audited() -> None:
    graph, store = _persisting()
    asyncio.run(start(graph))
    asyncio.run(graph.ainvoke(Command(resume={"decision": "reject"}), config()))
    final = asyncio.run(graph.aget_state(config()))
    assert final.values["status"] == "rejected" and len(store) == 0
    assert final.values["saved"]["error"] == "awaiting_human_approval"
    assert [r["outcome"] for r in final.values["agent_contributions"] if r["agent"] == "persistence_agent"] == ["deferred"]


def test_a_second_resume_does_not_write_again() -> None:
    graph, store = _persisting()
    asyncio.run(start(graph))
    asyncio.run(graph.ainvoke(Command(resume={"decision": "approve"}), config()))
    try:
        asyncio.run(graph.ainvoke(Command(resume={"decision": "approve"}), config()))
    except Exception:  # noqa: BLE001 - nothing is pending; whether LangGraph raises or no-ops, the store must not change.
        pass
    assert len(store) == 1


def test_replaying_the_node_is_idempotent_and_a_conflicting_replay_is_refused() -> None:
    store = make_store()
    deps = make_deps(persistence_enabled=True, store=store)
    state: Any = {"estimation_id": "run-1", "supervisor_steps": 5, "estimate": ESTIMATE, "human_decision": {"decision": "approve"}}
    first = asyncio.run(persistence_agent(state, deps))
    replay = asyncio.run(persistence_agent(state, deps))
    assert first["saved"]["created"] is True and replay["saved"]["created"] is False and len(store) == 1
    changed = asyncio.run(persistence_agent({**state, "estimate": {**ESTIMATE, "total_hours": 99.0}}, deps))
    assert changed["saved"]["error"] == "conflict" and len(store) == 1


def test_a_run_that_was_never_reviewed_is_refused_not_saved() -> None:
    store = make_store()
    deps = make_deps(persistence_enabled=True, store=store)
    state: Any = {"estimation_id": "run-1", "supervisor_steps": 5, "estimate": ESTIMATE}  # no human_decision
    update = asyncio.run(persistence_agent(state, deps))
    assert update["saved"]["error"] == "awaiting_human_approval" and update["agent_contributions"][0]["outcome"] == "deferred" and len(store) == 0
    empty = asyncio.run(persistence_agent({**state, "estimate": {}, "human_decision": {"decision": "approve"}}, deps))
    assert empty["saved"]["error"] == "denied" and len(store) == 0  # nothing to save is refused, and audited as denied


def test_an_ungrounded_run_with_persistence_pauses_with_both_reasons() -> None:
    graph, _ = _persisting(UNGROUNDED)
    paused = asyncio.run(start(graph))
    reasons = paused.interrupts[0].value["reasons"]
    assert any("below the" in r for r in reasons) and any("irreversible" in r for r in reasons)
