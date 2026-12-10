"""Session 14 live over HTTP: the competition and persistence fields of the response, and the deps wiring of the flags."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import dependencies
from app.main import app
from tests.supervisor_fakes import TRANSCRIPT, FakeTools, ScriptedProvider, make_deps, make_graph, make_store

URL = "/api/v1/estimate/supervisor"
BODY = {"transcript": TRANSCRIPT, "estimation_id": "live-1"}
SPREAD = {"Orders backend": [50, 200, 400], "Mobile app": [50, 200, 400]}


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(dependencies.settings, "supervisor_endpoint_enabled", True)
    yield
    app.state.supervisor_graph = None
    app.state.graph = None


def test_flags_off_the_new_fields_are_empty(enabled: None) -> None:
    app.state.supervisor_graph = make_graph()
    body = TestClient(app).post(URL, json=BODY).json()
    assert body["state"] == "completed" and body["proposals"] == [] and body["divergence"] is None
    assert body["competition"] is None and body["persistence"] is None


def test_a_competition_run_pauses_and_exposes_the_range_and_the_divergence(enabled: None) -> None:
    app.state.supervisor_graph = make_graph(make_deps(ScriptedProvider(), FakeTools(SPREAD), competition_enabled=True))
    body = TestClient(app).post(URL, json=BODY).json()
    assert body["state"] == "paused" and body["status"] == "awaiting_human_review"
    assert body["pending_review"]["divergence"]["level"] == "high"
    assert [p["stance"] for p in body["proposals"]] == ["conservative", "aggressive"]
    assert body["competition"]["low"] == body["estimate"]["range"]["low"] < body["competition"]["high"]
    assert body["competition"]["open_questions"] and body["divergence"]["ratio"] > 0.9


def test_persistence_over_http_pauses_then_writes_once_on_approve(enabled: None) -> None:
    store = make_store()
    app.state.supervisor_graph = make_graph(make_deps(persistence_enabled=True, store=store))
    client = TestClient(app)
    paused = client.post(URL, json=BODY).json()
    assert paused["state"] == "paused" and paused["pending_review"]["persist_requested"] is True and paused["persistence"] is None
    done = client.post(f"{URL}/live-1/resume", json={"decision": "approve"}).json()
    assert done["state"] == "completed" and done["persistence"]["ok"] is True and len(store) == 1
    assert client.post(f"{URL}/live-1/resume", json={"decision": "approve"}).status_code == 409 and len(store) == 1


def test_a_rejected_persistence_run_reports_the_refusal(enabled: None) -> None:
    store = make_store()
    app.state.supervisor_graph = make_graph(make_deps(persistence_enabled=True, store=store))
    client = TestClient(app)
    client.post(URL, json=BODY)
    done = client.post(f"{URL}/live-1/resume", json={"decision": "reject"}).json()
    assert done["status"] == "rejected" and done["persistence"]["error"] == "awaiting_human_approval" and len(store) == 0


def test_get_supervisor_deps_carries_the_flags_and_a_shared_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dependencies, "get_rag_retriever", lambda: object())
    monkeypatch.setattr(dependencies, "get_llm_provider", lambda settings: object())
    off = dependencies.get_supervisor_deps()
    assert off is not None and not off.competition_enabled and not off.persistence_enabled and off.store is None
    monkeypatch.setattr(dependencies.settings, "supervisor_competition_enabled", True)
    monkeypatch.setattr(dependencies.settings, "supervisor_persistence_enabled", True)
    monkeypatch.setattr(dependencies.settings, "supervisor_divergence_penalty", 0.25)
    on: Any = dependencies.get_supervisor_deps()
    assert on.competition_enabled and on.persistence_enabled and on.divergence_penalty == 0.25
    assert on.store is dependencies.get_estimate_store() is dependencies.get_supervisor_deps().store  # one store per process
