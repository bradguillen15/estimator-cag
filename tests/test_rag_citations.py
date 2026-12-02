"""Citation verification (session 11): pure classification, service wiring, logging and the offline demo."""

import asyncio
import importlib.util
from pathlib import Path

import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.dependencies import get_rag_estimation_service
from app.main import app
from app.schemas.rag_estimation import RagEstimate
from app.services.rag import estimator as estimator_module
from app.services.rag.citations import verify_citations
from app.services.rag.estimator import RagEstimationService
from tests.test_rag_estimation import DESCRIPTION, FakeRetriever, FakeStructured, _hit


@pytest.fixture
def fresh_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app config caches loggers on first use, which would bypass ``capture_logs``: use an unbound one."""
    monkeypatch.setattr(estimator_module, "log", structlog.get_logger())


def _src(chunk_id: int) -> dict:
    return {"chunk_id": chunk_id, "document_id": 1, "evidence": f"quote {chunk_id}"}


def _line(component: str, *chunk_ids: int) -> dict:
    if not chunk_ids:
        return {"component": component, "hours": None, "rationale": "r", "grounded": False, "sources": []}
    return {"component": component, "hours": 10, "rationale": "r", "grounded": True, "sources": [_src(c) for c in chunk_ids]}


def _estimate(*lines: dict) -> RagEstimate:
    return RagEstimate.model_validate(
        {"summary": "s", "line_items": list(lines), "total_hours": 10, "confidence": "medium", "assumptions": [],
         "insufficient_context": False, "insufficient_reason": None}
    )


def test_classifies_grounded_dangling_and_insufficient() -> None:
    est = _estimate(_line("A", 1), _line("B", 2, 999), _line("C"), _line("D", 1, 2))
    report = verify_citations(est, [1, 2, 3])
    assert (report.total_lines, report.grounded, report.dangling, report.insufficient) == (4, 2, 1, 1)
    assert [(d.line_index, d.component, d.chunk_ids) for d in report.dangling_citations] == [(1, "B", [999])]


def test_regression_dangling_citation_is_flagged_even_when_other_sources_are_valid() -> None:
    report = verify_citations(_estimate(_line("A", 1, 404, 405)), [1])
    assert report.dangling == 1 and report.grounded == 0
    assert report.dangling_citations[0].chunk_ids == [404, 405]


def test_empty_estimate_reports_zeros() -> None:
    est = RagEstimate.model_validate(
        {"summary": "s", "line_items": [], "total_hours": None, "confidence": "insufficient", "assumptions": [],
         "insufficient_context": True, "insufficient_reason": "x"}
    )
    assert verify_citations(est, []).model_dump() == {
        "total_lines": 0, "grounded": 0, "dangling": 0, "insufficient": 0, "dangling_citations": []
    }


def test_service_surfaces_report_and_logs_with_request_id(fresh_logger: None) -> None:
    answer = _estimate(_line("A", 7), _line("B", 123))  # 123 was never retrieved
    service = RagEstimationService(retriever=FakeRetriever([_hit(7, 3)]), provider=FakeStructured(answer))  # type: ignore[arg-type]
    structlog.contextvars.bind_contextvars(request_id="req-1")
    try:
        with capture_logs() as logs:
            result = asyncio.run(service.estimate(DESCRIPTION))
    finally:
        structlog.contextvars.clear_contextvars()
    assert result.citation_report.dangling == 1 and result.citation_report.dangling_citations[0].chunk_ids == [123]
    event = next(e for e in logs if e["event"] == "rag_citations_verified")
    assert event["log_level"] == "warning" and event["request_id"] == "req-1" and event["dangling"] == 1


def test_route_returns_report_and_clean_estimates_do_not_warn(fresh_logger: None) -> None:
    answer = _estimate(_line("A", 7))
    service = RagEstimationService(retriever=FakeRetriever([_hit(7, 3)]), provider=FakeStructured(answer))  # type: ignore[arg-type]
    app.dependency_overrides[get_rag_estimation_service] = lambda: service
    try:
        with capture_logs() as logs:
            body = TestClient(app).post("/api/v1/estimate/rag", json={"description": DESCRIPTION}).json()
    finally:
        app.dependency_overrides.clear()
    assert body["citation_report"] == {
        "total_lines": 1, "grounded": 1, "dangling": 0, "insufficient": 0, "dangling_citations": []
    }
    assert not [e for e in logs if e["event"] == "rag_citations_verified"]  # info is filtered at the test level


def test_demo_script_flags_its_planted_dangling_citation() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "s11" / "demo_dangling_citation.py"
    spec = importlib.util.spec_from_file_location("demo_dangling_citation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = verify_citations(module.build_estimate(), module.RETRIEVED_CHUNK_IDS)
    assert report.dangling == 1 and report.dangling_citations[0].chunk_ids == [999] and report.insufficient == 1
