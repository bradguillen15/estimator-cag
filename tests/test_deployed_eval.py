"""Golden set over HTTP and dashboard (session 16), with a fake transport: no network, no LLM."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from evals.deployed import dashboard, run
from evals.deployed.scoring import DeployedCase, load_golden_set, percentile, score_case, summarize

ROOT = Path(__file__).resolve().parent.parent
CASE = DeployedCase(id="c", description="A shop with a cart and a checkout.", expected_hours=100, acceptable_range=(60, 160))
ABSTAIN = DeployedCase(id="a", description="Certified flight control software.", expect_abstention=True)


def _body(hours: float | None, *, chunk_id: int = 1) -> dict[str, Any]:
    lines = [] if hours is None else [{"grounded": True, "hours": hours, "sources": [{"chunk_id": chunk_id}]}]
    estimate = {
        "total_hours": hours,
        "confidence": "insufficient" if hours is None else "high",
        "insufficient_context": hours is None,
        "line_items": lines,
    }
    return {"estimate": estimate, "retrieved_chunk_ids": [1, 2]}


def test_every_expected_figure_adds_up_its_corpus_components() -> None:
    budgets = json.loads((ROOT / "data" / "budgets_sample.json").read_text(encoding="utf-8"))
    hours = {(b["budget_id"], c["component_id"]): c["estimated_hours"] for b in budgets for c in b["components"]}
    cases = [case for case in load_golden_set() if not case.expect_abstention]
    assert len(cases) == 5
    for case in cases:
        assert case.expected_hours == sum(hours[ref.budget_id, ref.component_id] for ref in case.references), case.id
        # The documented rule: from 0.6 to 1.6 times the expected figure, rounded to tens.
        assert case.acceptable_range is not None
        assert case.acceptable_range == pytest.approx((case.expected_hours * 0.6, case.expected_hours * 1.6), abs=5), case.id


def test_a_golden_set_without_an_abstention_case_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    path.write_text(json.dumps([CASE.model_dump()]), encoding="utf-8")
    with pytest.raises(ValueError, match="abstention"):
        load_golden_set(path)


@pytest.mark.parametrize(
    ("case", "status", "body", "passed"),
    [
        (CASE, 200, _body(150), True),
        (CASE, 200, _body(170), False),
        (CASE, 200, _body(None), False),
        (CASE, 502, {"detail": "down"}, False),
        (CASE, 200, "<html>", False),
        (ABSTAIN, 200, _body(None), True),
        (ABSTAIN, 200, _body(4000), False),
    ],
)
def test_scoring(case: DeployedCase, status: int, body: Any, passed: bool) -> None:
    assert score_case(case, status, body, 10).passed is passed


def test_a_citation_outside_the_retrieved_chunks_is_invalid() -> None:
    assert score_case(CASE, 200, _body(100), 1).citations_valid is True
    assert score_case(CASE, 200, _body(100, chunk_id=99), 1).citations_valid is False


def test_summary_counts_failed_requests_and_says_what_was_not_measured() -> None:
    summary = summarize([score_case(CASE, 200, _body(120), 1000), score_case(CASE, 502, "down", 3000)])
    assert summary["within_range_rate"] == 0.5 and summary["mean_absolute_error_hours"] == 20
    assert summary["abstention_correct"] is None
    assert (summary["mean_latency_ms"], summary["p95_latency_ms"]) == (2000, 3000)


def test_percentile_is_the_nearest_rank() -> None:
    assert percentile([], 95) is None and percentile([7], 95) == 7
    assert percentile(list(range(1, 21)), 95) == 19


def test_the_run_authenticates_saves_a_report_and_fails_on_a_wrong_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in {"AI_SERVICE_TOKEN": "tok-secret", "SMOKE_USER": "u", "SMOKE_PASSWORD": "p-secret"}.items():
        monkeypatch.setenv(name, value)
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 2:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=_body(None))

    code = run.main(["--out", str(tmp_path), "--base-url", "http://api/"], httpx.MockTransport(answer))
    assert code == 1 and len(requests) == 6  # the timeout did not stop the run
    assert str(requests[0].url) == "http://api/api/v1/estimate/rag"
    assert requests[0].headers["X-Service-Token"] == "tok-secret" and requests[0].headers["Authorization"].startswith("Basic ")
    [path] = tmp_path.glob("report-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["summary"]["abstention_correct"] is True and report["summary"]["cases_passed"] == 1
    output = capsys.readouterr().out
    assert "ReadTimeout" in output and "BILLED" in output
    assert "secret" not in output + path.read_text(encoding="utf-8")


def test_the_run_passes_with_one_right_case_and_rejects_bad_arguments(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=_body(None)))
    assert run.main(["--case", "avionics-no-precedent", "--out", str(tmp_path)], transport) == 0
    assert run.main(["--case", "nope", "--out", str(tmp_path)], transport) == 2
    assert run.main(["--limit", "0", "--out", str(tmp_path)], transport) == 2


def test_credentials_never_reach_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AI_SERVICE_TOKEN", "tok-secret")

    def answer(_request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'tok-secret'")

    assert run.main(["--limit", "1", "--out", str(tmp_path)], httpx.MockTransport(answer)) == 1
    [path] = tmp_path.glob("report-*.json")
    assert "tok-secret" not in capsys.readouterr().out + path.read_text(encoding="utf-8")


def test_credentials_in_the_url_are_refused_before_any_request(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def answer(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("a request was sent")

    assert run.main(["--base-url", "http://user:hunter2@host", "--out", str(tmp_path)], httpx.MockTransport(answer)) == 2
    output = capsys.readouterr()
    assert "SMOKE_PASSWORD" in output.err and "hunter2" not in output.err + output.out


def _event(**fields: Any) -> str:
    base = {
        "msg": "request_completed", "route": "/api/v1/estimate", "method": "POST", "status": 200, "failed": False, "latency_ms": 100.0,
        "llm_calls": 1, "tokens_in": 10, "tokens_out": 5, "embedding_tokens": 0, "cost_usd": 0.01, "calls_without_cost": 0,
    }  # fmt: skip
    return json.dumps(base | fields)


LOG = [
    "INFO:     Uvicorn running",
    '{"msg": "llm_call_completed", "note": "request_completed"}',
    "{broken request_completed",
    _event(),
    "ai-service-1  | " + _event(route="/<script>", status=502, failed=True, latency_ms=900.0, cost_usd=0.03, calls_without_cost=1),
]


def test_dashboard_figures() -> None:
    report = dashboard.aggregate(dashboard.parse_events(LOG))
    total = report["overall"]
    assert (total["requests"], total["error_rate"], total["latency_mean_ms"], total["latency_p95_ms"]) == (2, 0.5, 500, 900)
    assert total["cost_total_usd"] == pytest.approx(0.04) and total["tokens"] == 30
    assert list(report["by_route"]) == ["POST /api/v1/estimate", "POST /<script>"]
    assert "the real cost is higher" in dashboard.render_text(report)


def test_dashboard_page_is_self_contained_and_escapes_the_logs(tmp_path: Path) -> None:
    log, page = tmp_path / "log", tmp_path / "page.html"
    log.write_text("\n".join(LOG), encoding="utf-8")
    assert dashboard.main(["--log-file", str(log), "--html", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert "<script" not in html and "&lt;script&gt;" in html and "http" not in html


def test_dashboard_without_events_explains_why(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "log"
    log.write_text("nothing here", encoding="utf-8")
    assert dashboard.main(["--log-file", str(log)]) == 1
    assert "APP_ENV=production" in capsys.readouterr().err
