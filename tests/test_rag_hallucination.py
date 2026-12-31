"""Hallucination gate (session 11 live): numeric anchor, graded combiner, judge fallback and estimator wiring."""

import asyncio

import pytest

from app.embedding_pipeline.schemas import SearchHit
from app.exceptions import LLMProviderError
from app.schemas.rag_estimation import JudgePanel, LineVerdict, RagEstimate, RagEstimateLine
from app.services.rag.hallucination import chunk_hours, gate_estimate, gate_line, numeric_anchor
from tests.test_rag_estimation import DESCRIPTION, FakeRetriever, FakeStructured, _answer, _service


def _hit(chunk_id: int, content: str = "", **metadata: object) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id, document_id=1, chunk_type="budget_component", content=content, metadata=dict(metadata)
    )


def _line(hours: float | None, *chunk_ids: int, grounded: bool = True) -> RagEstimateLine:
    sources = [{"chunk_id": c, "document_id": 1, "evidence": "q"} for c in chunk_ids] if grounded else []
    return RagEstimateLine.model_validate(
        {"component": "C", "hours": hours, "rationale": "r", "grounded": grounded, "sources": sources}
    )


def test_chunk_hours_prefers_metadata_then_labelled_text_then_unit() -> None:
    assert chunk_hours(_hit(1, "Estimated hours: 99", estimated_hours=40)) == 40
    assert chunk_hours(_hit(1, "Component: A\nEstimated hours: 24")) == 24
    assert chunk_hours(_hit(1, "about 12 h of work, then 16 hours")) == 16
    assert chunk_hours(_hit(1, "no figures")) is None


def test_numeric_anchor_sums_cited_chunks_and_ignores_unknown() -> None:
    hits = {1: _hit(1, estimated_hours=40), 2: _hit(2, "Estimated hours: 20"), 3: _hit(3, "none")}
    assert numeric_anchor(_line(30, 1, 2, 3, 99), hits) == 60
    assert numeric_anchor(_line(30, 3), hits) is None


def test_gate_line_only_flags_over_estimates() -> None:
    kw = {"tolerance": 0.5}
    assert gate_line(0, _line(30, 1), 40, None, **kw).status == "grounded"  # a slice of the source is fine
    assert gate_line(0, _line(55, 1), 40, None, **kw).status == "grounded"  # within tolerance
    degraded = gate_line(0, _line(80, 1), 40, None, **kw)
    assert degraded.status == "degraded" and degraded.numeric_deviation == 1.0 and "80" in degraded.reason
    assert gate_line(0, _line(30, 1), None, None, **kw).numeric_deviation is None
    assert gate_line(0, _line(None, grounded=False), None, None, **kw).status == "insufficient"


def test_a_chunk_cited_twice_counts_once() -> None:
    hits = {1: _hit(1, estimated_hours=40)}
    assert numeric_anchor(_line(80, 1, 1), hits) == 40


def test_gate_line_judge_rejection_degrades() -> None:
    verdict = LineVerdict(line_index=0, component="C", entailed=False, reason="different work")
    gate = gate_line(0, _line(30, 1), 40, verdict, tolerance=0.5)
    assert gate.status == "degraded" and gate.reason == "different work"


class JudgeProvider:
    def __init__(self, verdicts: list[LineVerdict] | None = None, *, fail: bool = False) -> None:
        self.verdicts, self.fail, self.calls = verdicts or [], fail, []

    def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):  # noqa: ANN001
        self.calls.append({"user": user_prompt, "schema": schema, "model": model})
        if self.fail:
            raise LLMProviderError("judge down")
        return JudgePanel(verdicts=self.verdicts)


def _gate(estimate: RagEstimate, hits: list[SearchHit], provider: JudgeProvider, **kw: object):  # noqa: ANN202
    return asyncio.run(
        gate_estimate(estimate, hits, provider=provider, judge_model="judge/x", tolerance=0.5, **kw)  # type: ignore[arg-type]
    )


def test_gate_estimate_one_batched_judge_call_and_report_counts() -> None:
    hits = [_hit(7, estimated_hours=40), _hit(9, estimated_hours=40)]
    provider = JudgeProvider([LineVerdict(line_index=1, component="Email", entailed=False, reason="off scope")])
    report = _gate(_answer(), hits, provider)
    assert len(provider.calls) == 1 and provider.calls[0]["model"] == "judge/x" and provider.calls[0]["schema"] is JudgePanel
    assert [g.status for g in report.lines] == ["grounded", "degraded", "insufficient"]
    assert (report.grounded_lines, report.degraded_lines, report.insufficient_lines) == (1, 1, 1)
    assert report.judge_used and report.has_degraded


def test_judge_failure_falls_back_to_anchor_only() -> None:
    hits = [_hit(7, estimated_hours=10), _hit(9, estimated_hours=40)]  # Booking claims 30h vs anchor 10h
    report = _gate(_answer(), hits, JudgeProvider(fail=True))
    assert not report.judge_used
    assert [g.status for g in report.lines] == ["degraded", "grounded", "insufficient"]


def test_use_judge_false_makes_no_llm_call() -> None:
    provider = JudgeProvider()
    report = _gate(_answer(), [_hit(7, estimated_hours=40), _hit(9, estimated_hours=40)], provider, use_judge=False)
    assert provider.calls == [] and not report.judge_used and report.degraded_lines == 0


class GatedProvider(FakeStructured):
    """Answers the estimate call with the answer and the judge call with the given panel."""

    def __init__(self, panel: JudgePanel | None = None, **kw: object) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self.panel = panel or JudgePanel(verdicts=[])

    def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):  # noqa: ANN001
        if schema is JudgePanel:
            self.calls.append({"judge": True, "model": model})
            return self.panel
        return super().complete_structured(system_prompt, user_prompt, schema, model, metrics)


def test_estimator_gate_degrades_confidence_and_reports() -> None:
    hits = [_hit(7, estimated_hours=10), _hit(9, estimated_hours=40)]
    provider = GatedProvider()
    result = asyncio.run(_service(FakeRetriever(hits), provider, hallucination_gate_enabled=True).estimate(DESCRIPTION))
    assert result.hallucination_report is not None and result.hallucination_report.degraded_lines == 1
    assert result.estimate.confidence == "low"
    assert result.estimate.total_hours == 40  # untouched by the gate


def test_estimator_gate_keeps_confidence_when_clean_and_off_by_default() -> None:
    hits = [_hit(7, estimated_hours=40), _hit(9, estimated_hours=40)]
    gated = asyncio.run(
        _service(FakeRetriever(hits), GatedProvider(), hallucination_gate_enabled=True).estimate(DESCRIPTION)
    )
    assert gated.estimate.confidence == "medium" and gated.hallucination_report.degraded_lines == 0  # type: ignore[union-attr]
    plain = asyncio.run(_service(FakeRetriever(hits), GatedProvider()).estimate(DESCRIPTION))
    assert plain.hallucination_report is None


def test_estimator_gate_skips_insufficient_answers() -> None:
    provider = GatedProvider()
    result = asyncio.run(_service(FakeRetriever([]), provider, hallucination_gate_enabled=True).estimate(DESCRIPTION))
    assert result.hallucination_report is None and provider.calls == []


@pytest.mark.parametrize("judge_down", [True])
def test_estimator_survives_judge_failure(judge_down: bool) -> None:
    class Down(GatedProvider):
        def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):  # noqa: ANN001
            if schema is JudgePanel:
                raise LLMProviderError("down")
            return super().complete_structured(system_prompt, user_prompt, schema, model, metrics)

    hits = [_hit(7, estimated_hours=40), _hit(9, estimated_hours=40)]
    result = asyncio.run(_service(FakeRetriever(hits), Down(), hallucination_gate_enabled=True).estimate(DESCRIPTION))
    assert result.hallucination_report is not None and not result.hallucination_report.judge_used


def test_estimator_gate_degrades_a_line_that_cites_a_chunk_that_was_not_retrieved() -> None:
    service = _service(FakeRetriever([_hit(7, estimated_hours=40)]), GatedProvider(), hallucination_gate_enabled=True)
    result = asyncio.run(service.estimate(DESCRIPTION))
    report = result.hallucination_report
    assert report is not None and [gate.status for gate in report.lines] == ["grounded", "degraded", "insufficient"]
    assert "[9]" in (report.lines[1].reason or "") and result.estimate.confidence == "low"
