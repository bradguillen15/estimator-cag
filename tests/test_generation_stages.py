"""Stage configs, regression gate and monitor of the generation eval (pure functions; no ragas, network or database)."""

import math

import pytest

from evals.generation.samples import METRICS
from evals.generation.stages import (
    CONFIGS,
    REFERENCE_FREE_METRICS,
    averages,
    check_gate,
    citation_summary,
    gate_failed,
    load_baseline,
    render_compare,
    render_gate,
    render_monitor,
    service_flags,
)
from tests.test_rag_estimation import FakeRetriever, FakeStructured, _service


def test_configs_are_data_mapped_to_explicit_service_flags() -> None:
    assert set(CONFIGS) == {"baseline", "gate", "augment", "full"}
    assert service_flags(CONFIGS["baseline"]) == {"augmentation_enabled": False, "hallucination_gate_enabled": False}
    assert service_flags(CONFIGS["gate"]) == {"augmentation_enabled": False, "hallucination_gate_enabled": True}
    assert service_flags(CONFIGS["augment"]) == {"augmentation_enabled": True, "hallucination_gate_enabled": False}
    assert service_flags(CONFIGS["full"]) == {"augmentation_enabled": True, "hallucination_gate_enabled": True}


def test_flags_build_a_real_service_for_every_config() -> None:
    for config in CONFIGS.values():
        service = _service(FakeRetriever([]), FakeStructured(), **service_flags(config))
        assert service._augmentation_enabled is config.augment and service._gate_enabled is config.gate


def test_baseline_file_holds_the_measured_pre_live_numbers() -> None:
    baseline, tolerance = load_baseline()
    assert baseline == {"faithfulness": 0.537, "answer_relevancy": 0.431, "context_precision": 1.0, "context_recall": 0.9}
    assert tolerance == 0.05 and tuple(baseline) == METRICS


def _avgs(**overrides: float | None) -> dict[str, float | None]:
    return {**load_baseline()[0], **overrides}


def test_gate_passes_on_the_baseline_and_inside_the_tolerance() -> None:
    baseline, tol = load_baseline()
    checks = check_gate(_avgs(faithfulness=0.49), baseline, tol)  # 0.537 - 0.05 = 0.487 floor
    assert all(c.passed for c in checks)
    assert not gate_failed(checks, {"dangling_citations": 0, "degraded_lines": 3})


def test_gate_fails_on_a_regression_beyond_the_tolerance() -> None:
    baseline, tol = load_baseline()
    checks = check_gate(_avgs(context_recall=0.8), baseline, tol)
    assert [c.metric for c in checks if not c.passed] == ["context_recall"]
    assert gate_failed(checks, {"dangling_citations": 0, "degraded_lines": 0})
    assert "GATE: BLOCK" in render_gate(checks, {"dangling_citations": 0, "degraded_lines": 0})


@pytest.mark.parametrize("missing", [None, math.nan])
def test_gate_fails_when_a_metric_cannot_be_verified(missing: float | None) -> None:
    baseline, tol = load_baseline()
    assert gate_failed(check_gate(_avgs(faithfulness=missing), baseline, tol), {"dangling_citations": 0, "degraded_lines": 0})


def test_a_dangling_citation_is_a_hard_fail_even_with_green_metrics() -> None:
    baseline, tol = load_baseline()
    checks = check_gate(_avgs(), baseline, tol)
    summary = {"dangling_citations": 1, "degraded_lines": 0}
    assert gate_failed(checks, summary)
    assert "GATE: BLOCK" in render_gate(checks, summary)
    assert "GATE: DEPLOY" in render_gate(checks, {"dangling_citations": 0, "degraded_lines": 0})


def test_citation_summary_counts_dangling_and_degraded() -> None:
    rows = [
        {"citation_report": {"dangling_citations": [{"x": 1}, {"x": 2}]}, "hallucination_report": {"degraded_lines": 1}},
        {"citation_report": {"dangling_citations": []}, "hallucination_report": None},
        {},
    ]
    assert citation_summary(rows) == {"dangling_citations": 2, "degraded_lines": 1}


def test_averages_skip_missing_scores_and_monitor_reads_reference_free_metrics_only() -> None:
    rows = [{"faithfulness": 0.5, "answer_relevancy": 0.2}, {"faithfulness": None, "answer_relevancy": 0.4}]
    avgs = averages(rows, REFERENCE_FREE_METRICS)
    assert avgs == {"faithfulness": 0.5, "answer_relevancy": pytest.approx(0.3)}
    text = render_monitor(avgs, {"dangling_citations": 0, "degraded_lines": 2})
    assert "faithfulness" in text and "context_recall" not in text and "no exit gating" in text


def test_compare_scoreboard_has_one_row_per_config() -> None:
    board = [(c, _avgs(), {"dangling_citations": 0, "degraded_lines": 0}) for c in CONFIGS.values()]
    lines = render_compare(board).splitlines()
    assert len(lines) == 2 + len(CONFIGS)
    assert CONFIGS["full"].label in lines[-1]
