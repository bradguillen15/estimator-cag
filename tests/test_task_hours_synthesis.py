"""Synthesis of disagreeing task-hour neighbours (session 11 live): the pure range and the estimator wiring."""

import asyncio

from app.embedding_pipeline.schemas import TaskNeighbor
from app.embedding_pipeline.synthesis import is_contradiction, synthesize_range
from tests.test_task_hours import _estimator, _hit


def _neighbors(*hours: int) -> list[TaskNeighbor]:
    return [TaskNeighbor(source_id=i, estimated_hours=h, distance=0.1) for i, h in enumerate(hours)]


def test_is_contradiction_is_strictly_above_the_threshold() -> None:
    assert not is_contradiction(None, 0.35)
    assert not is_contradiction(0.35, 0.35)
    assert is_contradiction(0.36, 0.35)


def test_range_is_min_max_with_a_templated_reason() -> None:
    result = synthesize_range(_neighbors(90, 40, 60), 0.4, threshold=0.35)
    assert result is not None and (result.low, result.high) == (40, 90)
    assert "40h" in result.reason and "90h" in result.reason and "3 analogs" in result.reason


def test_no_range_when_neighbours_agree_or_are_missing() -> None:
    assert synthesize_range(_neighbors(40, 42), 0.02, threshold=0.35) is None
    assert synthesize_range([], 0.9, threshold=0.35) is None


def test_estimator_attaches_range_only_when_enabled_and_dispersed() -> None:
    hits = [_hit(1, 40, 0.1), _hit(2, 90, 0.1)]
    on, _ = _estimator(hits, synthesis_enabled=True)
    off, _ = _estimator(hits)
    result = asyncio.run(on.estimate_one("M", "t", None))
    assert result.hours_range is not None and (result.hours_range.low, result.hours_range.high) == (40, 90)
    assert result.estimated_hours is not None  # the point estimate stays
    assert asyncio.run(off.estimate_one("M", "t", None)).hours_range is None
    agree, _ = _estimator([_hit(1, 40, 0.1), _hit(2, 42, 0.1)], synthesis_enabled=True)
    assert asyncio.run(agree.estimate_one("M", "t", None)).hours_range is None
