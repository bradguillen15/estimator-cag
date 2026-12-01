"""Temporal decay: half-life formula, future/no-date guards, re-sorting and the sigmoid helper. Pure math."""

from datetime import date

from app.embedding_pipeline.schemas import SearchHit
from app.embedding_pipeline.temporal import apply_temporal_decay, decay_weight, sigmoid


def _hit(chunk_id: int, document_date: date | None) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        content=f"chunk-{chunk_id}",
        document_date=document_date,
        metadata={},
    )


def test_decay_weight_halves_after_one_half_life() -> None:
    assert decay_weight(900, 900) == 0.5
    assert decay_weight(1800, 900) == 0.25


def test_decay_weight_guards() -> None:
    assert decay_weight(0, 900) == 1.0  # fresh
    assert decay_weight(-10, 900) == 1.0  # future date
    assert decay_weight(900, 0) == 1.0  # non-positive half-life disables decay


def test_recent_chunk_overtakes_slightly_more_relevant_stale_one() -> None:
    old = _hit(1, date(2018, 1, 1))
    recent = _hit(2, date(2023, 12, 1))
    out = apply_temporal_decay([(old, 1.0), (recent, 0.9)], half_life_days=900, reference_date=date(2024, 1, 1))
    assert [hit.chunk_id for hit, _ in out] == [2, 1]


def test_chunks_without_date_keep_full_weight() -> None:
    dated_old = _hit(1, date(2016, 1, 1))
    undated = _hit(2, None)
    out = apply_temporal_decay([(dated_old, 0.8), (undated, 0.8)], half_life_days=900, reference_date=date(2024, 1, 1))
    assert out[0][0].chunk_id == 2
    assert out[0][1] == 0.8


def test_empty_input() -> None:
    assert apply_temporal_decay([], half_life_days=900, reference_date=date(2024, 1, 1)) == []


def test_sigmoid_is_non_negative_monotonic_and_overflow_safe() -> None:
    assert sigmoid(0) == 0.5
    assert 0 < sigmoid(-5) < sigmoid(-1) < sigmoid(3) < 1
    assert sigmoid(-1000) >= 0
    assert sigmoid(1000) <= 1
