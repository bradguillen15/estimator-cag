"""Per-task hours estimation (session 10 live): the pure consensus plus the estimator over a fake store.

No Postgres and no real embedding API: a fake store returns canned hits, a fake embedder returns a fixed vector.
"""

import asyncio

import pytest

from app.embedding_pipeline.schemas import SearchHit, TaskHoursModuleInput
from app.embedding_pipeline.task_hours import TaskHoursEstimator, _consensus, compose_task_search_text


def _hit(chunk_id: int, hours: int | None, distance: float | None) -> SearchHit:
    metadata: dict = {"budget_id": "TASK-2024-0001"}
    if hours is not None:
        metadata["estimated_hours"] = hours
    return SearchHit(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="historical_task",
        content=f"historical task ~{hours}h",
        distance=distance,
        metadata=metadata,
    )


class _FakeEmbedder:
    def embed_one(self, text: str) -> list[float]:
        return [0.0, 1.0]


class _FakeStore:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls: list[tuple[int, list[str] | None]] = []

    async def search(self, query_vector, k, *, collection=None, chunk_types=None):  # noqa: ANN001
        self.calls.append((k, chunk_types))
        return self.hits[:k]


def _estimator(hits: list[SearchHit], **kwargs: object) -> tuple[TaskHoursEstimator, _FakeStore]:
    store = _FakeStore(hits)
    return TaskHoursEstimator(embedder=_FakeEmbedder(), store=store, **kwargs), store  # type: ignore[arg-type]


# --- pure consensus math ---


def test_consensus_single_neighbor_uses_its_hours() -> None:
    hours, reliability, dispersion = _consensus([(40, 0.05)])

    assert hours == 40 and dispersion == 0.0
    assert reliability == pytest.approx(0.95, abs=0.01)  # similarity = 1 - 0.05, no dispersion penalty


def test_consensus_weights_closest_neighbor_more() -> None:
    hours, _reliability, _dispersion = _consensus([(30, 0.4), (50, 0.02)])

    assert hours > 45


def test_consensus_high_dispersion_lowers_reliability() -> None:
    tight = _consensus([(40, 0.1), (42, 0.1)])[1]
    spread = _consensus([(10, 0.1), (90, 0.1)])[1]

    assert spread < tight


def test_search_text_mirrors_the_chunk_vocabulary() -> None:
    assert compose_task_search_text("Payments", "Gateway", "PSP") == "Module: Payments\nTask: Gateway\nPSP"
    assert compose_task_search_text("", "Gateway", None) == "Task: Gateway"


# --- estimator ---


def test_estimate_one_match_filters_to_historical_tasks() -> None:
    estimator, store = _estimator([_hit(1, 40, 0.1), _hit(2, 48, 0.2)], top_k=5)

    estimate = asyncio.run(estimator.estimate_one("Payments", "Gateway", "PSP"))

    assert store.calls == [(5, ["historical_task"])]
    assert estimate.has_match and estimate.estimated_hours is not None and 40 <= estimate.estimated_hours <= 48
    assert estimate.reliability is not None and 0.0 <= estimate.reliability <= 1.0
    assert [n.source_id for n in estimate.neighbors] == [1, 2] and estimate.neighbors[0].budget_id == "TASK-2024-0001"


def test_neighbors_beyond_the_threshold_are_dropped() -> None:
    estimator, _ = _estimator([_hit(1, 40, 0.1), _hit(2, 200, 0.9)], distance_threshold=0.45)

    estimate = asyncio.run(estimator.estimate_one("Payments", "Gateway", None))

    assert estimate.estimated_hours == 40 and len(estimate.neighbors) == 1


@pytest.mark.parametrize(
    "hits",
    [[], [_hit(1, 40, 0.9)], [_hit(1, None, 0.1)], [_hit(1, 40, None)]],
    ids=["empty", "too-far", "no-hours", "no-distance"],
)
def test_no_usable_neighbor_is_flagged_without_hours(hits: list[SearchHit]) -> None:
    estimator, _ = _estimator(hits)

    estimate = asyncio.run(estimator.estimate_one("Quantum", "Teleporter", None))

    assert estimate.has_match is False
    assert estimate.estimated_hours is None and estimate.reliability is None and estimate.neighbors == []


def test_estimate_all_preserves_task_order() -> None:
    estimator, store = _estimator([_hit(1, 24, 0.15)])
    modules = [
        TaskHoursModuleInput(name="Auth", tasks=[{"name": "Login"}, {"name": "RBAC"}]),
        TaskHoursModuleInput(name="Payments", tasks=[{"name": "Gateway"}]),
    ]

    result = asyncio.run(estimator.estimate_all(modules))

    assert [t.task for t in result.tasks] == ["Login", "RBAC", "Gateway"]
    assert [t.module for t in result.tasks] == ["Auth", "Auth", "Payments"]
    assert all(t.estimated_hours == 24 for t in result.tasks) and len(store.calls) == 3
