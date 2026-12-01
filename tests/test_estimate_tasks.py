"""``POST /estimate/tasks/hours``: contract, validation and the unavailable-estimator path (dependency overrides)."""

from fastapi.testclient import TestClient

from app.dependencies import get_task_hours_estimator
from app.embedding_pipeline.schemas import TaskHoursEstimate, TaskHoursResult, TaskNeighbor
from app.main import app

_BODY = {"modules": [{"name": "Payments", "tasks": [{"name": "Gateway", "description": "PSP"}, {"name": "Ghost"}]}]}


class _FakeEstimator:
    async def estimate_all(self, modules):  # noqa: ANN001, ANN201
        assert [t.name for m in modules for t in m.tasks] == ["Gateway", "Ghost"]
        return TaskHoursResult(
            tasks=[
                TaskHoursEstimate(
                    module="Payments",
                    task="Gateway",
                    estimated_hours=44,
                    reliability=0.82,
                    has_match=True,
                    dispersion=0.1,
                    neighbors=[TaskNeighbor(source_id=1, budget_id="b", estimated_hours=44, distance=0.1)],
                ),
                TaskHoursEstimate(module="Payments", task="Ghost", has_match=False),
            ]
        )


class _BrokenEstimator:
    async def estimate_all(self, modules):  # noqa: ANN001, ANN201
        raise RuntimeError("database down")


def _client(estimator: object | None) -> TestClient:
    app.dependency_overrides[get_task_hours_estimator] = lambda: estimator
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_hours_returns_match_and_flagged_rows() -> None:
    response = _client(_FakeEstimator()).post("/estimate/tasks/hours", json=_BODY)

    assert response.status_code == 200
    first, second = response.json()["tasks"]
    assert first["estimated_hours"] == 44 and first["has_match"] is True and first["neighbors"][0]["source_id"] == 1
    assert second["has_match"] is False and second["estimated_hours"] is None


def test_empty_modules_are_rejected_with_422() -> None:
    assert _client(_FakeEstimator()).post("/estimate/tasks/hours", json={"modules": []}).status_code == 422


def test_unavailable_estimator_is_a_500() -> None:
    response = _client(None).post("/estimate/tasks/hours", json=_BODY)

    assert response.status_code == 500 and response.json()["detail"] == "Embedding service is not available."


def test_estimator_failure_is_a_500_without_leaking_the_cause() -> None:
    response = _client(_BrokenEstimator()).post("/estimate/tasks/hours", json=_BODY)

    assert response.status_code == 500 and "database down" not in response.text
