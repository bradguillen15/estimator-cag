"""Readiness: 503 names the broken required dependency; liveness never looks at any of them."""

from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app import dependencies
from app.dependencies import get_readiness_checks
from app.main import app


def _ok() -> None: ...


def _down() -> None:
    raise ConnectionError("host=estimator-postgres password=secret")


@pytest.fixture
def ready_with() -> Iterator[Callable[..., TestClient]]:
    def build(postgres: Callable[[], None], redis: Callable[[], None], redis_required: bool = False) -> TestClient:
        app.dependency_overrides[get_readiness_checks] = lambda: {"postgres": (postgres, True), "redis": (redis, redis_required)}
        return TestClient(app)

    yield build
    app.dependency_overrides.pop(get_readiness_checks, None)


def test_ready_when_everything_answers(ready_with: Callable[..., TestClient]) -> None:
    response = ready_with(_ok, _ok).get("/health/ready")
    assert response.status_code == 200 and response.json()["status"] == "ready"


def test_503_names_the_broken_dependency_without_leaking_the_error(ready_with: Callable[..., TestClient]) -> None:
    client = ready_with(_down, _ok)
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["postgres"] == {"ok": False, "required": True, "detail": "ConnectionError"}
    assert "secret" not in response.text
    assert client.get("/health").status_code == 200  # liveness touches nothing


def test_redis_down_is_reported_but_still_ready(ready_with: Callable[..., TestClient]) -> None:
    response = ready_with(_ok, _down).get("/health/ready")
    assert response.status_code == 200 and response.json()["checks"]["redis"]["ok"] is False


def test_redis_is_checked_only_when_a_cache_uses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dependencies.settings, "cache_enabled", False)
    monkeypatch.setattr(dependencies.settings, "semantic_cache_enabled", False)
    assert set(get_readiness_checks()) == {"postgres"}
    monkeypatch.setattr(dependencies.settings, "cache_enabled", True)
    assert set(get_readiness_checks()) == {"postgres", "redis"}
