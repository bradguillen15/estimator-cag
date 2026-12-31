"""Service-token middleware: opt-in guard on every route except GET /health."""

from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.config import Settings
from app.security import ServiceTokenMiddleware

TOKEN = "s3cret-token"


def _build_app(token: str | None) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/ping")
    def ping() -> dict[str, str]:
        return {"pong": "yes"}

    @app.post("/api/v1/echo")
    def echo() -> dict[str, str]:
        return {"echo": "yes"}

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        async def events() -> AsyncIterator[str]:
            yield "data: one\n\n"
            yield "data: two\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    if token:
        app.add_middleware(ServiceTokenMiddleware, token=token)
    return app


def test_unset_token_leaves_behaviour_unchanged() -> None:
    client = TestClient(_build_app(None))
    assert client.get("/api/v1/ping").status_code == 200


@pytest.mark.parametrize("headers", [{}, {"X-Service-Token": "wrong"}, {"X-Service-Token": ""}])
def test_missing_or_wrong_token_is_401(headers: dict[str, str]) -> None:
    client = TestClient(_build_app(TOKEN))
    for response in (client.get("/api/v1/ping", headers=headers), client.post("/api/v1/echo", headers=headers)):
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid service token"}
        assert TOKEN not in response.text


def test_valid_token_passes() -> None:
    client = TestClient(_build_app(TOKEN))
    assert client.get("/api/v1/ping", headers={"X-Service-Token": TOKEN}).json() == {"pong": "yes"}
    assert client.post("/api/v1/echo", headers={"X-Service-Token": TOKEN}).status_code == 200


def test_health_stays_open_for_get_and_head_only() -> None:
    client = TestClient(_build_app(TOKEN))
    assert client.get("/health").status_code == 200
    assert client.head("/health").status_code in (200, 405)
    assert client.post("/health").status_code == 401
    assert client.get("/health/ready").status_code == 404  # open too (this small app has no such route), not a 401
    assert client.get("/health/other").status_code == 401


def test_sse_stream_passes_through_with_token() -> None:
    client = TestClient(_build_app(TOKEN))
    assert client.get("/stream").status_code == 401
    with client.stream("GET", "/stream", headers={"X-Service-Token": TOKEN}) as response:
        assert response.status_code == 200
        assert "data: two" in "".join(response.iter_text())


def test_setting_defaults_to_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_SERVICE_TOKEN", raising=False)
    assert Settings(_env_file=None).ai_service_token is None
