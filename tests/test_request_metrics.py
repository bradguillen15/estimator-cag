"""The per-request metric event: what it adds up and when it is emitted (no real LLM)."""

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app import request_metrics
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.exceptions import LLMProviderError
from app.request_metrics import RequestContextMiddleware, record_embedding, record_llm_call
from app.security import ServiceTokenMiddleware
from app.services.llm.litellm import LiteLLMProvider
from app.services.llm.responses import LiteLLMResponsesProvider
from tests.conftest import VALID_REQUEST, FakeProvider


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(request_metrics, "logger", SimpleNamespace(info=lambda name, **fields: seen.append({"msg": name, **fields})))
    return seen


def _app(token: str | None = None) -> FastAPI:
    app = FastAPI()
    if token:
        app.add_middleware(ServiceTokenMiddleware, token=token)
    app.add_middleware(RequestContextMiddleware)
    return app


def _completion(content: str, tokens_in: int = 1000, tokens_out: int = 100) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out, prompt_tokens_details=None),
    )


def test_a_request_adds_up_its_calls_from_threads_and_tasks(events: list[dict[str, Any]]) -> None:
    app = _app()

    @app.get("/items/{item_id}")
    async def handler(item_id: str) -> None:
        await asyncio.gather(*(asyncio.to_thread(record_llm_call, 10, 5, 0.001) for _ in range(20)))
        await asyncio.create_task(asyncio.to_thread(record_embedding, 7, 0.0001))
        record_llm_call(None, None, None)

    TestClient(app).get("/items/42")
    [event] = events
    assert event["msg"] == "request_completed" and event["route"] == "/items/{item_id}" and event["method"] == "GET"
    assert (event["llm_calls"], event["tokens_in"], event["tokens_out"], event["embedding_tokens"]) == (21, 200, 100, 7)
    assert event["cost_usd"] == pytest.approx(0.0201)
    assert event["calls_without_cost"] == 1
    assert event["status"] == 200 and event["failed"] is False and event["latency_ms"] >= 0


def test_two_requests_do_not_share_totals_and_nothing_breaks_outside_a_request(events: list[dict[str, Any]]) -> None:
    app = _app()

    @app.get("/one")
    def one() -> None:
        record_llm_call(1, 1, 0.5)

    client = TestClient(app)
    record_llm_call(99, 99, 9.9)
    client.get("/one")
    client.get("/one")
    assert [event["cost_usd"] for event in events] == [0.5, 0.5]


def test_the_tokens_of_a_stream_and_of_background_work_are_counted(events: list[dict[str, Any]]) -> None:
    app = _app()

    def body() -> Iterator[str]:
        yield "a"
        record_llm_call(10, 1, 0.01)
        yield "b"

    @app.get("/stream")
    def stream() -> StreamingResponse:
        return StreamingResponse(body())

    @app.get("/background")
    def background(tasks: BackgroundTasks) -> None:
        tasks.add_task(record_embedding, 500, 0.02)

    client = TestClient(app)
    client.get("/stream")
    client.get("/background")
    assert [event["cost_usd"] for event in events] == [0.01, 0.02]


def test_crashes_unknown_paths_and_rejected_tokens_are_failures(events: list[dict[str, Any]]) -> None:
    app = _app(token="secret")

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    client = TestClient(app, raise_server_exceptions=False)
    client.get("/boom")
    client.get("/boom", headers={"X-Service-Token": "secret"})
    client.get("/who/knows", headers={"X-Service-Token": "secret"})
    assert [(e["status"], e["route"]) for e in events] == [(401, "(unmatched)"), (500, "/boom"), (404, "(unmatched)")]
    assert all(e["failed"] for e in events)


def test_the_real_app_reports_templates_and_skips_the_probes(client: TestClient, events: list[dict[str, Any]]) -> None:
    client.get("/health")
    client.get("/api/v1/sessions/nope")
    [event] = events
    assert event["route"] == "/api/v1/sessions/{session_id}" and event["status"] == 404


def test_an_error_inside_a_stream_is_a_failure_although_the_status_is_200(
    client: TestClient, fake_provider: FakeProvider, events: list[dict[str, Any]]
) -> None:
    client.post("/api/v1/estimate/stream", json=VALID_REQUEST)
    fake_provider.error, fake_provider.fail_after = LLMProviderError("caído"), 1
    client.post("/api/v1/estimate/stream", json={**VALID_REQUEST, "description": VALID_REQUEST["description"] + " Más."})
    assert [(e["status"], e["failed"]) for e in events] == [(200, False), (200, True)]


class _Answer(BaseModel):
    hours: int


def _in_request(events: list[dict[str, Any]], work: Any) -> dict[str, Any]:
    app = _app()
    app.get("/work")(work)
    TestClient(app, raise_server_exceptions=False).get("/work")
    return events[-1]


def test_a_discarded_answer_is_still_billed(events: list[dict[str, Any]]) -> None:
    answers = iter([_completion("not json"), _completion('{"hours": 3}')])
    provider = LiteLLMProvider(["openai/gpt-4o-mini", "openai/gpt-4o-mini"], {"openai": "k"}, completion=lambda **_: next(answers))

    def work() -> None:
        assert provider.complete_structured("s", "u", _Answer).hours == 3

    event = _in_request(events, work)
    assert (event["status"], event["llm_calls"], event["tokens_in"]) == (200, 2, 2000)
    assert event["cost_usd"] > 0


def test_a_stream_the_client_leaves_counts_as_a_call_without_cost(events: list[dict[str, Any]]) -> None:
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a"), finish_reason=None)], usage=None)
    provider = LiteLLMProvider(["openai/gpt-4o-mini"], {"openai": "k"}, completion=lambda **_: iter([chunk, chunk]))

    def work() -> None:
        stream = provider.stream("s", "u")
        next(stream)
        stream.close()

    event = _in_request(events, work)
    assert (event["llm_calls"], event["calls_without_cost"]) == (1, 1)


def test_the_agent_calls_are_counted(events: list[dict[str, Any]]) -> None:
    async def respond(**_: Any) -> dict[str, Any]:
        usage = {"input_tokens": 1000, "output_tokens": 100, "input_tokens_details": {"cached_tokens": 0}}
        return {"id": "r1", "output": [], "usage": usage}

    provider = LiteLLMResponsesProvider({"openai": "k"}, aresponses=respond)

    async def work() -> None:
        await provider.create_response(model="openai/gpt-4o-mini", input=[])

    event = _in_request(events, work)
    assert (event["llm_calls"], event["tokens_in"], event["tokens_out"]) == (1, 1000, 100)
    assert event["cost_usd"] > 0


def test_embeddings_are_counted(events: list[dict[str, Any]]) -> None:
    response = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1])], usage=SimpleNamespace(total_tokens=1_000_000))
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=SimpleNamespace(create=lambda **_: response)))  # type: ignore[arg-type]

    def work() -> None:
        embedder.embed_one("x")

    event = _in_request(events, work)
    assert (event["embedding_tokens"], event["llm_calls"], event["cost_usd"]) == (1_000_000, 0, 0.02)
