"""One ``request_completed`` log event per HTTP request: latency, tokens, cost and outcome (session 16).

The LLM layer adds every call to the accumulator of the request in flight; ``RequestContextMiddleware`` emits the totals.
The accumulator is a mutable object behind a context variable on purpose: threads and tasks started by the request get a
*copy* of the context, so rebinding the variable there would be lost, while mutating the shared object is not. Outside a
request (scripts, evals, tests) recording does nothing.
"""

from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger()

EVENT = "request_completed"
UNMATCHED_ROUTE = "(unmatched)"  # 404s, 401s and static files: never the raw path, which the client chooses
_PROBES = {"/health", "/health/ready"}  # called every few seconds: they would hide the real traffic


@dataclass
class RequestMetrics:
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    embedding_tokens: int = 0
    cost_usd: float = 0.0
    calls_without_cost: int = 0  # the provider reported no usage (e.g. a stream cut by the client): cost is a lower bound
    stream_failed: bool = False  # the failure travelled inside a 200 response (SSE)


@dataclass
class _Accumulator:
    totals: RequestMetrics = field(default_factory=RequestMetrics)
    lock: Lock = field(default_factory=Lock)


_current: ContextVar[_Accumulator | None] = ContextVar("request_metrics", default=None)


def record_llm_call(tokens_in: int | None, tokens_out: int | None, cost_usd: float | None) -> None:
    """Adds one answered LLM call, also when its answer was discarded: the provider bills it all the same."""
    if (current := _current.get()) is None:
        return
    with current.lock:
        current.totals.llm_calls += 1
        current.totals.tokens_in += tokens_in or 0
        current.totals.tokens_out += tokens_out or 0
        current.totals.cost_usd += cost_usd or 0.0
        current.totals.calls_without_cost += cost_usd is None


def record_embedding(tokens: int | None, cost_usd: float | None) -> None:
    if (current := _current.get()) is None:
        return
    with current.lock:
        current.totals.embedding_tokens += tokens or 0
        current.totals.cost_usd += cost_usd or 0.0
        current.totals.calls_without_cost += cost_usd is None


def record_stream_failure() -> None:
    if (current := _current.get()) is not None:
        current.totals.stream_failed = True


class RequestContextMiddleware:
    """Binds ``request_id`` / ``endpoint`` to the logs of a request and emits its ``request_completed`` event.

    Pure ASGI, so a streamed answer is measured until its last byte. Latency stops there; tokens and cost also include the
    background work of the request (indexing, ingestion), because the event is emitted once that work ends.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        accumulator = _Accumulator()
        token = _current.set(accumulator)
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=str(uuid4()), endpoint=scope["path"])
        started_at = perf_counter()
        finished_at: float | None = None
        status = 500  # what the client gets when the app raises before answering

        async def measured_send(message: Message) -> None:
            nonlocal status, finished_at
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished_at = perf_counter()

        try:
            await self.app(scope, receive, measured_send)
        finally:
            if scope["path"] not in _PROBES:
                logger.info(EVENT, **_event(scope, status, (finished_at or perf_counter()) - started_at, accumulator.totals))
            structlog.contextvars.clear_contextvars()
            _current.reset(token)


def _route_template(scope: Scope) -> str:
    """The template (``/api/v1/sessions/{session_id}``), so the dashboard groups by endpoint and not by session.

    FastAPI leaves the route in the scope without its ``include_router`` prefix, so the prefix is read from the path.
    """
    template = getattr(scope.get("route"), "path", None)
    if template is None:
        return UNMATCHED_ROUTE
    segments = scope["path"].split("/")
    return "/".join(segments[: len(segments) - template.count("/")]) + template


def _event(scope: Scope, status: int, seconds: float, totals: RequestMetrics) -> dict[str, Any]:
    fields = asdict(totals)
    stream_failed = fields.pop("stream_failed")
    return {
        "route": _route_template(scope),
        "method": scope["method"],
        "status": status,
        "failed": status >= 400 or stream_failed,
        "latency_ms": round(seconds * 1000, 1),
        **fields,
        "cost_usd": round(totals.cost_usd, 6),
    }
