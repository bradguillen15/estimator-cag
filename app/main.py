from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.config import settings
from app.dependencies import get_catalog, get_graph_deps, get_supervisor_deps
from app.embedding_pipeline.advanced_search_router import router as advanced_search_router
from app.embedding_pipeline.index_router import router as index_router
from app.embedding_pipeline.router import router as embeddings_router
from app.embedding_pipeline.search_router import router as search_router
from app.embedding_pipeline.task_hours_router import router as task_hours_router
from app.exceptions import (
    AttachmentError,
    InputRejectedError,
    IngestionJobNotFoundError,
    IngestionSourceNotFoundError,
    IngestionSourceNotIncludedError,
    LLMProviderError,
    PromptTemplateError,
    RetrievalError,
    SessionNotFoundError,
    UnknownPromptVersionError,
)
from app.logging_config import configure_logging
from app.observability import configure_logfire
from app.persistence.checkpointer import open_checkpointer
from app.security import ServiceTokenMiddleware
from app.routers import (
    agent_estimations,
    estimations,
    graph_estimations,
    health,
    ingestion,
    rag_estimations,
    sessions,
    supervisor_estimations,
)
from app.services.graph.build import build_graph
from app.services.graph.supervisor.build import build_supervisor_graph

configure_logging()

logger = structlog.get_logger()


async def _init_graphs(app: FastAPI, stack: AsyncExitStack) -> None:
    """Open ONE Postgres checkpointer and compile each enabled graph into ``app.state.graph`` / ``app.state.supervisor_graph``.

    Only when ``GRAPH_ENDPOINT_ENABLED`` or ``SUPERVISOR_ENDPOINT_ENABLED``: boot and tests never touch Postgres by default.
    Each graph is built in its own try/except, so one failing never takes the other (or the API) down: a failure is logged,
    its ``app.state`` attribute stays ``None`` and its endpoint answers 503. The checkpointer is only opened when at least one
    graph has its collaborators; both graphs share it (the supervisor's thread ids are namespaced ``s14:``).
    """
    app.state.graph = None
    app.state.supervisor_graph = None
    wanted: list[tuple[str, Any, Any]] = []
    if settings.graph_endpoint_enabled:
        wanted.append(("graph", get_graph_deps, build_graph))
    if settings.supervisor_endpoint_enabled:
        wanted.append(("supervisor", get_supervisor_deps, build_supervisor_graph))
    if not wanted:
        return

    ready: list[tuple[str, Any, Any]] = []
    for name, get_deps, build in wanted:
        try:
            deps = get_deps()
            if deps is None:
                raise RuntimeError("no OpenAI key: embeddings are unavailable")
            ready.append((name, deps, build))
        except Exception as exc:  # noqa: BLE001 - a missing key must not take the whole API down.
            logger.error(f"{name}_init_failed", error_type=type(exc).__name__, error=str(exc)[:400])
    if not ready:
        return

    try:
        checkpointer = await stack.enter_async_context(
            open_checkpointer(settings.database_url, settings.graph_checkpointer_connect_timeout)
        )
    except Exception as exc:  # noqa: BLE001 - a missing Postgres must not take the whole API down.
        for name, _, _ in ready:
            logger.error(f"{name}_init_failed", error_type=type(exc).__name__, error=str(exc)[:400])
        return
    for name, deps, build in ready:
        try:
            setattr(app.state, "graph" if name == "graph" else "supervisor_graph", build(deps, checkpointer))
            logger.info(f"{name}_ready")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{name}_init_failed", error_type=type(exc).__name__, error=str(exc)[:400])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the data catalog and (when enabled) build the estimation graph; neither can abort startup."""
    async with AsyncExitStack() as stack:
        try:
            catalog = get_catalog()
            logger.info(
                "catalog_loaded",
                version=catalog.version,
                sources=len(catalog.sources),
                included=len(catalog.included_sources()),
            )
        except Exception as exc:
            logger.error("catalog_load_failed", error=str(exc)[:400])
        await _init_graphs(app, stack)
        yield


app = FastAPI(
    lifespan=lifespan,
    title="Estimator CAG",
    description=(
        "Software project effort estimation with CAG (Cache-Augmented Generation). "
        "Takes a project description plus type, detail level, output format and response "
        "language, and returns a Markdown estimate guided by curated examples injected "
        "into the system prompt."
    ),
    version="0.1.0",
)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=str(uuid4()),
            endpoint=request.url.path,
        )
        try:
            return await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()


app.add_middleware(RequestContextMiddleware)
if settings.ai_service_token:
    # Added last = outermost: an unauthenticated request is rejected before any other middleware or route runs.
    app.add_middleware(ServiceTokenMiddleware, token=settings.ai_service_token)
configure_logfire(app)
app.include_router(health.router)
app.include_router(estimations.router, prefix="/api/v1")
app.include_router(rag_estimations.router, prefix="/api/v1")
app.include_router(agent_estimations.router, prefix="/api/v1")
app.include_router(graph_estimations.router, prefix="/api/v1")
app.include_router(supervisor_estimations.router, prefix="/api/v1")
app.include_router(sessions.router, prefix="/api/v1")
app.include_router(ingestion.router)
app.include_router(embeddings_router)
app.include_router(index_router)
app.include_router(search_router)
app.include_router(advanced_search_router)
app.include_router(task_hours_router)


# Domain error → HTTP status. Messages are client-safe; provider details stay in the logs.
@app.exception_handler(RequestValidationError)
async def _request_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Without the rejected value: a half emoji or a NaN cannot be written back as JSON and turned the 422 into a 500.
    return JSONResponse(status_code=422, content={"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]})


@app.exception_handler(PromptTemplateError)
async def _prompt_template_error(_: Request, exc: PromptTemplateError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(UnknownPromptVersionError)
async def _unknown_prompt_version_error(_: Request, exc: UnknownPromptVersionError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(InputRejectedError)
async def _input_rejected_error(_: Request, exc: InputRejectedError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(AttachmentError)
async def _attachment_error(_: Request, exc: AttachmentError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(SessionNotFoundError)
async def _session_not_found_error(_: Request, exc: SessionNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(IngestionSourceNotFoundError)
async def _ingestion_source_not_found(_: Request, exc: IngestionSourceNotFoundError) -> JSONResponse:
    detail = {"reason": exc.reason, "source_name": exc.source_name}
    return JSONResponse(status_code=404, content={"detail": detail})


@app.exception_handler(IngestionJobNotFoundError)
async def _ingestion_job_not_found(_: Request, exc: IngestionJobNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": {"reason": exc.reason, "job_id": str(exc.job_id)}})


@app.exception_handler(IngestionSourceNotIncludedError)
async def _ingestion_source_not_included(_: Request, exc: IngestionSourceNotIncludedError) -> JSONResponse:
    detail = {
        "reason": exc.reason,
        "source_name": exc.source_name,
        "decision": exc.decision,
        "decision_reason": exc.decision_reason,
    }
    return JSONResponse(status_code=400, content={"detail": detail})


@app.exception_handler(LLMProviderError)
async def _llm_provider_error(_: Request, exc: LLMProviderError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(RetrievalError)
async def _retrieval_error(_: Request, exc: RetrievalError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Built React UI (web/dist). Mounted last so /api, /health and /docs keep priority.
_WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
if _WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=_WEB_DIST, html=True), name="web")
