"""FastAPI dependency providers (``Depends``); override them in tests via ``dependency_overrides``."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache, partial
from typing import Annotated, Any

import structlog
from fastapi import Depends, File, Form, HTTPException, Query, UploadFile
from openai import OpenAI
from pydantic import BeforeValidator, StringConstraints
from sqlalchemy.orm import Session as DbSession
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.embedding_pipeline.advanced_pipeline import AdvancedRetriever, StageConfig
from app.embedding_pipeline.agent_retrieval import HistoricalTaskSearcher
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.index_service import CorpusIndexService
from app.embedding_pipeline.ingest_service import EmbeddingIngestService
from app.embedding_pipeline.reranker import CrossEncoderReranker
from app.embedding_pipeline.retriever import SemanticRetriever
from app.embedding_pipeline.task_hours import TaskHoursEstimator, distance_weighted_consensus
from app.exceptions import UnknownPromptVersionError
from app.persistence.database import (
    build_async_engine,
    build_async_session_factory,
    build_engine,
    build_session_factory,
    ping_database,
)
from app.persistence.repositories.chunks import PostgresChunkStore
from app.persistence.repositories.jobs import sql_jobs_scope
from app.persistence.repositories.mappings import PostgresMappingStore
from app.prompts.loader import PROMPT_VERSION, available_prompt_versions
from app.schemas.agent_estimation import AgentHoursRequest, AgentStructureRequest
from app.schemas.graph_estimation import GraphEstimateRequest
from app.schemas.rag_estimation import RagEstimateRequest
from app.schemas.supervisor_estimation import SupervisorEstimateRequest
from app.schemas.estimations import Audience, DetailLevel, EstimationRequest, OutputFormat, ProjectType
from app.services.attachments import MAX_ATTACHMENT_BYTES, Attachment, check_attachment_count
from app.services.cache.factory import get_response_cache
from app.services.cache.redis_cache import ping_redis
from app.services.cache.semantic import NoOpSemanticCache, SemanticCache, build_semantic_cache
from app.services.review_loop import ReviewLoop
from app.services.critic import Critic
from app.services.estimation_service import EstimationService, SessionTurn
from app.services.guardrails.input import InputGuardrails
from app.services.ingestion.catalog import DataCatalog, load_catalog
from app.services.ingestion.loaders import FileSystemLoader
from app.services.ingestion.orchestrator import IngestionService, JobsScope
from app.services.ingestion.parsers import ParserRegistry, default_registry
from app.services.ingestion.pii import ConsistentPseudonymizer, build_analyzer
from app.services.history_compression import HistoryCompressor
from app.services.agent.loop import EstimationAgent
from app.services.agent.phases import HoursRecoveryAgent, StructureAgent
from app.services.agent.tools import AgentTools, TaskHoursTools
from app.services.agent.wizard import AgentWizardService
from app.services.graph.agents.proposal import ProposalBuilder, build_proposal
from app.services.graph.deps import GraphDeps
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.store import InMemoryEstimateStore
from app.services.rag.estimator import RagEstimationService
from app.services.llm.base import LLMProvider, ModerationProvider
from app.services.llm.factory import (
    get_critic_provider,
    get_embedder,
    get_llm_provider,
    get_moderator,
    get_responses_provider,
)
from app.services.sessions import Session, SessionStore
from app.services.summarizer import ConversationSummarizer

logger = structlog.get_logger()


def get_readiness_checks() -> dict[str, tuple[Callable[[], None], bool]]:
    """``name -> (check, required)`` for ``GET /health/ready``. Redis only backs the caches, which degrade to a miss."""
    checks: dict[str, tuple[Callable[[], None], bool]] = {"postgres": (partial(ping_database, settings.database_url), True)}
    if settings.cache_enabled or settings.semantic_cache_enabled:
        checks["redis"] = (partial(ping_redis, settings.redis_url), False)
    return checks


@lru_cache
def get_chunker() -> JSONStructuralChunker:
    """Stateless structural chunker for the embedding pipeline (Session 7)."""
    return JSONStructuralChunker()


@lru_cache
def get_openai_embedder() -> OpenAIEmbedder | None:
    """OpenAI embedder for the embedding pipeline. ``None`` when no API key is
    configured; the router maps that to a 503. (Named apart from ``get_embedder``,
    the LiteLLM embedder of the semantic cache.)"""
    if not settings.openai_api_key:
        logger.warning("embedder_disabled", reason="no_openai_key")
        return None
    # max_retries=0: OpenAIEmbedder owns the rate-limit retries; the SDK's own 2 would multiply them.
    return OpenAIEmbedder(client=OpenAI(api_key=settings.openai_api_key, max_retries=0))


@lru_cache
def get_chunk_store() -> PostgresChunkStore:
    """pgvector store on the async engine (session 8); the engine connects lazily."""
    return PostgresChunkStore(build_async_session_factory(build_async_engine(settings.database_url)))


@lru_cache
def get_embedding_ingest_service() -> EmbeddingIngestService | None:
    """Chunk -> embed -> persist. ``None`` without an OpenAI key (like ``get_openai_embedder``); the router maps
    that to a 503."""
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    return EmbeddingIngestService(chunker=get_chunker(), embedder=embedder, store=get_chunk_store())


def get_corpus_index_service() -> CorpusIndexService | None:
    """Corpus expansion (session 11 live). ``None`` without an OpenAI key (the router maps it to a 503)."""
    ingest = get_embedding_ingest_service()
    if ingest is None:
        return None
    return CorpusIndexService(ingest, store=get_chunk_store(), jobs_scope=get_jobs_scope())


@lru_cache
def get_reranker() -> CrossEncoderReranker:
    """Cross-encoder reranker (session 10). Cheap to build: the model loads lazily on the first rerank."""
    return CrossEncoderReranker(settings.reranker_model)


@lru_cache
def get_semantic_retriever() -> SemanticRetriever | None:
    """Query side of the vector store; same ``None`` contract as the ingest service."""
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    return SemanticRetriever(
        embedder=embedder,
        store=get_chunk_store(),
        reranker=get_reranker(),
        default_mode=settings.search_mode,
        default_rerank=settings.rerank_enabled,
        recall_k=settings.rerank_recall_k,
        rerank_top_n=settings.rerank_top_n,
        rrf_k=settings.rrf_k,
    )

@lru_cache
def get_advanced_retriever() -> AdvancedRetriever | None:
    """Advanced multi-index pipeline (session 10 live); ``None`` without an OpenAI key (the router maps it to a 503).

    Without a usable LLM chain the router and the query transform are simply skipped (rules / direct query).
    """
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    try:
        provider = get_llm_provider(settings)
    except ValueError:
        logger.warning("advanced_search_llm_disabled", reason="config_error")
        provider = None
    return AdvancedRetriever(
        embedder=embedder,
        store=get_chunk_store(),
        defaults=StageConfig.from_settings(settings),
        provider=provider,
        reranker=get_reranker(),
    )


@lru_cache
def get_rag_retriever() -> SemanticRetriever | None:
    """Retriever for the RAG estimate: vector + rerank (config C)."""
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    return SemanticRetriever(
        embedder=embedder,
        store=get_chunk_store(),
        reranker=get_reranker(),
        default_mode="vector",
        default_rerank=True,
        recall_k=max(settings.rerank_recall_k, settings.rag_retrieval_k),
        rerank_top_n=20,  # the largest k a caller may ask for (RagEstimateRequest.k, AGENT_SEARCH_K); each caller cuts to its own k
        rrf_k=settings.rrf_k,
    )


@lru_cache
def get_rag_estimation_service() -> RagEstimationService | None:
    """RAG estimate use case; ``None`` without an OpenAI key (the router maps it to a 503)."""
    retriever = get_rag_retriever()
    if retriever is None:
        return None
    return RagEstimationService(
        retriever=retriever,
        provider=get_llm_provider(settings),
        default_k=settings.rag_retrieval_k,
        prompt_version=settings.rag_prompt_version,
        augmentation_enabled=settings.augmentation_enabled,
        augmentation_compress=settings.augmentation_compress,
        augmentation_reorder=settings.augmentation_reorder,
        hallucination_gate_enabled=settings.hallucination_gate_enabled,
        hallucination_judge_model=settings.hallucination_judge_model,
        hallucination_numeric_tolerance=settings.hallucination_numeric_tolerance,
    )


def get_estimation_agent() -> EstimationAgent | None:
    """Session 12 agent: Responses provider + tools over the RAG retriever (vector + rerank). Not cached: cheap to build.

    ``None`` without an OpenAI key (no embeddings, no Responses API); a bad ``AGENT_MODEL`` raises ``ValueError``.
    """
    retriever = get_rag_retriever()
    if retriever is None:
        return None
    return EstimationAgent(
        get_responses_provider(settings),
        AgentTools(retriever, search_k=settings.agent_search_k),
        model=settings.agent_model,
        reasoning_effort=settings.agent_reasoning_effort,
        max_iterations=settings.agent_max_iterations,
    )


def require_agent_endpoint() -> None:
    """Gate of ``/estimate/agent/*``: a billed agent loop with no auth here, so it answers 404 unless ``AGENT_ENDPOINT_ENABLED``."""
    if not settings.agent_endpoint_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


def require_graph_endpoint() -> None:
    """Gate of ``/estimate/graph``: billed LLM calls with no auth here, so it answers 404 unless ``GRAPH_ENDPOINT_ENABLED``."""
    if not settings.graph_endpoint_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


def get_graph_deps() -> GraphDeps | None:
    """Collaborators of the estimation graph nodes; ``None`` without an OpenAI key (no embeddings), so the graph is not built."""
    estimator = get_task_hours_estimator()
    phases = _get_agent_phases()
    if estimator is None or phases is None:
        return None
    structure_agent, recovery_agent = phases
    return GraphDeps(
        provider=get_llm_provider(settings),
        structure_agent=structure_agent,
        recovery_agent=recovery_agent,
        hours_estimator=estimator,
        classifier_model=settings.graph_classifier_model,
        analysis_model=settings.graph_analysis_model,
        proposal_model=settings.graph_proposal_model,
        proposal_enabled=settings.graph_proposal_enabled,
        effort_by_complexity=settings.graph_structure_effort_by_complexity,
        min_reliability=settings.agent_recovery_min_reliability,
        contradiction_threshold=settings.synthesis_contradiction_threshold if settings.synthesis_enabled else None,
        retry_max_attempts=settings.graph_retry_max_attempts,
        retry_initial_interval=settings.graph_retry_initial_interval,
        node_timeout_seconds=settings.graph_node_timeout_seconds,
    )


def require_supervisor_endpoint() -> None:
    """Gate of ``/estimate/supervisor``: billed LLM calls with no auth here, so it answers 404 unless ``SUPERVISOR_ENDPOINT_ENABLED``."""
    if not settings.supervisor_endpoint_enabled:
        raise HTTPException(status_code=404, detail="Not Found")


@lru_cache
def get_estimate_store() -> InMemoryEstimateStore:
    """The process-wide write target of the persistence agent (in-process; a durable store would replace it here)."""
    return InMemoryEstimateStore()


def get_supervisor_deps() -> SupervisorDeps | None:
    """Collaborators of the supervisor graph: the structured LLM provider and the session 12 ``AgentTools`` over the RAG
    retriever. ``None`` without an OpenAI key (no embeddings), so the graph is not built."""
    retriever = get_rag_retriever()
    if retriever is None:
        return None
    return SupervisorDeps(
        provider=get_llm_provider(settings),
        tools=AgentTools(retriever, search_k=settings.agent_search_k),
        router_model=settings.supervisor_router_model,
        extraction_model=settings.supervisor_extraction_model,
        max_steps=settings.supervisor_max_steps,
        confidence_threshold=settings.supervisor_confidence_threshold,
        min_grounded_ratio=settings.supervisor_min_grounded_ratio,
        privilege_strict=settings.supervisor_privilege_strict,
        audit_args_preview_chars=settings.supervisor_audit_args_preview_chars,
        competition_enabled=settings.supervisor_competition_enabled,
        divergence_penalty=settings.supervisor_divergence_penalty,
        persistence_enabled=settings.supervisor_persistence_enabled,
        store=get_estimate_store() if settings.supervisor_persistence_enabled else None,
        retry_max_attempts=settings.graph_retry_max_attempts,
        retry_initial_interval=settings.graph_retry_initial_interval,
        node_timeout_seconds=settings.graph_node_timeout_seconds,
    )


def get_proposal_builder() -> ProposalBuilder:
    """The stateless proposal writer of ``POST /estimate/graph/{id}/proposal``: the graph's ``build_proposal`` with the
    configured provider and model bound (no OpenAI key needed: it is one structured call through LiteLLM)."""
    return partial(build_proposal, get_llm_provider(settings), settings.graph_proposal_model)


def _get_agent_phases() -> tuple[StructureAgent, HoursRecoveryAgent] | None:
    """The session 12 structure and recovery agents over the Responses provider; ``None`` without an OpenAI key.

    Shared by the wizard service and the estimation graph. A bad ``AGENT_MODEL`` raises ``ValueError``.
    """
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    provider = get_responses_provider(settings)
    search = HistoricalTaskSearcher(
        embedder=embedder,
        store=get_chunk_store(),
        top_k=settings.agent_search_k,
        distance_threshold=settings.agent_search_distance_threshold,
    )
    return (
        StructureAgent(provider, model=settings.agent_model, reasoning_effort=settings.agent_reasoning_effort),
        HoursRecoveryAgent(
            provider,
            TaskHoursTools(search, distance_weighted_consensus),
            model=settings.agent_model,
            reasoning_effort=settings.agent_reasoning_effort,
            max_iterations=settings.agent_max_iterations,
        ),
    )


def get_agent_wizard_service() -> AgentWizardService | None:
    """Wizard agent use cases: Responses provider + deterministic baseline + historical-task search.

    ``None`` without an OpenAI key (no embeddings, no Responses API); a bad ``AGENT_MODEL`` raises ``ValueError``.
    """
    baseline = get_task_hours_estimator()
    phases = _get_agent_phases()
    if baseline is None or phases is None:
        return None
    structure_agent, recovery_agent = phases
    return AgentWizardService(
        structure_agent=structure_agent,
        recovery_agent=recovery_agent,
        baseline=baseline,
        min_reliability=settings.agent_recovery_min_reliability,
        contradiction_threshold=settings.synthesis_contradiction_threshold if settings.synthesis_enabled else None,
    )


def get_task_hours_estimator() -> TaskHoursEstimator | None:
    """Task-level hours estimator; ``None`` without an OpenAI key (the router maps it to a 503)."""
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    return TaskHoursEstimator(
        embedder=embedder,
        store=get_chunk_store(),
        top_k=settings.task_hours_top_k,
        distance_threshold=settings.task_hours_distance_threshold,
        synthesis_enabled=settings.synthesis_enabled,
        contradiction_threshold=settings.synthesis_contradiction_threshold,
    )


def _get_semantic_cache() -> SemanticCache:
    if not settings.semantic_cache_enabled:
        return NoOpSemanticCache()
    try:
        embedder = get_embedder(settings)
    except ValueError:
        # Optional feature: a bad embedding config degrades to "no semantic cache", not a 500 per request.
        logger.warning("semantic_cache_disabled", reason="config_error")
        return NoOpSemanticCache()
    return build_semantic_cache(settings, embedder, settings.llm_models)


def _get_moderator() -> ModerationProvider | None:
    try:
        return get_moderator(settings)
    except ValueError:
        # Optional feature: a missing key degrades to "no moderation", not a 500 per request.
        logger.warning("moderation_disabled", reason="config_error")
        return None


def _get_critic_provider(default: LLMProvider) -> LLMProvider:
    try:
        return get_critic_provider(settings) or default
    except ValueError:
        # Optional feature: a bad CRITIC_MODEL degrades to "reuse the main chain", not a 500 per request.
        logger.warning("critic_model_ignored", reason="config_error")
        return default


@lru_cache
def get_estimation_service() -> EstimationService:
    provider = get_llm_provider(settings)
    return EstimationService(
        provider=provider,
        guardrails=InputGuardrails(moderator=_get_moderator()),
        cache=get_response_cache(settings),
        semantic_cache=_get_semantic_cache(),
        cache_models=tuple(settings.llm_models),
        history_compressor=HistoryCompressor(ConversationSummarizer(provider, settings.session_summary_max_chars)),
        critic=Critic(_get_critic_provider(provider)),
        review_loop=ReviewLoop(settings.review_max_iterations),
    )


@lru_cache
def get_session_store() -> SessionStore:
    """One store per process: ``lru_cache`` makes this the process-local session dict."""
    return SessionStore(max_turns=settings.session_max_turns, max_anchors=settings.session_max_anchors)


def get_session(session_id: str, store: Annotated[SessionStore, Depends(get_session_store)]) -> Session:
    """The session named in the path; ``SessionNotFoundError`` (HTTP 404) before any other work."""
    return store.get(session_id)


def get_prompt_version(
    prompt_version: Annotated[
        str | None,
        Query(description="Prompt version to run (a folder under app/prompts/estimation/). Defaults to the active one."),
    ] = None,
) -> str:
    """The effective prompt version; unknown or malformed values are an HTTP 422 before any other work.

    Checked against the versions found on disk, so values such as ``../x`` never reach the loader.
    """
    if prompt_version is None:
        return PROMPT_VERSION
    if prompt_version not in available_prompt_versions():
        available = ", ".join(available_prompt_versions())
        raise UnknownPromptVersionError(
            f"Versión de prompt desconocida: usa una de {available}."
        )
    return prompt_version


def get_safe_request(
    body: EstimationRequest,
    service: Annotated[EstimationService, Depends(get_estimation_service)],
    _prompt_version: Annotated[str, Depends(get_prompt_version)],
) -> EstimationRequest:
    """The request after the input guardrails.

    A dependency runs before the endpoint (and before any streaming response starts), so a
    rejection is a plain HTTP 400 on both ``/estimate`` and ``/estimate/stream``. The prompt
    version is validated first, so an invalid one never reaches the guardrails.
    """
    return service.prepare(body)


@lru_cache
def _get_input_guardrails() -> InputGuardrails:
    return InputGuardrails(moderator=_get_moderator())


def get_safe_rag_request(body: RagEstimateRequest) -> RagEstimateRequest:
    """The RAG request after the input guardrails (rejection = HTTP 400 before the handler runs)."""
    return body.model_copy(update={"description": _get_input_guardrails().check(body.description)})


def _guard_persona(persona: str | None) -> str | None:
    return _get_input_guardrails().check(persona) if persona and persona.strip() else persona


def get_safe_graph_request(body: GraphEstimateRequest) -> GraphEstimateRequest:
    """The graph request after the input guardrails on the transcript (rejection = HTTP 400)."""
    return body.model_copy(update={"transcript": _get_input_guardrails().check(body.transcript)})


def guard_modules(modules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A human-edited module tree after the input guardrails: its texts reach the agents' prompts (rejection = HTTP 400)."""
    check = _get_input_guardrails().check

    def clean(node: dict[str, Any]) -> dict[str, Any]:
        return {**node, **{key: check(node[key]) for key in ("name", "description") if node.get(key)}}

    return [{**clean(m), "tasks": [clean(t) for t in m.get("tasks") or []]} for m in modules]


def get_safe_supervisor_request(body: SupervisorEstimateRequest) -> SupervisorEstimateRequest:
    """The supervisor request after the input guardrails on the transcript (rejection = HTTP 400)."""
    return body.model_copy(update={"transcript": _get_input_guardrails().check(body.transcript)})


def get_safe_agent_structure_request(body: AgentStructureRequest) -> AgentStructureRequest:
    """The structure request after the input guardrails on the brief and the persona (rejection = HTTP 400)."""
    guardrails = _get_input_guardrails()
    return body.model_copy(update={"description": guardrails.check(body.description), "persona": _guard_persona(body.persona)})


def get_safe_agent_hours_request(body: AgentHoursRequest) -> AgentHoursRequest:
    """The hours request after the input guardrails on the persona and every module/task text (rejection = HTTP 400).

    Those texts reach the agent's prompt, so an instruction hidden in a task description is rejected like in a brief.
    """
    guardrails = _get_input_guardrails()
    modules = [
        module.model_copy(
            update={
                "name": guardrails.check(module.name),
                "tasks": [
                    task.model_copy(
                        update={
                            "name": guardrails.check(task.name),
                            "description": guardrails.check(task.description) if task.description else task.description,
                        }
                    )
                    for task in module.tasks
                ],
            }
        )
        for module in body.modules
    ]
    return body.model_copy(update={"modules": modules, "persona": _guard_persona(body.persona)})


def get_safe_session_request(
    _session: Annotated[Session, Depends(get_session)],
    # Browsers send every line break of a form as CRLF: count it as the one character the user typed.
    transcript: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=20, max_length=20000),
        BeforeValidator(lambda value: value.replace("\r\n", "\n")),  # after the constraints, or they stop stripping
        Form(),
    ],
    project_type: Annotated[ProjectType, Form()],
    detail_level: Annotated[DetailLevel, Form()],
    output_format: Annotated[OutputFormat, Form()],
    service: Annotated[EstimationService, Depends(get_estimation_service)],
    _prompt_version: Annotated[str, Depends(get_prompt_version)],
    language: Annotated[str | None, Form()] = None,
    audience: Annotated[Audience | None, Form(description="Explicit audience tier; omit to infer it.")] = None,
    attachments: Annotated[list[UploadFile] | None, File(description="PDF or Word (.docx) files.")] = None,
) -> SessionTurn:
    """The multipart request (transcript + attachments) after extraction and the input guardrails.

    Same contract as ``get_safe_request``: an unknown session (404), an unusable attachment or a
    guardrail rejection (400) all happen before the endpoint runs. The guardrails see the
    transcript *and* the attachment text, so an instruction hidden in a PDF is rejected too.
    """
    request = EstimationRequest.model_validate(
        {
            "description": transcript,
            "project_type": project_type,
            "detail_level": detail_level,
            "output_format": output_format,
            "language": language,
            "audience": audience,
        }
    )
    uploads = attachments or []
    check_attachment_count(len(uploads))  # before reading any upload stream
    files = [
        # Read one byte past the limit: enough to reject an oversized file without loading it all.
        Attachment(filename=upload.filename or "adjunto", content=upload.file.read(MAX_ATTACHMENT_BYTES + 1))
        for upload in uploads
    ]
    return service.prepare_session_turn(request, files)


# --- Ingestion (Session 6). Nothing below touches the DB, spaCy or disk at import time. ---


@lru_cache
def get_catalog() -> DataCatalog:
    return load_catalog(settings.catalog_path)


@lru_cache
def get_filesystem_loader() -> FileSystemLoader:
    return FileSystemLoader(settings.ingestion_data_root)


@lru_cache
def get_parser_registry() -> ParserRegistry:
    return default_registry()


@lru_cache
def get_db_session_factory() -> sessionmaker[DbSession]:
    """Engine + session factory, built on first use (the engine itself connects lazily)."""
    return build_session_factory(build_engine(settings.database_url))


@lru_cache
def get_jobs_scope() -> JobsScope:
    """Unit of work for jobs: every ``with scope()`` gets its own session, so background runs never share a request session."""
    return sql_jobs_scope(get_db_session_factory())


def get_ingestion_service(
    catalog: Annotated[DataCatalog, Depends(get_catalog)],
    loader: Annotated[FileSystemLoader, Depends(get_filesystem_loader)],
    registry: Annotated[ParserRegistry, Depends(get_parser_registry)],
    jobs_scope: Annotated[JobsScope, Depends(get_jobs_scope)],
) -> IngestionService:
    return IngestionService(catalog=catalog, loader=loader, registry=registry, jobs_scope=jobs_scope)


@contextmanager
def build_pseudonymizer() -> Iterator[ConsistentPseudonymizer]:
    """Pseudonymizer backed by Postgres mappings, for the PII step of the pipeline.

    No endpoint uses it yet. It is a context manager because the mapping store needs an open DB
    session for as long as the pseudonymizer is used; loading the spaCy model happens here, not at import.
    """
    session = get_db_session_factory()()
    try:
        yield ConsistentPseudonymizer(
            analyzer=build_analyzer(settings.presidio_spacy_model),
            mapping_store=PostgresMappingStore(session),
            salt=settings.pseudonym_hash_salt,
            faker_locale=settings.pseudonym_faker_locale,
        )
    finally:
        session.close()
