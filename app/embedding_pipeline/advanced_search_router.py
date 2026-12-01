"""HTTP layer for the advanced multi-index search (session 10 live): ``POST /search/advanced``.

Same mounting style as ``/search`` (no ``/api/v1``, AGENTS §7 #12). No auth or rate limiter yet. Validation lives in
``AdvancedSearchRequest`` (422); the response also explains HOW the hits were obtained.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_advanced_retriever
from app.embedding_pipeline.advanced_pipeline import AdvancedRetriever
from app.embedding_pipeline.collections import HardFilters
from app.embedding_pipeline.retriever import RerankerUnavailableError
from app.embedding_pipeline.schemas import (
    AdvancedSearchRequest,
    AdvancedSearchResponse,
    RoutingInfo,
    StagesInfo,
    SubQueryInfo,
)

log = structlog.get_logger()

router = APIRouter(tags=["search"])


@router.post("/search/advanced", response_model=AdvancedSearchResponse)
async def search_advanced(
    request: AdvancedSearchRequest,
    retriever: AdvancedRetriever | None = Depends(get_advanced_retriever),
) -> AdvancedSearchResponse:
    """Route -> transform -> per-collection recall -> fuse -> rerank -> temporal decay; every stage switchable."""
    if retriever is None:
        log.error("advanced_search_failed", reason="retriever_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")

    stages = retriever.defaults.with_overrides(
        top_k=request.k,
        mode=request.mode,
        rerank=request.rerank,
        routing_enabled=request.routing_enabled,
        query_transform_enabled=request.query_transform_enabled,
        temporal_decay_enabled=request.temporal_decay_enabled,
    )
    filters = HardFilters(
        technologies=tuple(request.technologies or ()),
        sectors=tuple(request.sectors or ()),
        min_date=request.min_date,
        version=request.doc_version,
    )
    try:
        outcome, search_time_ms = await retriever.search(
            query=request.query, stages=stages, explicit_collections=request.collections, hard_filters=filters
        )
    except RerankerUnavailableError as exc:
        log.error("advanced_search_failed", reason="reranker_unavailable")
        raise HTTPException(status_code=500, detail="Reranking is not available.") from exc
    except Exception as exc:  # noqa: BLE001 — embeddings-API or database failures become a 500.
        log.error("advanced_search_failed", reason="search_error", error_type=type(exc).__name__, error=str(exc)[:300])
        raise HTTPException(status_code=500, detail="Failed to run the advanced search.") from exc

    return AdvancedSearchResponse(
        query=request.query,
        k=request.k,
        stages=StagesInfo(
            mode=stages.mode,
            rerank=stages.rerank,
            routing=stages.routing_enabled,
            query_transform=stages.query_transform_enabled,
            temporal_decay=stages.temporal_decay_enabled,
        ),
        routing=RoutingInfo(
            level=outcome.routing.level, targets=outcome.routing.targets, reason=outcome.routing.reason
        ),
        technique=outcome.technique,
        subqueries=[SubQueryInfo(topic=sq.topic, query=sq.query) for sq in outcome.subqueries],
        cardinality=outcome.cardinality,
        ignored_filters=outcome.ignored_filters,
        search_time_ms=search_time_ms,
        results=outcome.hits,
    )
