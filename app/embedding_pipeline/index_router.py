"""HTTP layer for corpus expansion (session 11 live), same no-``/api/v1`` convention as the other embedding routers.

* ``POST /embeddings/index/runs``      add a batch of NEW budgets; 202 + ``job_id``, indexed in a background task.
* ``GET  /embeddings/index/jobs/{id}`` poll the job (documents processed, status).
* ``GET  /embeddings/index/stats``     per-collection size and whether each has its HNSW index.

Thin: the loop, the job lifecycle and the stats live in ``CorpusIndexService``.
"""

from __future__ import annotations

import uuid

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.dependencies import get_corpus_index_service
from app.embedding_pipeline.index_service import CorpusIndexService
from app.embedding_pipeline.schemas import CorpusStats, IndexJobView, IndexRunRequest, IndexRunResponse

log = structlog.get_logger()

router = APIRouter(prefix="/embeddings/index", tags=["corpus-index"])


def _require(service: CorpusIndexService | None) -> CorpusIndexService:
    if service is None:
        # No OPENAI_API_KEY configured. Generic message to the client, detail logged.
        log.error("corpus_index_unavailable", reason="embedder_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")
    return service


@router.post("/runs", response_model=IndexRunResponse, status_code=202)
async def create_index_run(
    request: IndexRunRequest,
    background: BackgroundTasks,
    service: CorpusIndexService | None = Depends(get_corpus_index_service),
) -> IndexRunResponse:
    service = _require(service)
    job = await service.start_run()
    background.add_task(service.run_job, job.job_id, request.documents, request.document_type)
    log.info("corpus_index_run_created", job_id=str(job.job_id), documents_total=len(request.documents))
    return IndexRunResponse(job_id=job.job_id, documents_total=len(request.documents), status=job.status)


@router.get("/jobs/{job_id}", response_model=IndexJobView)
async def get_index_job(
    job_id: uuid.UUID, service: CorpusIndexService | None = Depends(get_corpus_index_service)
) -> IndexJobView:
    job = await _require(service).get_job(job_id)
    return IndexJobView(
        job_id=job.job_id,
        status=job.status,
        documents_processed=job.documents_count,
        error_message=job.error_message,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@router.get("/stats", response_model=CorpusStats)
async def get_corpus_stats(service: CorpusIndexService | None = Depends(get_corpus_index_service)) -> CorpusStats:
    return await _require(service).stats()
