from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_rag_estimation_service, get_safe_rag_request
from app.schemas.rag_estimation import RagEstimateRequest, RagEstimateResponse
from app.services.rag.estimator import RagEstimationService

logger = structlog.get_logger()

router = APIRouter(tags=["rag-estimation"])

# The request after the input guardrails (a rejection is an HTTP 400 before the handler runs).
SafeRagRequest = Annotated[RagEstimateRequest, Depends(get_safe_rag_request)]


# Domain errors (LLMProviderError -> 502, RetrievalError -> 502, ...) are mapped by the handlers in main.py.
@router.post("/estimate/rag", response_model=RagEstimateResponse)
async def create_rag_estimate(
    body: SafeRagRequest,
    service: Annotated[RagEstimationService | None, Depends(get_rag_estimation_service)],
) -> RagEstimateResponse:
    """Structured estimate grounded in retrieved historical budget chunks (vector + rerank)."""
    if service is None:
        # No OPENAI_API_KEY: the embedder cannot be built.
        logger.error("rag_estimate_failed", reason="retriever_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")
    return await service.estimate(body.description, body.k)
