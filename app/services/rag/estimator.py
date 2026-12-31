"""RAG estimation use case (session 11): retrieve -> assemble -> structured generation.

Retrieval is injected (anything with ``SemanticRetriever.search``'s shape) and runs as configuration C (vector +
cross-encoder rerank). When nothing is retrieved the policy response is returned WITHOUT calling the LLM (no sources,
nothing to ground on); otherwise the model may still declare insufficient context itself. Knows nothing about HTTP.
"""

from __future__ import annotations

import asyncio
from typing import Protocol

import structlog

from app.embedding_pipeline.schemas import SearchHit, SearchResponse
from app.exceptions import RetrievalError
from app.prompts.loader import RAG_PROMPT_VERSION, render_rag_prompt
from app.schemas.rag_estimation import HallucinationReport, RagEstimate, RagEstimateResponse
from app.services.llm.base import StructuredLLMProvider
from app.services.rag.augmentation import augment_hits
from app.services.rag.citations import verify_citations
from app.services.rag.context_assembler import assemble_context
from app.services.rag.hallucination import gate_estimate

log = structlog.get_logger()

_NO_CONTEXT_REASON = "No relevant historical budgets were retrieved for this project."


class _Retriever(Protocol):
    async def search(self, *, query: str, k: int, mode: str | None = None, rerank: bool | None = None) -> SearchResponse: ...


def insufficient_estimate(reason: str) -> RagEstimate:
    """The canonical no-numbers answer."""
    return RagEstimate(
        summary="There is not enough historical context to estimate this project.",
        line_items=[],
        total_hours=None,
        confidence="insufficient",
        assumptions=[],
        insufficient_context=True,
        insufficient_reason=reason,
    )


class RagEstimationService:
    def __init__(
        self,
        *,
        retriever: _Retriever,
        provider: StructuredLLMProvider,
        default_k: int = 8,
        prompt_version: str = RAG_PROMPT_VERSION,
        augmentation_enabled: bool = False,
        augmentation_compress: bool = True,
        augmentation_reorder: bool = True,
        hallucination_gate_enabled: bool = False,
        hallucination_judge_model: str = "openai/gpt-4o-mini",
        hallucination_numeric_tolerance: float = 0.5,
    ) -> None:
        self._retriever = retriever
        self._provider = provider
        self._default_k = default_k
        self._prompt_version = prompt_version
        self._augmentation_enabled = augmentation_enabled
        self._augmentation_compress = augmentation_compress
        self._augmentation_reorder = augmentation_reorder
        self._gate_enabled = hallucination_gate_enabled
        self._judge_model = hallucination_judge_model
        self._numeric_tolerance = hallucination_numeric_tolerance

    async def estimate(self, description: str, k: int | None = None) -> RagEstimateResponse:
        """``description`` must already have passed the input guardrails. Raises ``RetrievalError`` / ``LLMProviderError``."""
        try:
            retrieved = await self._retriever.search(query=description, k=k or self._default_k, mode="vector", rerank=True)
        except Exception as exc:  # noqa: BLE001 — embeddings, database or reranker failures: details stay in the log.
            log.error("rag_retrieval_failed", error_type=type(exc).__name__, error=str(exc)[:300])
            raise RetrievalError("No se pudo recuperar el contexto histórico.") from exc

        hits = retrieved.results[: k or self._default_k]
        if self._augmentation_enabled:
            hits = augment_hits(hits, compress=self._augmentation_compress, reorder=self._augmentation_reorder)
        context = assemble_context(hits)
        gate_report: HallucinationReport | None = None
        if not context.chunk_ids:
            log.info("rag_estimate_no_context")
            estimate = insufficient_estimate(_NO_CONTEXT_REASON)
        else:
            system, user = render_rag_prompt(description, context.block, self._prompt_version)
            estimate = await asyncio.to_thread(self._provider.complete_structured, system, user, RagEstimate)
            estimate = _with_computed_total(estimate)
            if self._gate_enabled:
                estimate, gate_report = await self._gate(estimate, hits)
        report = verify_citations(estimate, context.chunk_ids)
        # The request id is bound by the request middleware; it is repeated as an explicit field so the event is
        # self-contained when the context vars are not configured (scripts, tests).
        request_id = structlog.contextvars.get_contextvars().get("request_id")
        emit = log.warning if report.dangling else log.info
        emit(
            "rag_citations_verified",
            request_id=request_id,
            lines=report.total_lines,
            grounded=report.grounded,
            dangling=report.dangling,
            insufficient=report.insufficient,
            dangling_citations=[d.model_dump() for d in report.dangling_citations],
        )
        log.info(
            "rag_estimate_done",
            chunks=len(context.chunk_ids),
            confidence=estimate.confidence,
            insufficient=estimate.insufficient_context,
        )
        return RagEstimateResponse(
            estimate=estimate,
            prompt_version=self._prompt_version,
            retrieved_chunk_ids=list(context.chunk_ids),
            context=list(context.refs),
            citation_report=report,
            hallucination_report=gate_report,
        )

    async def _gate(self, estimate: RagEstimate, hits: list[SearchHit]) -> tuple[RagEstimate, HallucinationReport | None]:
        """Runs the semantic gate; any degraded line lowers a high/medium confidence to ``low``."""
        if not any(line.grounded for line in estimate.line_items):
            return estimate, None
        report = await gate_estimate(
            estimate,
            hits,
            provider=self._provider,
            judge_model=self._judge_model,
            tolerance=self._numeric_tolerance,
        )
        log.info(
            "rag_hallucination_gate",
            lines=report.total_lines,
            grounded=report.grounded_lines,
            degraded=report.degraded_lines,
            judge_used=report.judge_used,
        )
        if report.has_degraded and estimate.confidence in ("high", "medium"):
            estimate = estimate.model_copy(update={"confidence": "low"})
        return estimate, report


def _with_computed_total(estimate: RagEstimate) -> RagEstimate:
    """The total is derived, not trusted: the model's arithmetic is replaced by the sum of its grounded lines (ungrounded lines carry no hours)."""
    if estimate.insufficient_context:
        return estimate
    computed = round(sum(line.hours or 0.0 for line in estimate.line_items), 2)
    if estimate.total_hours is not None and abs(estimate.total_hours - computed) > 0.01:
        log.warning("rag_total_corrected", model_total=estimate.total_hours, computed=computed)
    return estimate.model_copy(update={"total_hours": computed})
