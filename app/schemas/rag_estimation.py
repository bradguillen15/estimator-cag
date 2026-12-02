"""Contracts of the RAG estimate (session 11): the structured LLM output and the HTTP request/response.

``RagEstimate`` is sent to the provider as a strict JSON schema, so it avoids what strict mode rejects: no free dicts,
no defaults (every field is required; "nothing" is an explicit ``null`` or an empty list) and no numeric bound keywords
(non-negativity is checked by validators, which do not change the schema).

Insufficient-context policy: when the retrieved sources cannot support an estimate the model sets
``insufficient_context=true`` with a reason, leaves ``line_items`` empty and ``total_hours`` null. Numbers are never
invented to fill the gap. The same policy applies per line: a component the sources do not support is kept with
``grounded=false``, null hours and no sources (session 11 line-level citations).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Confidence = Literal["high", "medium", "low", "insufficient"]


class SourceReference(BaseModel):
    """A citation: the chunk a line item was derived from and the verbatim quote that supports it."""

    chunk_id: int = Field(description="chunk_id of the <source> element the evidence comes from.")
    document_id: int = Field(description="document_id of that same <source> element.")
    evidence: str = Field(description="Verbatim quote copied from the chunk that supports the hours.")

    @field_validator("evidence")
    @classmethod
    def _evidence_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("evidence must not be blank")
        return value


class RagEstimateLine(BaseModel):
    """One estimated component with its citations.

    Integrity (checked by the validator below, so the schema stays strict-friendly):
    ``grounded=true`` needs hours and at least one source; ``grounded=false`` means the sources do not support the
    component, so ``hours`` is null and ``sources`` is empty. Hours are never invented for an ungrounded line.
    """

    component: str = Field(description="Short name of the component or task.")
    hours: float | None = Field(description="Hours derived from the sources; null when grounded is false.")
    rationale: str = Field(description="How the hours were derived from the sources (or why none could be).")
    grounded: bool = Field(description="True when at least one retrieved chunk supports this line.")
    sources: list[SourceReference] = Field(description="Citations backing the line; empty when grounded is false.")

    @field_validator("hours")
    @classmethod
    def _non_negative(cls, value: float | None) -> float | None:
        if value is not None and value < 0:
            raise ValueError("hours must be >= 0")
        return value

    @model_validator(mode="after")
    def _grounding_is_coherent(self) -> RagEstimateLine:
        if self.grounded:
            if not self.sources:
                raise ValueError("a grounded line must cite at least one source")
            if self.hours is None:
                raise ValueError("a grounded line needs hours")
        else:
            if self.sources:
                raise ValueError("an ungrounded line must not cite sources")
            if self.hours is not None:
                raise ValueError("an ungrounded line must not carry hours (never invent numbers)")
        return self


class RagEstimate(BaseModel):
    """The structured estimate the model returns."""

    summary: str = Field(description="Two or three sentences summarising the estimate.")
    line_items: list[RagEstimateLine] = Field(description="Estimated components; empty when context is insufficient.")
    total_hours: float | None = Field(description="Sum of the grounded line hours; null when context is insufficient.")
    confidence: Confidence = Field(description="How well the sources match the project.")
    assumptions: list[str] = Field(description="Assumptions and scope without a historical analog; may be empty.")
    insufficient_context: bool = Field(description="True when the sources cannot support an estimate.")
    insufficient_reason: str | None = Field(description="What is missing; required when insufficient_context is true.")

    @model_validator(mode="after")
    def _coherent(self) -> RagEstimate:
        if self.insufficient_context:
            if self.line_items or self.total_hours is not None:
                raise ValueError("insufficient_context requires no line items and a null total")
            if not (self.insufficient_reason and self.insufficient_reason.strip()):
                raise ValueError("insufficient_context requires an insufficient_reason")
            if self.confidence != "insufficient":
                raise ValueError("insufficient_context requires confidence 'insufficient'")
        else:
            if self.confidence == "insufficient":
                raise ValueError("confidence 'insufficient' requires insufficient_context")
            if not self.line_items or self.total_hours is None:
                raise ValueError("a sufficient estimate needs line items and a total")
            if not any(line.grounded for line in self.line_items):
                raise ValueError("a sufficient estimate needs at least one grounded line; otherwise declare insufficient context")
        return self


class RagEstimateRequest(BaseModel):
    description: str = Field(min_length=20, max_length=20000, description="Project description or meeting transcript.")
    k: int | None = Field(
        default=None, ge=1, le=20, description="Chunks to put in the context; omitted = the RAG_RETRIEVAL_K setting."
    )


class ContextChunkRef(BaseModel):
    """A chunk that was given to the model (ids only; the text is not echoed back)."""

    chunk_id: int
    document_id: int
    budget_id: str | None = None
    chunk_type: str


class DanglingCitation(BaseModel):
    """A grounded line citing chunk ids that were never in the model's context."""

    line_index: int = Field(description="Zero-based position of the line in estimate.line_items.")
    component: str
    chunk_ids: list[int] = Field(description="The cited chunk ids that are not in retrieved_chunk_ids.")


class CitationReport(BaseModel):
    """Programmatic check of every line's citations against the retrieved context (``verify_citations``)."""

    total_lines: int
    grounded: int = Field(description="Lines whose cited chunks were all retrieved.")
    dangling: int = Field(description="Lines citing at least one chunk id that was not retrieved.")
    insufficient: int = Field(description="Lines the model itself declared ungrounded (no sources, no hours).")
    dangling_citations: list[DanglingCitation] = Field(description="Which lines and which chunk ids dangle.")


class LineVerdict(BaseModel):
    """Strict-judge verdict for one line. Sent to the provider as a strict schema, so every field is required."""

    line_index: int = Field(description="Zero-based position of the line, echoed from the request.")
    component: str = Field(description="The line's component name, echoed from the request.")
    entailed: bool = Field(description="True only when the cited evidence supports the line's hours and scope.")
    reason: str = Field(description="One-sentence justification for the verdict.")


class JudgePanel(BaseModel):
    """The batched judge answer: one verdict per audited line."""

    verdicts: list[LineVerdict] = Field(description="One verdict per audited line.")


LineGateStatus = Literal["grounded", "degraded", "insufficient"]


class LineGate(BaseModel):
    """Graded semantic-gate result for one line."""

    line_index: int
    component: str
    status: LineGateStatus = Field(
        description="grounded = anchor and judge accept the line; degraded = a grounded line whose hours the cited "
        "evidence does not support (numeric anchor miss or judge rejection); insufficient = the line carried no data."
    )
    numeric_deviation: float | None = Field(
        default=None, ge=0.0, description="|line - anchor| / anchor; null when no numeric anchor was available."
    )
    reason: str = Field(default="", description="Why the line was degraded (empty otherwise).")


class HallucinationReport(BaseModel):
    """Semantic gate over the lines of an estimate (``gate_estimate``)."""

    total_lines: int = Field(ge=0)
    grounded_lines: int = Field(ge=0)
    degraded_lines: int = Field(ge=0, description="Lines that cite a real source whose hours it does not support.")
    insufficient_lines: int = Field(ge=0)
    judge_used: bool = Field(description="False when the judge was skipped or failed (anchor-only verdicts).")
    lines: list[LineGate] = Field(default_factory=list)

    @property
    def has_degraded(self) -> bool:
        return self.degraded_lines > 0


class RagEstimateResponse(BaseModel):
    estimate: RagEstimate
    prompt_version: str
    retrieved_chunk_ids: list[int] = Field(description="Ids of the chunks in the model's context, in the order they appear in the prompt (best first unless augmentation reorders them).")
    context: list[ContextChunkRef]
    citation_report: CitationReport
    hallucination_report: HallucinationReport | None = Field(
        default=None, description="Semantic gate result; null when the gate is disabled or there was nothing to gate."
    )
