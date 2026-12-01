"""Contracts of the RAG estimate (session 11): the structured LLM output and the HTTP request/response.

``RagEstimate`` is sent to the provider as a strict JSON schema, so it avoids what strict mode rejects: no free dicts,
no defaults (every field is required; "nothing" is an explicit ``null`` or an empty list) and no numeric bound keywords
(non-negativity is checked by validators, which do not change the schema).

Insufficient-context policy: when the retrieved sources cannot support an estimate the model sets
``insufficient_context=true`` with a reason, leaves ``line_items`` empty and ``total_hours`` null. Numbers are never
invented to fill the gap.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Confidence = Literal["high", "medium", "low", "insufficient"]


class RagEstimateLine(BaseModel):
    """One estimated component."""

    component: str = Field(description="Short name of the component or task.")
    hours: float = Field(description="Estimated hours for this component, derived from the sources.")
    rationale: str = Field(description="How the hours were derived from the sources.")

    @field_validator("hours")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("hours must be >= 0")
        return value


class RagEstimate(BaseModel):
    """The structured estimate the model returns."""

    summary: str = Field(description="Two or three sentences summarising the estimate.")
    line_items: list[RagEstimateLine] = Field(description="Estimated components; empty when context is insufficient.")
    total_hours: float | None = Field(description="Sum of the line item hours; null when context is insufficient.")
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


class RagEstimateResponse(BaseModel):
    estimate: RagEstimate
    prompt_version: str
    retrieved_chunk_ids: list[int] = Field(description="Ids of the chunks in the model's context, best first.")
    context: list[ContextChunkRef]
