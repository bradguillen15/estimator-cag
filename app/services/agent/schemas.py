"""Schemas of the estimation agent (session 12): tool arguments, trace and result.

Tool arguments are validated before dispatch, so a malformed or invented argument becomes an error observation the
model can correct, never an exception that kills the loop. The final estimate is deliberately light (no mandatory
citations), distinct from the RAG ``RagEstimate``.
"""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

Confidence = Literal["low", "medium", "high"]
StopReason = Literal["completed", "max_iterations", "no_final_estimate"]

# A model may emit stray control characters inside a tool argument; keep them out of the readable trace.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


# --- tool arguments ---------------------------------------------------------------------------------------------
class SearchBudgetsFilters(BaseModel):
    sectors: list[str] | None = Field(default=None, description="Restrict to these client sectors.")
    component_type: str | None = Field(default=None, description="Free-text hint about the kind of component.")


class SearchBudgetsArgs(BaseModel):
    query: str = Field(min_length=1)
    filters: SearchBudgetsFilters | None = None


class ComponentInput(BaseModel):
    name: str = Field(min_length=1)
    reference_amounts: list[float]


class CalculateEstimateArgs(BaseModel):
    components: list[ComponentInput]


class ValidateComponentInput(BaseModel):
    name: str = Field(min_length=1)
    estimated_hours: float
    reference_amounts: list[float] = Field(default_factory=list)


class ValidateEstimateArgs(BaseModel):
    components: list[ValidateComponentInput]
    total_hours: float


# --- trace ------------------------------------------------------------------------------------------------------
class AgentStep(BaseModel):
    """One reason -> act -> observe step."""

    step: int = Field(ge=1)
    reasoning_summary: str | None = Field(default=None, description="Model reasoning summary of the turn.")
    tool: str
    tool_args: dict[str, Any]
    observation: str


class AgentTrace(BaseModel):
    steps: list[AgentStep] = Field(default_factory=list)

    def render(self) -> str:
        """The ``STEP N`` console format required by the exercise."""
        if not self.steps:
            return "(no tool steps: the agent answered without calling any tool)"
        blocks = []
        for step in self.steps:
            args = _CONTROL_CHARS.sub("", json.dumps(step.tool_args, ensure_ascii=False, default=str))
            blocks.append(
                f"STEP {step.step}\n"
                f"  reasoning:   {step.reasoning_summary or '(no reasoning summary emitted)'}\n"
                f"  action:      {step.tool}({args})\n"
                f"  observation: {step.observation}"
            )
        return "\n\n".join(blocks)


# --- result -----------------------------------------------------------------------------------------------------
class AgentComponent(BaseModel):
    name: str
    estimated_hours: float = Field(ge=0)
    cited_chunk_ids: list[int] = Field(description="Ids of the historical chunks that grounded this component.")
    rationale: str = Field(description="Why this number, in one or two sentences.")


class AgentEstimate(BaseModel):
    components: list[AgentComponent]
    total_hours: float = Field(ge=0)
    assumptions: list[str]
    confidence: Confidence


class AgentRunResult(BaseModel):
    estimate: AgentEstimate | None = Field(default=None, description="None when the loop stopped without one.")
    trace: AgentTrace
    iterations: int = Field(ge=0, description="Responses API round-trips made.")
    stopped_reason: StopReason = "completed"
    input_tokens: int = 0
    output_tokens: int = 0
