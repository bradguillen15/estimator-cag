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


class DeriveTaskHoursNeighbor(BaseModel):
    """One historical analog copied from a ``search_historical_tasks`` item; ``distance`` weights the consensus."""

    estimated_hours: int = Field(ge=0)
    distance: float = Field(ge=0.0)
    source_id: int | None = None
    budget_id: str | None = None


class DeriveTaskHoursArgs(BaseModel):
    module: str = Field(min_length=1)
    task: str = Field(min_length=1)
    neighbors: list[DeriveTaskHoursNeighbor]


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


# --- wizard phases (session 12 live) ------------------------------------------------------------------------------
# Strict-friendly (sent to the provider as a JSON schema): no defaults, "nothing" is an explicit null or empty list.
class AgentTaskNode(BaseModel):
    """One task the agent proposes inside a module (structure only, no hours)."""

    name: str = Field(min_length=1)
    description: str | None = Field(description="One-line scope of the task, or null.")


class AgentModuleNode(BaseModel):
    name: str = Field(min_length=1)
    description: str | None = Field(description="What this module covers, or null.")
    tasks: list[AgentTaskNode]


class AgentStructure(BaseModel):
    """Phase 1 output: the module -> task tree, no hours and no sources (those come from the hours step)."""

    modules: list[AgentModuleNode]
    confidence: Confidence
    reasoning: str = Field(description="How the decomposition was reasoned.")


class AgentTaskRef(BaseModel):
    """A task the deterministic pass could not ground, handed to the recovery agent with the reason it was flagged."""

    module: str
    task: str
    description: str | None = None
    reason: str


class AgentTaskDerivation(BaseModel):
    """Hours the recovery agent derived (through ``derive_task_hours``) for one flagged task."""

    module: str
    task: str
    estimated_hours: int | None = Field(default=None, ge=0)
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    dispersion: float | None = Field(default=None, ge=0.0)
    has_match: bool = False
    neighbors: list[DeriveTaskHoursNeighbor] = Field(default_factory=list, description="The analogs the agent passed.")


HoursStopReason = Literal["completed", "max_iterations"]


class AgentTaskHoursRun(BaseModel):
    """Everything the recovery loop produced: the derivations, the trace and why it stopped."""

    derivations: list[AgentTaskDerivation] = Field(default_factory=list)
    trace: AgentTrace
    iterations: int = Field(ge=0, description="Responses API round-trips made.")
    stopped_reason: HoursStopReason = "completed"
    input_tokens: int = 0
    output_tokens: int = 0
