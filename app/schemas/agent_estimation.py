"""HTTP contracts of the agent in the estimation wizard (session 12 live): ``POST /api/v1/estimate/agent/{structure,hours}``.

The agent drives the same two wizard steps as the deterministic path, so the hours response IS the deterministic
``TaskHoursResult`` plus the agent's trace; the structure response is the agent's module -> task tree plus its trace.
The structure and trace models are the agent's own (``app/services/agent/schemas.py``), reused so the contract cannot
drift from what the agent produces.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.embedding_pipeline.schemas import TaskHoursModuleInput, TaskHoursResult
from app.services.agent.schemas import AgentStructure, AgentTrace, HoursStopReason

ReasoningEffort = Literal["minimal", "low", "medium", "high"]


class _AgentRunKnobs(BaseModel):
    """Per-run knobs; each falls back to its ``AGENT_*`` setting when null. The model is never caller-selectable."""

    reasoning_effort: ReasoningEffort | None = Field(default=None, description="Override AGENT_REASONING_EFFORT.")
    persona: str | None = Field(
        default=None, max_length=2000, description="Extra operator instructions appended to the agent system prompt."
    )


class AgentStructureRequest(_AgentRunKnobs):
    """Phase 1 payload: the project brief (a meeting transcript or a written description)."""

    description: str = Field(min_length=20, max_length=20000)


class AgentStructureResponse(AgentStructure):
    """The proposed module -> task tree (no hours, no sources) and the agent's one-step trace."""

    agent_trace: AgentTrace


class AgentHoursRequest(_AgentRunKnobs):
    """Phase 2 payload: the approved structure."""

    modules: list[TaskHoursModuleInput] = Field(min_length=1)
    max_iterations: int | None = Field(default=None, ge=1, le=20, description="Override AGENT_MAX_ITERATIONS.")


class AgentHoursResponse(TaskHoursResult):
    """Per-task hours (deterministic, with agent recovery merged in) plus what the agent did."""

    agent_trace: AgentTrace = Field(description="Recovery trace; no steps when nothing needed recovery.")
    flagged: int = Field(ge=0, description="Tasks the deterministic pass could not ground and the agent was asked about.")
    recovered: int = Field(ge=0, description="Flagged tasks the agent grounded through derive_task_hours.")
    stopped_reason: HoursStopReason | None = Field(
        default=None, description="Why the recovery loop stopped; null when the agent was not invoked."
    )
