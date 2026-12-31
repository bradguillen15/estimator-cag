"""HTTP contract of the multi-agent estimation graph (session 13): start, resume, read state, stateless proposal.

The run is a conversation with two human gates over one ``thread_id`` (``estimation_id``):

* ``POST /estimate/graph``                    start; runs to the first gate and returns a ``GraphRunState``.
* ``POST /estimate/graph/{id}/resume``        feed the human decision to the gate the run is paused at.
* ``GET  /estimate/graph/{id}/state``         read the current snapshot (a client can recover a paused run after any delay).
* ``POST /estimate/graph/{id}/proposal``      draft a commercial proposal from the run's estimate; stateless.

``GraphRunState.state`` is the technical lifecycle (``running`` / ``paused`` / ``completed``); ``status`` is the business
outcome the graph decided (``validated`` / ``needs_review`` / ``rejected``), null until a gate or the fallback sets it.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class GraphEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=r"^[^/\\\x00-\x1f]+$",  # it is part of the URL of the other endpoints
        description="Checkpointer thread id; an id that already has a run answers 409. Random when omitted.",
    )


class GraphResumeRequest(BaseModel):
    """The human's answer to whichever gate the run is paused at; its shape depends on ``pending_gate.gate``.

    * ``structure_review``: ``{"approved": bool, "modules": [{"name", "tasks": [{"name", "description"}]}]}`` (``approved``
      defaults to true; omit ``modules`` to accept the proposed structure; not approved ends the run as ``rejected``).
    * ``final_review``: ``{"validated": bool, "estimate_overrides": {...}, "want_proposal": bool}``.
    """

    decision: dict[str, Any] = Field(default_factory=dict)


class _TaskEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    description: str | None = None
    estimated_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # Echoed back when the reviewer edits the returned estimate.
    reliability: float | None = None
    has_match: bool | None = None
    hours_range: dict[str, Any] | None = None


class _ModuleEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    description: str | None = None
    tasks: list[_TaskEdit] = Field(default_factory=list)


class _Overrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modules: list[_ModuleEdit] | None = Field(default=None, min_length=1)
    # Echoed back with the estimate; always recomputed from ``modules``.
    total_engineer_hours: float | None = None
    total_engineer_days: float | None = None
    grounded_task_ratio: float | None = None
    confidence: str | None = None


class StructureDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool = True
    modules: list[_ModuleEdit] | None = Field(default=None, min_length=1)


class FinalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    validated: bool = False
    want_proposal: bool = False
    estimate_overrides: _Overrides | None = None


class PendingGate(BaseModel):
    """The human gate a paused run is waiting on (the ``interrupt`` payload)."""

    gate: str = Field(description='"structure_review" or "final_review".')
    estimation_id: str
    payload: dict[str, Any] = Field(default_factory=dict, description="What the human reviews at this gate.")


class GraphRunState(BaseModel):
    """A snapshot of the run: paused at a gate, still running, or completed."""

    estimation_id: str
    state: Literal["running", "paused", "completed"]
    status: str | None = Field(default=None, description='Business outcome: "validated", "needs_review" or "rejected".')
    pending_gate: PendingGate | None = None
    complexity: str | None = None
    structure: dict[str, Any] | None = None
    task_hours: list[dict[str, Any]] = Field(default_factory=list)
    estimate: dict[str, Any] | None = Field(default=None, description="In engineer-hours; see services/graph/estimate.py.")
    analysis_report: dict[str, Any] | None = None
    proposal: str | None = Field(default=None, description="Markdown, only when a proposal was requested at gate 2.")
    errors: list[str] = Field(default_factory=list, description="Soft failures (retries exhausted, degraded tasks).")


class GraphProposalResponse(BaseModel):
    """The stateless proposal: the structured draft and its Markdown body."""

    title: str
    executive_summary: str
    scope: list[str]
    total_engineer_days: int | None
    body_markdown: str
