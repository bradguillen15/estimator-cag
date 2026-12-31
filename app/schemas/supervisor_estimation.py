"""HTTP contract of the session 14 supervisor flow: start, resume, read state.

* ``POST /estimate/supervisor``                start; runs to completion, or to the review gate when it trips.
* ``POST /estimate/supervisor/{id}/resume``    answer the review gate (approve / adjust / reject).
* ``GET  /estimate/supervisor/{id}/state``     read the current snapshot (a client can recover a paused run after any delay).

``SupervisorRunState.state`` is the technical lifecycle (``paused`` / ``completed``). ``status`` is the business outcome
(``validated`` / ``needs_review`` / ``rejected``) except while paused, when it is the DERIVED ``awaiting_human_review``: it is
never stored in the graph state, because the run is genuinely mid-node at that point. Hours are engineer-hours everywhere.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SupervisorEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=r"^[^/\\\x00-\x1f]+$",  # it is part of the URL of the other endpoints
        description="Checkpointer thread id suffix; an id that already has a run answers 409. Random when omitted.",
    )


class _ComponentEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    estimated_hours: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # Echoed back when the reviewer edits the returned estimate.
    category: str | None = None
    reference_amounts: list[float] | None = None
    reference_count: int | None = None
    unbudgeted: bool | None = None


class _Overrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    components: list[_ComponentEdit] | None = Field(default=None, min_length=1)
    total_hours: float | None = None
    contingency_factor: float | None = None
    summary: str | None = None
    range: dict[str, Any] | None = None
    assumptions: list[str] | None = None
    open_questions: list[str] | None = None


class SupervisorResumeRequest(BaseModel):
    """The human's answer to the review gate. Typed (one gate, three verbs): a typo is a 422, never a silent approval."""

    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "adjust", "reject"]
    estimate_overrides: _Overrides | None = Field(
        default=None,
        description="Fields the reviewer edited, merged over the estimate; only meaningful for 'adjust'. Editing "
        "`components` recomputes `total_hours`.",
    )
    note: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _overrides_need_adjust(self) -> "SupervisorResumeRequest":
        if self.estimate_overrides is not None and self.decision != "adjust":
            raise ValueError("estimate_overrides is only valid with decision 'adjust'")
        return self


class PendingReview(BaseModel):
    """What a paused run waits for: everything the reviewer needs to decide."""

    gate: str = "low_confidence_review"
    estimation_id: str
    reasons: list[str] = Field(default_factory=list, description="Which review triggers fired, in words.")
    confidence: float | None = None
    threshold: float | None = None
    estimate: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    divergence: dict[str, Any] | None = Field(default=None, description="Competition only: spread / ratio / level of the two estimators.")
    persist_requested: bool = False


class SupervisorRunState(BaseModel):
    """A snapshot of the run: paused for a human, or completed."""

    estimation_id: str
    state: Literal["running", "paused", "completed"]
    status: str = Field(description="validated | needs_review | rejected | awaiting_human_review (derived while paused) | running (no outcome yet).")
    pending_review: PendingReview | None = None

    estimate: dict[str, Any] | None = Field(default=None, description="In engineer-hours; see services/graph/supervisor/agents.py.")
    confidence: float | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[dict[str, Any]] = Field(default_factory=list)
    budget_matches: list[dict[str, Any]] = Field(default_factory=list)
    validation: dict[str, Any] | None = None
    human_decision: dict[str, Any] | None = None

    # Session 14 live (null while the flags are off). Competition: the two deterministic proposals, their arithmetic divergence
    # and the synthesized range with its assumptions and open questions (``estimate.range`` carries the same low/high).
    # Persistence: the guarded write's outcome (``{"ok": true, ...}``, or the refusal: ``denied`` / ``awaiting_human_approval``).
    proposals: list[dict[str, Any]] = Field(default_factory=list)
    divergence: dict[str, Any] | None = None
    competition: dict[str, Any] | None = Field(
        default=None, description="range {low, high}, assumptions, open_questions and narrative status; null without competition."
    )
    persistence: dict[str, Any] | None = None

    # Observability the client may ignore: what makes the supervisor's decisions and the agents' privileges inspectable.
    routing_history: list[dict[str, Any]] = Field(default_factory=list)
    agent_contributions: list[dict[str, Any]] = Field(default_factory=list)
    privilege_violations: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
