"""HTTP contract of ``POST /api/v1/estimate/graph`` (session 13): transcript in, estimate + status out.

The graph machinery is invisible to the caller. ``Component`` / ``BudgetMatch`` are the graph state's own TypedDicts,
reused so the contract cannot drift from what the nodes produce.
"""

from typing import Any

from pydantic import BaseModel, Field

from app.services.graph.state import BudgetMatch, Component


class GraphEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(
        default=None, max_length=128, description="Checkpointer thread id; a re-run with the same id resumes that thread. Random when omitted."
    )


class GraphEstimateResponse(BaseModel):
    """The graph's terminal state. ``estimate`` is in engineer-hours; ``status`` is what the validation node decided."""

    estimation_id: str
    status: str = Field(description='"validated" or "needs_review".')
    estimate: dict[str, Any] | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    budget_matches: list[BudgetMatch] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list, description="Soft failures and validation issues.")
