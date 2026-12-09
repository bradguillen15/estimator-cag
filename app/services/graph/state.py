"""The graph's shared, typed state.

A LangGraph ``StateGraph`` threads ONE state object through every node; each node returns a *partial* update and
LangGraph merges it in. Most fields are last-writer-wins. Two carry a **reducer**:

* ``task_hours``: the fan-out accumulator. One ``estimate_task_hours`` branch runs per approved task and each returns a
  one-element list; ``merge_task_hours`` merges them keyed by ``(module, task)``, last write wins. Unlike
  ``operator.add`` it is idempotent: a branch re-run (a retry, a resume) or the recovery join rewriting a task REPLACES
  its row instead of appending a duplicate.
* ``errors``: any node appends a soft failure with ``operator.add`` without clobbering earlier ones.

Gate nodes follow one rule: call ``interrupt()`` FIRST and write plain last-write-wins fields only afterwards. On resume
LangGraph re-executes the whole node from the top, so a write to a reducer channel before the interrupt would run twice.

The ``TypedDict`` comes from ``typing_extensions`` (LangGraph accepts it everywhere, Pydantic requires it on < 3.12).
"""

import operator
from typing import Annotated, Any

from typing_extensions import TypedDict


def merge_task_hours(existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer of ``task_hours``: keyed by ``(module, task)``, last write wins, first-seen order kept."""
    by_key: dict[tuple[Any, Any], dict[str, Any]] = {(row.get("module"), row.get("task")): row for row in existing or []}
    for row in new or []:
        by_key[(row.get("module"), row.get("task"))] = row
    return list(by_key.values())


class EstimationState(TypedDict, total=False):
    """The state threaded through the graph. ``total=False``: a node returns a partial dict; the first invoke only
    supplies ``transcript`` (+ ``estimation_id``)."""

    transcript: str
    estimation_id: str

    # classifier_agent
    complexity: str  # "low" | "medium" | "high"
    reformulated_transcript: str

    # structure_agent + human gate 1
    structure: dict[str, Any]  # AgentStructure.model_dump()
    approved_modules: list[dict[str, Any]]  # [{"name", "tasks": [{"name", "description"}]}] after the human review
    gate1_decision: dict[str, Any]

    # hours branch (fan-out accumulator) and the merged estimate
    task_hours: Annotated[list[dict[str, Any]], merge_task_hours]  # TaskHoursEstimate.model_dump() rows
    estimate: dict[str, Any] | None

    # analysis_agent + human gate 2
    analysis_report: dict[str, Any] | None  # ReliabilityReport.model_dump()
    gate2_decision: dict[str, Any]

    # proposal_agent (optional)
    proposal: str | None  # CommercialProposal.body_markdown

    status: str | None  # "validated" | "needs_review" | "rejected"
    errors: Annotated[list[str], operator.add]
