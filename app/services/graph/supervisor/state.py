"""The supervisor flow's shared, typed state: the S13 ``EstimationState`` extended.

``SupervisorState`` subclasses ``EstimationState`` (``typing_extensions.TypedDict`` inheritance folds the parent's reducers
into the child's channels), so ``errors`` keeps its ``operator.add`` reducer and ``transcript`` / ``estimation_id`` /
``estimate`` / ``status`` carry over. The S13 wizard channels (``structure``, ``task_hours``, ...) come along unused: one
empty channel each, cheaper than duplicating the field definitions.

What this flow adds:

* the pipeline artifacts the four agents hand to each other (``requirements``, ``components``, ``budget_matches``),
* the supervisor's routing fields and two keyed accumulators, ``routing_history`` and ``agent_contributions``,
* the FACTS the validator publishes and the review gate reads (``confidence``, ``out_of_range``, ``grounded_components``),
* session 14 live: the competition result (``proposals``, ``divergence``, ``synthesis``) and the persistence request/outcome
  (``persist_requested``, ``saved``). All are written once by one node, so plain last-write-wins channels.

Both accumulators and ``budget_matches`` use a KEYED reducer instead of ``operator.add``: ``interrupt()`` re-executes the
interrupted node on resume and a retry re-runs an agent, so a plain concat would grow duplicate rows. A repeated key replaces
its row in place. The keyed reducers are a safety net, not a licence: the gate still calls ``interrupt()`` before it writes.
``supervisor_steps`` has NO reducer on purpose: it has one writer (the supervisor node) and an accumulating counter would
break the step budget on resume.

Units: engineer-HOURS everywhere. The estimate shape is documented in ``agents.py``.
"""

from collections.abc import Callable
from typing import Annotated, Any

from typing_extensions import TypedDict

from app.services.graph.state import EstimationState


class Component(TypedDict):
    """One classified component of the project."""

    name: str
    category: str


class BudgetMatch(TypedDict, total=False):
    """One historical reference found for a component (``amount`` in engineer-hours)."""

    component: str
    reference_budget_id: str | None
    chunk_id: int | None
    amount: float
    distance: float


class AgentContribution(TypedDict, total=False):
    """One auditable action. ``outcome`` is ``ok`` | ``denied`` | ``error`` | ``deferred`` (an irreversible write held back for lack of approval); ``tool`` is ``None`` for model-only work and for
    the human's decision. ``args_digest`` is a short sha256 of the canonical arguments (identity, not content)."""

    step: int
    agent: str
    action: str
    tool: str | None
    outcome: str
    summary: str
    args_digest: str | None
    duration_ms: int | None


class RoutingRecord(TypedDict, total=False):
    """One supervisor decision. ``source``: ``llm`` (the model's choice stood), ``fallback`` (the ladder decided) or ``limit``
    (the step budget forced a finish)."""

    step: int
    next_agent: str
    reason: str
    source: str
    decision_confidence: str | None


def _keyed_merge(
    existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None, *, key: Callable[[dict[str, Any]], tuple[Any, ...]]
) -> list[dict[str, Any]]:
    """Idempotent accumulator: first-seen order kept, a repeated key merges into its existing row in place."""
    merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in [*(existing or []), *(new or [])]:
        merged[key(item)] = {**merged.get(key(item), {}), **item}
    return list(merged.values())


def _contribution_key(row: dict[str, Any]) -> tuple[Any, ...]:
    # ``args_digest`` is part of the identity: one agent legitimately calls one tool several times in a step (the searcher
    # once per component), so ``(step, agent, action)`` alone would let the second call replace the first.
    return (row.get("step"), row.get("agent"), row.get("action"), row.get("args_digest"))


def merge_contributions(existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer of ``agent_contributions``: keyed by ``(step, agent, action, args_digest)``."""
    return _keyed_merge(existing, new, key=_contribution_key)


def merge_routing(existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer of ``routing_history``: keyed by ``step`` (one decision per step)."""
    return _keyed_merge(existing, new, key=lambda row: (row.get("step"),))


def merge_budget_matches(existing: list[dict[str, Any]] | None, new: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Reducer of ``budget_matches``: keyed by ``(component, chunk_id, budget id, amount)`` so a re-run replaces its rows."""
    return _keyed_merge(
        existing,
        new,
        key=lambda row: (row.get("component"), row.get("chunk_id"), row.get("reference_budget_id"), row.get("amount")),
    )


class SupervisorState(EstimationState, total=False):
    """The state threaded through the supervisor graph (``total=False``: nodes return partial updates)."""

    # supervisor routing
    next_agent: str | None
    route_reason: str | None
    supervisor_steps: int
    routing_history: Annotated[list[RoutingRecord], merge_routing]

    # the audit trail
    agent_contributions: Annotated[list[AgentContribution], merge_contributions]

    # requirements_extractor -> budget_searcher -> estimate_generator
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], merge_budget_matches]

    # coherence_validator: FACTS the gate reads (never the verdict)
    validation: dict[str, Any] | None
    confidence: float | None
    out_of_range: bool | None
    grounded_components: int | None

    # competition (SUPERVISOR_COMPETITION_ENABLED): the two stances' proposals, their arithmetic divergence, the synthesized range
    proposals: list[dict[str, Any]] | None
    divergence: dict[str, Any] | None
    synthesis: dict[str, Any] | None

    # persistence (SUPERVISOR_PERSISTENCE_ENABLED): ``persist_requested`` is a FACT the gate reads (an irreversible write is
    # queued, so the pause must happen); ``saved`` is the guarded write's outcome envelope
    persist_requested: bool | None
    saved: dict[str, Any] | None

    # human_review_gate
    needs_human_review: bool | None
    review_reasons: list[str]
    human_decision: dict[str, Any] | None


def privilege_violations(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every denied action of the trail. A derived read model, not a channel: a violation IS an agent action."""
    return [row for row in state.get("agent_contributions") or [] if row.get("outcome") == "denied"]
