"""Human-in-the-loop: pause when the estimate is not trustworthy enough to ship.

The S13 gates pause unconditionally at fixed points; this one pauses on a SIGNAL, so the graph runs unattended when the numbers
are well grounded and stops for a person exactly when they are not. Four triggers (one is enough), all in ``review_reasons``:

1. the deterministic confidence is below ``SUPERVISOR_CONFIDENCE_THRESHOLD``,
2. a component's estimate falls outside the range its historical references imply (``out_of_range``),
3. fewer than ``SUPERVISOR_MIN_GROUNDED_RATIO`` of the components have any precedent (``grounded_components``),
4. an irreversible save is queued (``persist_requested``, session 14 live): the pause itself authorizes the write, so with
   ``SUPERVISOR_PERSISTENCE_ENABLED`` the gate always pauses. A divergence between the two competing estimators is not a trigger
   of its own: it lowers the confidence (trigger 1), so the threshold stays the single knob.

``coherence_validator`` writes the FACTS, this module owns the VERDICT, so a threshold moves by configuration without touching
the validator. A fact the validator never wrote (``None``: the run finished before validation) is "not evaluated", not a
trigger; such a run falls through with ``status = "needs_review"`` instead.

Discipline: ``review_reasons`` is a PURE function of state (no I/O, no clock) because ``interrupt()`` re-executes the node on
resume and the pause/no-pause branch must be taken the same way twice; ``interrupt()`` is called FIRST, outside the Logfire
span, and only afterwards is anything written. The node returns a plain dict (one exit edge to ``END``).

Resume payload: ``{"decision": "approve" | "adjust" | "reject", "estimate_overrides": {...}, "note": "..."}``.
approve -> ``validated``; adjust -> overrides merged over the estimate, total recomputed, ``validated``; reject -> the estimate
is kept verbatim as evidence and the status is ``rejected``.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import interrupt

from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

GATE_NAME = "low_confidence_review"
HUMAN_AGENT = "human"
_DECISIONS = ("approve", "adjust", "reject")


def review_reasons(state: SupervisorState, *, confidence_threshold: float, min_grounded_ratio: float) -> list[str]:
    """The trigger conditions that currently hold, in words. Empty list == ship it. Pure."""
    reasons: list[str] = []

    confidence = state.get("confidence")
    if confidence is not None and confidence < confidence_threshold:
        reasons.append(f"confidence {confidence:.2f} is below the {confidence_threshold:.2f} threshold")

    if state.get("out_of_range"):
        reasons.append("at least one component falls outside the plausible range implied by its historical references")

    total = len(state.get("components") or [])
    grounded = state.get("grounded_components")
    if total and grounded is not None and grounded / total < min_grounded_ratio:
        reasons.append(f"only {grounded}/{total} components have any precedent in the historical budgets")

    if state.get("persist_requested"):
        reasons.append("an irreversible save_estimate is queued; the human decision at this gate authorizes the write")

    return reasons


def _recompute_total(estimate: dict[str, Any]) -> dict[str, Any]:
    components = estimate.get("components")
    if components:
        estimate = {**estimate, "total_hours": round(sum(float(c.get("estimated_hours") or 0.0) for c in components), 1)}
    return estimate


def apply_decision(state: SupervisorState, decision: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Fold the human's answer into the estimate. Returns ``(estimate, status)``."""
    estimate = dict(state.get("estimate") or {})
    action = decision.get("decision") or "approve"
    if action == "reject":
        return estimate, "rejected"  # kept verbatim: a rejected estimate is evidence
    if action == "adjust":
        overrides = decision.get("estimate_overrides") or {}
        estimate = _recompute_total({**estimate, **overrides})
        if "components" in overrides:  # these described the estimate before the edit
            estimate.pop("range", None)
            estimate["summary"] = f"adjusted by the reviewer: total={estimate['total_hours']}h across {len(estimate['components'])} components"
        return estimate, "validated"
    if action == "approve":
        return estimate, "validated"
    return estimate, "needs_review"  # an unknown verb never silently approves


async def human_review_gate(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """Pause for a person when the estimate trips a trigger; otherwise fall through."""
    reasons = review_reasons(
        state, confidence_threshold=deps.confidence_threshold, min_grounded_ratio=deps.min_grounded_ratio
    )  # pure read: safe above the interrupt

    if not reasons:
        with logfire.span("gate: human_review (auto-approved)"):
            log.info("human_review_gate_skipped", confidence=state.get("confidence"), status=state.get("status"))
            update: dict[str, Any] = {"needs_human_review": False, "review_reasons": []}
            if not state.get("status"):
                update["status"] = "needs_review"  # finished without a validation verdict: never reported as validated
            return update

    decision = interrupt(
        {
            "gate": GATE_NAME,
            "estimation_id": state.get("estimation_id"),
            "reasons": reasons,
            "confidence": state.get("confidence"),
            "threshold": deps.confidence_threshold,
            "estimate": state.get("estimate"),
            "validation": state.get("validation"),
            "divergence": state.get("divergence"),
            "persist_requested": bool(state.get("persist_requested")),
            "routing_history": state.get("routing_history") or [],
        }
    )

    with logfire.span("gate: human_review"):
        decision = decision or {}
        estimate, status = apply_decision(state, decision)
        action = decision.get("decision") or "approve"
        log.info("human_review_gate_resumed", action=action, status=status, reasons=len(reasons))
        return {
            "estimate": estimate,
            "status": status,
            "human_decision": decision,
            "needs_human_review": True,
            "review_reasons": reasons,
            "agent_contributions": [
                {
                    "step": max(int(state.get("supervisor_steps") or 0) - 1, 0),
                    "agent": HUMAN_AGENT,
                    "action": "review_decision",
                    "tool": None,
                    "outcome": "ok",
                    "summary": f"human {action}: {decision.get('note') or 'no note'}"[:200],
                    "args_digest": None,
                    "duration_ms": None,
                }
            ],
        }
