"""The hand-built supervisor: the node that decides WHO acts next.

In the S13 graph the order is written in ``build.py`` at authoring time; here the MODEL reads a compact digest of the state and
picks the next specialist, and the graph obeys. Built by hand with ``StateGraph`` + ``Command`` (not ``create_supervisor``)
because every routing decision must be visible, overridable and logged. The model chooses; three deterministic brakes decide
whether the choice survives:

* **Step budget** (``SUPERVISOR_MAX_STEPS``): cyclic return edges plus an LLM router is how a graph ping-pongs forever; at the
  budget the supervisor finishes (source ``limit``).
* **Legality guard** (``is_legal``): rejects a target whose inputs do not exist yet and any agent that already acted. "Acted"
  is read from ``routing_history``, NOT from whether the output channel is populated: a search that legitimately finds nothing
  leaves ``budget_matches`` empty and an output-based check would route back to it forever.
* **Deterministic fallback ladder** (``fallback_next``): used when the model raises or proposes an illegal target (source
  ``fallback``). The graph terminates correctly even with the LLM completely down, which also keeps the tests offline.

Each decision is a ``Command(goto=..., update=...)`` whose update appends a ``routing_history`` row, plus a ``supervisor_route``
log event and a Logfire span. ``finish`` goes to ``human_review_gate``.
"""

import asyncio
from typing import Any

import logfire
import structlog
from langgraph.types import Command

from app.prompts.loader import render_supervisor_router_prompt
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.schemas import SupervisorDecision
from app.services.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

AGENT_ORDER = ("requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator")
GATE_NODE = "human_review_gate"


def already_ran(agent: str, state: SupervisorState) -> bool:
    """Whether ``agent`` was already dispatched on this run (from ``routing_history``, not from its output)."""
    return any(row.get("next_agent") == agent for row in state.get("routing_history") or [])


def inputs_ready(agent: str, state: SupervisorState) -> bool:
    """Whether ``agent``'s preconditions hold."""
    if agent == "requirements_extractor":
        return bool(state.get("transcript"))
    if agent == "budget_searcher":
        return bool(state.get("components"))
    if agent == "estimate_generator":
        # Needs a COMPLETED search, not a non-empty one: a project with no precedent must still get an (ungrounded) estimate.
        return bool(state.get("components")) and already_ran("budget_searcher", state)
    if agent == "coherence_validator":
        return bool(state.get("estimate"))
    return False


def is_legal(target: str, state: SupervisorState) -> bool:
    """Whether routing to ``target`` right now is coherent with the state. ``finish`` is always legal: the gate downstream
    decides whether an under-cooked estimate may pass."""
    if target == "finish":
        return True
    if target not in AGENT_ORDER:
        return False
    return inputs_ready(target, state) and not already_ran(target, state)


def fallback_next(state: SupervisorState) -> str:
    """The deterministic dependency ladder: the first agent that can still act, else ``finish``."""
    return next((agent for agent in AGENT_ORDER if is_legal(agent, state)), "finish")


def _digest_prompt(state: SupervisorState) -> tuple[str, str]:
    components = state.get("components") or []
    matches = state.get("budget_matches") or []
    return render_supervisor_router_prompt(
        transcript_chars=len(state.get("transcript") or ""),
        requirements=len(state.get("requirements") or []),
        components=len(components),
        component_names=[c["name"] for c in components],
        matches=len(matches),
        covered=len({m.get("component") for m in matches}),
        estimate_produced=bool(state.get("estimate")),
        validation_run=bool(state.get("validation")),
        dispatched=[str(row.get("next_agent")) for row in state.get("routing_history") or []],
    )


async def supervisor(state: SupervisorState, deps: SupervisorDeps) -> Command[Any]:
    """Route to the next specialist (or to the review gate) and record the decision."""
    step = int(state.get("supervisor_steps") or 0)
    decision_confidence: str | None = None

    if step >= deps.max_steps:  # brake 1: the step budget
        target, source = "finish", "limit"
        reason = f"step budget of {deps.max_steps} exhausted; finishing"
        log.warning("supervisor_step_budget_exhausted", step=step)
    else:
        with logfire.span("supervisor: route"):
            try:
                system, user = _digest_prompt(state)
                decision = await asyncio.to_thread(
                    deps.provider.complete_structured, system, user, SupervisorDecision, deps.router_model
                )
                target, reason, source = decision.next_agent, decision.reason, "llm"
                decision_confidence = decision.confidence
            except Exception as exc:  # noqa: BLE001 - routing must survive an LLM outage.
                target, source = fallback_next(state), "fallback"
                reason = f"router unavailable ({type(exc).__name__}); fell back to the dependency ladder"
                log.error("supervisor_route_failed", step=step, error_type=type(exc).__name__, error=str(exc)[:200])

            if not is_legal(target, state):  # brake 2: the legality guard
                proposed, target = target, fallback_next(state)
                source = "fallback"
                reason = f"router proposed {proposed!r}, which is not legal in this state; overridden to {target!r}"
                log.warning("supervisor_route_overridden", step=step, proposed=proposed, chosen=target)

    goto = GATE_NODE if target == "finish" else target
    log.info(
        "supervisor_route",
        estimation_id=state.get("estimation_id"),
        step=step,
        next_agent=target,
        goto=goto,
        source=source,
        reason=reason[:200],
    )
    return Command(
        goto=goto,
        update={
            "next_agent": target,
            "route_reason": reason,
            "supervisor_steps": step + 1,
            "routing_history": [
                {"step": step, "next_agent": target, "reason": reason, "source": source, "decision_confidence": decision_confidence}
            ],
        },
    )
