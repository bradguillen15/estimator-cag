"""Competition pattern (session 14 live): two estimators with different priors disagree on purpose.

``estimate_generator`` produces ONE consolidated number (median reference + 15% contingency). With
``SUPERVISOR_COMPETITION_ENABLED`` the same step also prices the SAME evidence twice and turns the disagreement into
information. A small fan-out / fan-in subgraph::

              +--> conservative_estimator --+
    START ----+                             +--> synthesizer --> END
              +--> aggressive_estimator ----+
                (the same LangGraph superstep)

* **Parallel**: the two estimators are reached by two edges from ``START`` and run in the same superstep. Neither sees the
  other's proposal, which is what makes the divergence meaningful instead of an echo.
* **Fan-in by reducer**: both append to ``proposals: Annotated[list, operator.add]``, so the synthesizer gets both whatever
  finishes first. (Without the reducer LangGraph refuses the concurrent write; see ``scripts/s14/failure_modes``.)
* **Hours never come from model text.** Deviation from a prompt-based competition: the two estimators are DETERMINISTIC
  aggregations of the budget matches the searcher already gathered, differing only in their priors (``CONSERVATIVE`` /
  ``AGGRESSIVE``: which percentile of the references they trust and how much contingency they add). Same evidence, different
  lens, reproducible and unit-testable.
* ``compute_divergence`` is pure arithmetic (spread over midpoint). The synthesizer LLM writes ONLY the narrative (assumptions
  and open questions); the range is ``[min total, max total]``, never an average. A synthesizer failure degrades gracefully: the
  range and the divergence are kept, the narrative is empty and the failure is logged.

The subgraph is invoked from inside the estimate node (``agents.estimate_generator``), so it stays one leg of the supervisor's
trace and never pauses. Its divergence ratio is what ``agents.coherence_validator`` folds into the confidence the gate reads.
"""

import asyncio
import operator
import statistics
from dataclasses import dataclass
from typing import Annotated, Any

import logfire
import structlog
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app.prompts.loader import render_supervisor_synthesis_prompt
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.schemas import SynthesisNarrative
from app.services.graph.supervisor.state import BudgetMatch, Component

log = structlog.get_logger()


@dataclass(frozen=True)
class StancePrior:
    """How one estimator reads the same references: which percentile it trusts and the contingency it adds on top."""

    stance: str
    percentile: float  # 0..1 over a component's historical amounts (linear interpolation)
    contingency: float  # fraction added on top of that percentile


# The baseline ``calculate_estimate`` is the median (0.5) with CONTINGENCY_FACTOR (0.15); the two stances straddle it.
CONSERVATIVE = StancePrior("conservative", percentile=0.75, contingency=0.30)  # expects the expensive analogs to repeat
AGGRESSIVE = StancePrior("aggressive", percentile=0.25, contingency=0.05)  # expects the cheap analogs, little slack

LEVEL_HIGH_RATIO = 0.5  # divergence ratio at or above which the level is "high"
LEVEL_MEDIUM_RATIO = 0.2


class CompetitionState(TypedDict, total=False):
    """The subgraph's private state: shared evidence in, ``proposals`` accumulated, ``divergence`` + ``synthesis`` out."""

    components: list[Component]
    budget_matches: list[BudgetMatch]
    proposals: Annotated[list[dict[str, Any]], operator.add]
    divergence: dict[str, Any]
    synthesis: dict[str, Any]


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in 0..1) of a non-empty list. Pure."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = min(max(q, 0.0), 1.0) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _norm(name: str) -> str:
    return " ".join(str(name).lower().split())


def price_stance(prior: StancePrior, components: list[Component], matches: list[BudgetMatch]) -> dict[str, Any]:
    """One stance's deterministic proposal over the budget matches. A component with no reference costs 0h and is flagged."""
    rows: list[dict[str, Any]] = []
    for component in components:
        refs = [float(m["amount"]) for m in matches if _norm(m.get("component", "")) == _norm(component["name"])]
        hours = round(percentile(refs, prior.percentile) * (1 + prior.contingency), 1) if refs else 0.0
        rows.append({"name": component["name"], "estimated_hours": hours, "reference_count": len(refs), "unbudgeted": not refs})
    return {
        "stance": prior.stance,
        "percentile": prior.percentile,
        "contingency": prior.contingency,
        "components": rows,
        "total_hours": round(sum(row["estimated_hours"] for row in rows), 1),
    }


def compute_divergence(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    """How far apart the proposals are. PURE ARITHMETIC: ``spread / midpoint`` as ``ratio`` plus a coarse ``level`` label.

    Fewer than two totals means nothing to compare: ratio 0. The ratio is what the confidence penalty scales by, so this
    function never calls a model and never reads a clock.
    """
    totals = [float(p["total_hours"]) for p in proposals if p.get("total_hours") is not None]
    if len(totals) < 2:
        only = totals[0] if totals else 0.0
        return {"low": only, "high": only, "spread": 0.0, "ratio": 0.0, "level": "low"}
    low, high = min(totals), max(totals)
    midpoint = statistics.fmean((low, high))
    ratio = (high - low) / midpoint if midpoint else 0.0
    level = "high" if ratio >= LEVEL_HIGH_RATIO else "medium" if ratio >= LEVEL_MEDIUM_RATIO else "low"
    return {"low": round(low, 1), "high": round(high, 1), "spread": round(high - low, 1), "ratio": round(ratio, 3), "level": level}


def _by_stance(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Conservative first, whatever order the parallel branches finished in (``operator.add`` keeps arrival order)."""
    return sorted(proposals, key=lambda p: 0 if p.get("stance") == CONSERVATIVE.stance else 1)


async def conservative_estimator(state: CompetitionState) -> dict[str, Any]:
    with logfire.span("competition: conservative"):
        proposal = price_stance(CONSERVATIVE, state.get("components") or [], state.get("budget_matches") or [])
        log.info("competition_conservative", total_hours=proposal["total_hours"])
        return {"proposals": [proposal]}


async def aggressive_estimator(state: CompetitionState) -> dict[str, Any]:
    with logfire.span("competition: aggressive"):
        proposal = price_stance(AGGRESSIVE, state.get("components") or [], state.get("budget_matches") or [])
        log.info("competition_aggressive", total_hours=proposal["total_hours"])
        return {"proposals": [proposal]}


def _component_rows(proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_stance = {p["stance"]: {row["name"]: row for row in p["components"]} for p in proposals}
    names = [row["name"] for row in (proposals[0]["components"] if proposals else [])]
    rows = []
    for name in names:
        cons = by_stance.get(CONSERVATIVE.stance, {}).get(name, {})
        aggr = by_stance.get(AGGRESSIVE.stance, {}).get(name, {})
        rows.append(
            {
                "name": name,
                "references": cons.get("reference_count", aggr.get("reference_count", 0)),
                "conservative": cons.get("estimated_hours", 0.0),
                "aggressive": aggr.get("estimated_hours", 0.0),
            }
        )
    return rows


async def synthesize(state: CompetitionState, deps: SupervisorDeps) -> dict[str, Any]:
    """Range and divergence by arithmetic; assumptions and open questions by the model. Never an average."""
    with logfire.span("competition: synthesizer"):
        proposals = _by_stance(state.get("proposals") or [])
        divergence = compute_divergence(proposals)
        assumptions: list[str] = []
        questions: list[str] = []
        narrative = "ok"
        try:
            system, user = render_supervisor_synthesis_prompt(
                low=divergence["low"],
                high=divergence["high"],
                spread=divergence["spread"],
                ratio=divergence["ratio"],
                level=divergence["level"],
                proposals=proposals,
                components=_component_rows(proposals),
            )
            result = await asyncio.to_thread(deps.provider.complete_structured, system, user, SynthesisNarrative, deps.extraction_model)
            assumptions = [a.strip() for a in result.assumptions if a.strip()]
            questions = [q.strip() for q in result.open_questions if q.strip()]
        except Exception as exc:  # noqa: BLE001 - the numbers stand without the narrative.
            narrative = "unavailable"
            log.error("competition_synthesis_failed", error_type=type(exc).__name__, error=str(exc)[:200])
        log.info("competition_synthesis", low=divergence["low"], high=divergence["high"], ratio=divergence["ratio"], narrative=narrative)
        return {
            "divergence": divergence,
            "synthesis": {
                "low": divergence["low"],
                "high": divergence["high"],
                "assumptions": assumptions,
                "open_questions": questions,
                "narrative": narrative,
            },
        }


def build_competition_subgraph(deps: SupervisorDeps) -> Any:
    """Compile the fan-out / fan-in subgraph. It runs to completion in one ``ainvoke`` and never pauses (no checkpointer)."""

    async def synthesizer(state: CompetitionState) -> dict[str, Any]:
        return await synthesize(state, deps)

    builder = StateGraph(CompetitionState)
    builder.add_node("conservative_estimator", conservative_estimator)
    builder.add_node("aggressive_estimator", aggressive_estimator)
    builder.add_node("synthesizer", synthesizer)
    builder.add_edge(START, "conservative_estimator")  # two edges from START = the same superstep
    builder.add_edge(START, "aggressive_estimator")
    builder.add_edge("conservative_estimator", "synthesizer")  # the join waits for both branches
    builder.add_edge("aggressive_estimator", "synthesizer")
    builder.add_edge("synthesizer", END)
    return builder.compile()


async def run_competition(components: list[Component], matches: list[BudgetMatch], deps: SupervisorDeps) -> dict[str, Any]:
    """Run the subgraph over the shared evidence; returns ``proposals``, ``divergence`` and ``synthesis``."""
    result = await build_competition_subgraph(deps).ainvoke({"components": components, "budget_matches": matches})
    return {
        "proposals": _by_stance(result.get("proposals") or []),
        "divergence": result.get("divergence") or compute_divergence([]),
        "synthesis": result.get("synthesis") or {},
    }
