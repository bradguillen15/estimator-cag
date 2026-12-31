"""The four specialised agents: ``(state, deps) -> partial update`` functions the supervisor dispatches.

=========================  =====================================================
agent                      tools (``privilege.AGENT_PRIVILEGES``)
=========================  =====================================================
``requirements_extractor``  none: two structured LLM calls (extraction, classification)
``budget_searcher``         ``search_budgets``
``estimate_generator``      ``calculate_estimate`` (deterministic: median reference + 15% contingency)
``coherence_validator``     ``validate_estimate`` plus a deterministic confidence score
``persistence_agent``       ``save_estimate`` (session 14 live; sandboxed, after the gate, ``sandbox.py``)
=========================  =====================================================

Every tool call goes through ``guarded_dispatch``, never ``deps.tools`` directly; the contributions an agent collects are
returned in ``agent_contributions`` so the audit trail is assembled by the reducer. Hours never come from model text: the
estimate is the output of ``calculate_estimate`` over the references the searcher gathered.

The estimate shape (engineer-hours)::

    {"components": [{"name", "category", "estimated_hours", "reference_amounts", "reference_count", "unbudgeted"}],
     "total_hours", "contingency_factor", "summary"}

The validator writes FACTS (``confidence``, ``out_of_range``, ``grounded_components``); the gate owns the verdict.

Session 14 live, both behind flags carried by ``SupervisorDeps``: with ``competition_enabled`` the estimate step also runs the
competition (``competition.py``) and attaches ``range`` / ``assumptions`` / ``open_questions`` to the estimate, and the validator
subtracts ``divergence_penalty * ratio`` from the confidence; with ``persistence_enabled`` the validator raises the
``persist_requested`` fact (the gate then always pauses) and ``persistence_agent`` runs after an approving gate.
"""

import asyncio
from time import perf_counter
from typing import Any

import logfire
import structlog

from app.prompts.loader import render_supervisor_classification_prompt, render_supervisor_extraction_prompt
from app.services.graph.supervisor.competition import run_competition
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.privilege import guarded_dispatch, record_model_action
from app.services.graph.supervisor.sandbox import PERSISTENCE_AGENT, SAVE_ESTIMATE_TOOL, ActionRequest, execute_guarded
from app.services.graph.supervisor.schemas import ComponentClassification, RequirementsExtraction
from app.services.graph.supervisor.state import BudgetMatch, Component, SupervisorState

log = structlog.get_logger()

# Confidence ceiling when every component is grounded and the guardrails raise nothing; scaled down from there.
_BASE_CONFIDENCE = 0.9
_ISSUE_PENALTY = 0.1
_RANGE_ISSUE_MARKER = "outside the plausible range"


def _step_of(state: SupervisorState) -> int:
    """The supervisor step that dispatched this agent: the same ``step`` as its ``routing_history`` row."""
    return max(int(state.get("supervisor_steps") or 0) - 1, 0)


def _norm(name: str) -> str:
    return " ".join(str(name).lower().split())


def references_for(component: str, matches: list[BudgetMatch]) -> list[float]:
    """Every historical amount (hours) recorded for ``component`` (name-normalised)."""
    target = _norm(component)
    return [float(m["amount"]) for m in matches if _norm(m.get("component", "")) == target]


async def requirements_extractor(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """Transcript -> requirements -> components. TWO structured LLM calls, ZERO tools (its privilege set is empty)."""
    with logfire.span("agent: requirements_extractor"):
        step, estimation_id = _step_of(state), state.get("estimation_id")
        model = deps.extraction_model

        started = perf_counter()
        system, user = render_supervisor_extraction_prompt(state["transcript"])
        extraction = await asyncio.to_thread(deps.provider.complete_structured, system, user, RequirementsExtraction, model)
        requirements = [r.strip() for r in extraction.requirements if r.strip()]
        extract_row = record_model_action(
            "requirements_extractor",
            "extract_requirements",
            step=step,
            estimation_id=estimation_id,
            model=model,
            summary=f"{len(requirements)} requirements extracted from the transcript",
            duration_ms=int((perf_counter() - started) * 1000),
        )

        started = perf_counter()
        system, user = render_supervisor_classification_prompt(requirements)
        classification = await asyncio.to_thread(deps.provider.complete_structured, system, user, ComponentClassification, model)
        components: list[Component] = [
            {"name": c.name.strip(), "category": c.category.strip()} for c in classification.components if c.name.strip()
        ]
        # References are matched by component name: a repeated name gets a number so it keeps its own.
        names = [_norm(c["name"]) for c in components]
        for index, component in enumerate(components):
            number, name = 1, component["name"]
            while _norm(name) in names[:index] or (number > 1 and _norm(name) in names):
                number += 1
                name = f"{component['name']} ({number})"
            component["name"], names[index] = name, _norm(name)
        classify_row = record_model_action(
            "requirements_extractor",
            "classify_components",
            step=step,
            estimation_id=estimation_id,
            model=model,
            summary=f"{len(components)} components: " + ", ".join(c["name"] for c in components[:5]),
            duration_ms=int((perf_counter() - started) * 1000),
        )
        log.info("supervisor_agent_requirements_extractor", requirements=len(requirements), components=len(components))
        return {"requirements": requirements, "components": components, "agent_contributions": [extract_row, classify_row]}


async def budget_searcher(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """One ``search_budgets`` per component. A failing search is SOFT: an error line, the other components keep theirs."""
    with logfire.span("agent: budget_searcher"):
        step, estimation_id = _step_of(state), state.get("estimation_id")
        matches: list[BudgetMatch] = []
        contributions: list[dict[str, Any]] = []
        errors: list[str] = []

        for component in state.get("components") or []:
            result, contribution = await guarded_dispatch(
                deps,
                "budget_searcher",
                "search_budgets",
                {"query": component["name"], "filters": {"sectors": None, "component_type": component["category"]}},
                step=step,
                estimation_id=estimation_id,
            )
            contributions.append(contribution)
            if result.get("error"):
                errors.append(f"budget search failed for {component['name']!r}: {str(result.get('summary') or result['error'])[:160]}")
                continue
            for item in result.get("items") or []:
                if item.get("estimated_hours") is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item.get("budget_id"),
                        "chunk_id": item.get("chunk_id"),
                        "amount": float(item["estimated_hours"]),
                        "distance": float(item.get("distance") or 0.0),
                    }
                )

        log.info("supervisor_agent_budget_searcher", components=len(state.get("components") or []), matches=len(matches))
        update: dict[str, Any] = {"budget_matches": matches, "agent_contributions": contributions}
        if errors:
            update["errors"] = errors
        return update


async def estimate_generator(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """Cost every component with the deterministic ``calculate_estimate`` tool. No LLM: the hours are reproducible."""
    with logfire.span("agent: estimate_generator"):
        step, estimation_id = _step_of(state), state.get("estimation_id")
        components = state.get("components") or []
        matches = state.get("budget_matches") or []
        refs = [references_for(c["name"], matches) for c in components]

        result, contribution = await guarded_dispatch(
            deps,
            "estimate_generator",
            "calculate_estimate",
            {"components": [{"name": c["name"], "reference_amounts": r} for c, r in zip(components, refs, strict=True)]},
            step=step,
            estimation_id=estimation_id,
        )
        if result.get("error"):
            message = f"estimate calculation failed: {str(result.get('summary') or result['error'])[:160]}"
            log.warning("supervisor_agent_estimate_generator_failed", error=message)
            return {"errors": [message], "status": "needs_review", "agent_contributions": [contribution]}

        costed = result.get("components") or []
        estimate = {
            "components": [
                {
                    "name": row["name"],
                    "category": component["category"],
                    "estimated_hours": row["estimated_hours"],
                    "reference_amounts": reference,
                    "reference_count": row["reference_count"],
                    "unbudgeted": row["unbudgeted"],
                }
                for row, component, reference in zip(costed, components, refs, strict=True)
            ],
            "total_hours": result["total_hours"],
            "contingency_factor": result.get("contingency_factor"),
            "summary": result.get("summary"),
        }
        log.info("supervisor_agent_estimate_generator", components=len(costed), total_hours=estimate["total_hours"])
        update: dict[str, Any] = {"estimate": estimate, "agent_contributions": [contribution]}
        if deps.competition_enabled:
            update = await _compete(state, deps, update, step=step, estimation_id=estimation_id)
        return update


async def _compete(
    state: SupervisorState, deps: SupervisorDeps, update: dict[str, Any], *, step: int, estimation_id: str | None
) -> dict[str, Any]:
    """Run the two-stance competition over the evidence the base estimate used and fold its result into ``update``.

    The estimate stays the deterministic point estimate (the validator reads the same shape); the competition adds the RANGE
    (conservative vs aggressive total, never their average) and the synthesizer's assumptions and open questions. The divergence
    goes to the state as a FACT for the validator.
    """
    with logfire.span("agent: estimate_generator (competition)"):
        result = await run_competition(state.get("components") or [], state.get("budget_matches") or [], deps)
        synthesis, divergence, proposals = result["synthesis"], result["divergence"], result["proposals"]
        estimate = {
            **update["estimate"],
            "range": {"low": synthesis.get("low"), "high": synthesis.get("high")},
            "assumptions": synthesis.get("assumptions") or [],
            "open_questions": synthesis.get("open_questions") or [],
        }
        rows = [
            record_model_action(
                "estimate_generator",
                f"competition_{proposal['stance']}",
                step=step,
                estimation_id=estimation_id,
                summary=f"{proposal['stance']} total = {proposal['total_hours']}h (p{int(proposal['percentile'] * 100)} + {int(proposal['contingency'] * 100)}%)",
            )
            for proposal in proposals
        ]
        rows.append(
            record_model_action(
                "estimate_generator",
                "competition_synthesis",
                step=step,
                estimation_id=estimation_id,
                model=deps.extraction_model,
                summary=f"range {synthesis.get('low')}..{synthesis.get('high')}h, divergence {divergence['ratio']} ({divergence['level']}), "
                f"narrative {synthesis.get('narrative')}",
            )
        )
        return {
            **update,
            "estimate": estimate,
            "proposals": proposals,
            "divergence": divergence,
            "synthesis": synthesis,
            "agent_contributions": [*update["agent_contributions"], *rows],
        }


def confidence_score(grounded: int, total: int, issues: int) -> float:
    """Deterministic 0..1 confidence: the ceiling scaled by the grounded fraction, minus a penalty per guardrail issue.

    Reproducible and unit-testable on purpose: it is what the human-review trigger reads, so no model self-report can carry an
    ungrounded estimate past the gate.
    """
    ratio = grounded / total if total else 0.0
    return round(max(0.0, min(1.0, _BASE_CONFIDENCE * ratio - _ISSUE_PENALTY * issues)), 3)


def apply_divergence_penalty(confidence: float, divergence: dict[str, Any] | None, penalty: float) -> float:
    """Fold the estimators' disagreement into the confidence the gate reads: ``confidence - penalty * min(ratio, 1)``.

    Pure. No divergence (competition off) or a zero ratio leaves the confidence untouched, so the pre-work path is unchanged.
    A wide spread is structural uncertainty the grounding cannot see, so it must be able to trip the gate on its own.
    """
    ratio = float((divergence or {}).get("ratio") or 0.0)
    if ratio <= 0.0:
        return confidence
    return round(max(0.0, min(1.0, confidence - penalty * min(ratio, 1.0))), 3)


async def coherence_validator(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """Run ``validate_estimate`` over the estimate and publish the FACTS the gate reads (never the verdict)."""
    with logfire.span("agent: coherence_validator"):
        step, estimation_id = _step_of(state), state.get("estimation_id")
        estimate = state.get("estimate") or {}
        components = estimate.get("components") or []
        grounded = sum(1 for c in components if c.get("reference_amounts"))

        result, contribution = await guarded_dispatch(
            deps,
            "coherence_validator",
            "validate_estimate",
            {
                "components": [
                    {
                        "name": c.get("name") or "?",
                        "estimated_hours": c.get("estimated_hours") or 0.0,
                        "reference_amounts": c.get("reference_amounts") or [],
                    }
                    for c in components
                ],
                "total_hours": estimate.get("total_hours") or 0.0,
            },
            step=step,
            estimation_id=estimation_id,
        )
        if result.get("error"):
            # No verdict from the tool: the estimate is unvouched, so confidence is 0 and the gate sends it to a human.
            message = f"estimate validation failed: {str(result.get('summary') or result['error'])[:160]}"
            failed: dict[str, Any] = {
                "status": "needs_review",
                "validation": result,
                "confidence": 0.0,
                "out_of_range": False,
                "grounded_components": grounded,
                "errors": [message],
                "agent_contributions": [contribution],
            }
            if deps.persistence_enabled:
                failed["persist_requested"] = True
            return failed

        issues = list(result.get("issues") or [])
        confidence = apply_divergence_penalty(
            confidence_score(grounded, len(components), len(issues)), state.get("divergence"), deps.divergence_penalty
        )
        log.info(
            "supervisor_agent_coherence_validator", issues=len(issues), confidence=confidence, grounded=grounded, total=len(components)
        )
        update: dict[str, Any] = {
            "status": "validated" if not issues else "needs_review",
            "validation": result,
            "confidence": confidence,
            "out_of_range": any(_RANGE_ISSUE_MARKER in issue for issue in issues),
            "grounded_components": grounded,
            "agent_contributions": [contribution],
        }
        if issues:
            update["errors"] = issues
        if deps.persistence_enabled:
            update["persist_requested"] = True  # an irreversible write is queued: the gate must pause to authorize it
        return update


async def persistence_agent(state: SupervisorState, deps: SupervisorDeps) -> dict[str, Any]:
    """Save the estimate: the ONLY write in the system, and it goes through the sandbox (``sandbox.execute_guarded``).

    It runs after the gate. The write is IRREVERSIBLE, so the guard defers it unless the state records a human approve/adjust:
    the gate's pause IS the authorization, and a rejected (or never reviewed) estimate is never saved. A denied or deferred
    attempt is audited and leaves ``saved = {"ok": False, ...}``. The store is write-once per run, so a replay of this node
    cannot write twice.
    """
    with logfire.span("agent: persistence_agent"):
        step, estimation_id = _step_of(state), state.get("estimation_id")
        if deps.store is None:  # build_supervisor_graph refuses this configuration; never write without a target
            raise RuntimeError("persistence_agent needs SupervisorDeps.store")
        request = ActionRequest(
            agent=PERSISTENCE_AGENT,
            tool=SAVE_ESTIMATE_TOOL,
            args={"estimation_id": estimation_id, "estimate": state.get("estimate") or {}},
            estimation_id=estimation_id,
            step=step,
        )
        result, contribution = await execute_guarded(request, dict(state), deps.store, preview_chars=deps.audit_args_preview_chars)
        log.info("supervisor_agent_persistence", outcome=contribution["outcome"])
        return {"saved": result, "agent_contributions": [contribution]}
