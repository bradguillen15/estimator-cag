"""Multi-index routing in a cascade of increasing cost (session 10 live).

Searching every collection on every query lets the dominant type flood the top-k, so the router decides WHICH
collections to search. The cheapest signal that suffices wins:

0. **Explicit**: the caller named the collections. The best router is no router.
1. **Rules**: deterministic vocabulary patterns (``collections.match_rules``); no LLM.
2. **Classifier**: an LLM with structured output emits 1 to ``ROUTER_MAX_TARGETS`` targets plus a reason. Ambiguity is
   modelled as several targets, never a confidence threshold.
3. **Fallback**: search every collection. Graceful degradation, never worse than the single-index world.

``enabled=False`` (``RETRIEVAL_ROUTING_ENABLED``) skips the cascade and searches everything. The classifier goes
through an injected ``StructuredLLMProvider``; this module never imports an SDK. Every decision is logged.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from app.embedding_pipeline.collections import ALL_COLLECTIONS, match_rules
from app.embedding_pipeline.schemas import Collection
from app.services.llm.base import StructuredLLMProvider

log = structlog.get_logger()

# Schema-level cap of classifier targets (the runtime cap, from settings, is lower or equal).
MAX_TARGETS = 3


class RouteClassification(BaseModel):
    """Structured output of the LLM router (closed target set)."""

    targets: list[Collection] = Field(
        min_length=1,
        max_length=MAX_TARGETS,
        description="Which collections to search. One per genuinely relevant source type; model ambiguity as "
        "several targets, not a maybe.",
    )
    reason: str = Field(description="One sentence justifying the routing choice.")


@dataclass(frozen=True)
class RoutingDecision:
    """Where the query is routed and how that was decided."""

    targets: list[Collection]
    level: str  # "explicit" | "rules" | "classifier" | "fallback" | "disabled"
    reason: str


CLASSIFIER_SYSTEM_PROMPT = (
    "You route a search query to the document collections most likely to answer it. The collections are:\n"
    "- budgets: historical project budgets/quotes with components, hours and costs.\n"
    "- transcripts: client meeting transcripts (what was discussed and decided).\n"
    "- technical_docs: internal technical documentation, specs and API references.\n"
    "Return between 1 and 3 targets. Pick MORE than one only when the query genuinely spans several source types; "
    "ambiguity is several targets, not a guess. Always add a one-sentence reason. Never invent collections."
)


def route(
    query_text: str,
    provider: StructuredLLMProvider | None = None,
    *,
    explicit: list[Collection] | None = None,
    enabled: bool = True,
    rules_enabled: bool = True,
    classifier_enabled: bool = True,
    max_targets: int = MAX_TARGETS,
    model: str | None = None,
) -> RoutingDecision:
    """Resolve the target collections through the cascade (sync; callers may thread it)."""
    max_targets = max(1, max_targets)

    if explicit:
        targets = list(dict.fromkeys(explicit))[:max_targets]
        return _decided(RoutingDecision(targets, "explicit", "Caller specified collections."))

    if not enabled:
        return _decided(RoutingDecision(list(ALL_COLLECTIONS), "disabled", "Routing disabled; searching all collections."))

    if rules_enabled:
        hits = match_rules(query_text)
        if hits:
            targets = hits[:max_targets]
            reason = f"Vocabulary matched collections: {', '.join(t.value for t in targets)}."
            return _decided(RoutingDecision(targets, "rules", reason))

    if classifier_enabled and provider is not None:
        try:
            classification = provider.complete_structured(
                CLASSIFIER_SYSTEM_PROMPT, query_text, RouteClassification, model=model
            )
            targets = list(dict.fromkeys(classification.targets))[:max_targets]
            return _decided(RoutingDecision(targets, "classifier", classification.reason))
        except Exception as exc:  # noqa: BLE001 - classifier failure degrades to the fallback.
            log.warning("routing_classifier_failed", error_type=type(exc).__name__, error=str(exc)[:200])

    return _decided(
        RoutingDecision(list(ALL_COLLECTIONS), "fallback", "No rule or classifier signal; searching all collections.")
    )


def _decided(decision: RoutingDecision) -> RoutingDecision:
    log.info(
        "routing_decided", level=decision.level, targets=[t.value for t in decision.targets], reason=decision.reason
    )
    return decision
