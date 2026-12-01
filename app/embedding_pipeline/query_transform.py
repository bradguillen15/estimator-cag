"""Query expansion and decomposition (session 10 live): schemas, prompts, heuristic and the LLM path.

Two DISTINCT techniques; the question that tells them apart is "one thing said many ways, or many things at once?".

* **Expansion (multi-query)**: N reformulations of the SAME intent. Fights vocabulary mismatch. Fused by consensus
  (RRF): a chunk many variants agree on rises.
* **Decomposition**: independent sub-queries, one per TOPIC. Fights the averaged embedding of a multi-topic query
  ("near everything, near nothing"). Fused by coverage (round-robin): every topic gets representation.

Which one (if any) to apply is a cheap heuristic on the query's length and structure. The LLM call goes through an
injected structured-output provider (see ``app/services/llm``); this module never imports an SDK.

A failure of the LLM call (or ``enabled=False``) degrades to the original query, so retrieval never depends on the
transformer succeeding.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from pydantic import BaseModel, Field

from app.services.llm.base import StructuredLLMProvider

logger = structlog.get_logger()

# Technique labels (they also select the fusion strategy downstream).
DIRECT = "direct"
EXPAND = "expand"
DECOMPOSE = "decompose"

# Hard cap of sub-queries; enforced in the schema, the prompts and (lower, from settings) at runtime.
MAX_SUBQUERIES = 4

# Heuristic thresholds (deliberately simple).
_SHORT_WORDS = 6  # fewer words: pass through untouched
_LONG_WORDS = 25  # at least this many: treat as multi-topic
_MULTITOPIC_CONNECTORS = 2  # this many joins ("and", commas, semicolons, "plus", "also") imply multi-topic


class SubQuery(BaseModel):
    """One generated query plus the topic it covers (the topic aids logging and coverage checks)."""

    topic: str = Field(description="Short label of the angle/topic this query covers.")
    query: str = Field(description="A self-contained search query in English.")


class QueryTransformation(BaseModel):
    """Structured output: 1 to ``MAX_SUBQUERIES`` sub-queries."""

    subqueries: list[SubQuery] = Field(min_length=1, max_length=MAX_SUBQUERIES)


@dataclass(frozen=True)
class QueryPlan:
    """The chosen technique and the sub-queries to run."""

    technique: str  # DIRECT | EXPAND | DECOMPOSE
    subqueries: list[SubQuery]


EXPAND_SYSTEM_PROMPT = (
    "Rewrite the user's search query into several alternative formulations of the SAME intent, to beat "
    "vocabulary mismatch. Keep every exact domain term (product names, technologies, acronyms like Stripe, SAP, "
    "OAuth) verbatim. Do NOT add requirements the query does not state. Produce at most 4 variants; fewer is "
    "better. Each variant must stand on its own. All output in English."
)

DECOMPOSE_SYSTEM_PROMPT = (
    "Break the user's query into independent sub-queries, ONE per distinct topic, so each can be searched on its "
    "own (the query bundles several topics whose average embedding is near nothing). Keep every exact domain term "
    "(Stripe, SAP, OAuth, etc.) verbatim. Do NOT invent requirements. At most 4 sub-queries; if there is really "
    "one topic, return a single clean sub-query. All output in English."
)


def choose_technique(query_text: str) -> str:
    """Pick a technique from the query's shape (length and topic connectors)."""
    words = len(query_text.split())
    if words < _SHORT_WORDS:
        return DIRECT

    lowered = query_text.lower()
    connectors = (
        lowered.count(" and ")
        + query_text.count(",")
        + query_text.count(";")
        + lowered.count(" plus ")
        + lowered.count(" also ")
    )
    sentences = sum(query_text.count(mark) for mark in ".!?")
    if words >= _LONG_WORDS or connectors >= _MULTITOPIC_CONNECTORS or sentences >= 2:
        return DECOMPOSE
    return EXPAND


def direct_plan(query_text: str) -> QueryPlan:
    """The pass-through plan: the original query, untouched."""
    return QueryPlan(DIRECT, [SubQuery(topic="original", query=query_text)])


def transform_query(
    query_text: str,
    provider: StructuredLLMProvider,
    *,
    enabled: bool = True,
    model: str | None = None,
    max_subqueries: int = MAX_SUBQUERIES,
) -> QueryPlan:
    """Return the sub-queries to run for ``query_text`` and the technique used (sync; callers may thread it).

    ``DIRECT`` queries never reach the model. Any failure degrades to a single direct query.
    """
    technique = choose_technique(query_text) if enabled else DIRECT
    if technique == DIRECT:
        logger.info("query_transform_decided", technique=DIRECT, subqueries=1)
        return direct_plan(query_text)

    system_prompt = EXPAND_SYSTEM_PROMPT if technique == EXPAND else DECOMPOSE_SYSTEM_PROMPT
    try:
        result = provider.complete_structured(system_prompt, query_text, QueryTransformation, model=model)
        subqueries = result.subqueries[: max(1, max_subqueries)]
    except Exception as exc:  # noqa: BLE001 - degrade to the original query, never fail retrieval.
        logger.warning(
            "query_transform_failed", technique=technique, error_type=type(exc).__name__, error=str(exc)[:200]
        )
        return direct_plan(query_text)

    logger.info(
        "query_transform_decided", technique=technique, subqueries=len(subqueries), topics=[sq.topic for sq in subqueries]
    )
    return QueryPlan(technique, subqueries)
