"""Collection registry for the multi-index retriever (session 10 live).

The corpus is heterogeneous (historical budgets, meeting transcripts, internal technical docs) and lives in one
table per collection. This module is the single place that knows, per collection:

* the ``chunk_type`` stamped on its chunks at ingest and the metadata key holding the parent's traceable id,
* how to read a date from its (divergent) metadata schema, for temporal decay,
* which hard filters (metadata constraints applied before ranking) it understands, and
* the deterministic vocabulary patterns the rule-based router matches.

Pure data and functions: no ORM, no SDK. Persistence maps ``Collection`` to its table (``app/persistence``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from app.embedding_pipeline.schemas import Collection


@dataclass(frozen=True)
class HardFilters:
    """Metadata constraints for a search. An empty/``None`` field means "do not constrain on this axis"."""

    technologies: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()
    min_date: date | None = None  # budgets: year >= min_date.year; transcripts: meeting_date >= min_date
    version: str | None = None  # technical docs only


@dataclass(frozen=True)
class CollectionSpec:
    """Everything the pipeline needs to treat a collection uniformly."""

    collection: Collection
    chunk_type: str  # stamped on every chunk of this collection at ingest
    source_id_key: str  # metadata key holding the parent document's traceable id
    date_key: str | None  # metadata key holding the chunk's date (for temporal decay)
    date_kind: str | None  # "year" (int) | "iso" (YYYY-MM-DD string) | None
    filter_axes: tuple[str, ...] = ()  # the ``HardFilters`` fields this collection understands
    rule_patterns: tuple[str, ...] = field(default_factory=tuple)

    def date_of(self, metadata: dict) -> date | None:
        """Read a :class:`date` from this collection's metadata, or ``None`` (missing, undated or malformed)."""
        if not self.date_key or self.date_kind is None:
            return None
        raw = (metadata or {}).get(self.date_key)
        if raw in (None, ""):
            return None
        try:
            if self.date_kind == "year":
                return date(int(raw), 1, 1)
            if self.date_kind == "iso":
                return date.fromisoformat(str(raw))
        except (ValueError, TypeError):
            return None
        return None

    def applicable_filters(self, filters: HardFilters) -> dict[str, object]:
        """The non-empty ``filters`` axes this collection understands; the rest is ignored."""
        applicable: dict[str, object] = {}
        for axis in self.filter_axes:
            value = getattr(filters, axis)
            if value:
                applicable[axis] = value
        return applicable


# The registry. Order is the canonical "search everything" order (fallback).
COLLECTIONS: dict[Collection, CollectionSpec] = {
    Collection.BUDGETS: CollectionSpec(
        collection=Collection.BUDGETS,
        chunk_type="budget_component",
        source_id_key="budget_id",
        date_key="year",
        date_kind="year",
        filter_axes=("sectors", "technologies", "min_date"),
        rule_patterns=(
            r"\bbudget(s)?\b",
            r"\bquote(s|d)?\b",
            r"\bestimat(e|ed|ion|es)\b",
            r"\bcost(s|ed)?\b",
            r"\bhours?\b",
            r"\bhow much\b",
            r"\bprice(s|d)?\b",
        ),
    ),
    Collection.TRANSCRIPTS: CollectionSpec(
        collection=Collection.TRANSCRIPTS,
        chunk_type="meeting_segment",
        source_id_key="transcript_id",
        date_key="meeting_date",
        date_kind="iso",
        filter_axes=("min_date",),
        rule_patterns=(
            r"\bmeeting(s)?\b",
            r"\btranscript(s)?\b",
            r"\bcall(s)?\b",
            r"\bdiscuss(ed|ion)?\b",
            r"\bclient (said|asked|wants?|mentioned)\b",
            r"\bkick-?off\b",
            r"\bstand-?up\b",
        ),
    ),
    Collection.TECHNICAL_DOCS: CollectionSpec(
        collection=Collection.TECHNICAL_DOCS,
        chunk_type="doc_section",
        source_id_key="doc_id",
        date_key=None,
        date_kind=None,
        filter_axes=("version",),
        rule_patterns=(
            r"\bdocument(ation|s)?\b",
            r"\bspec(ification)?s?\b",
            r"\bAPI reference\b",
            r"\barchitecture\b",
            r"\bhow (do|to) (we|i) (implement|configure|integrate)\b",
            r"\brunbook\b",
            r"\bversion\b",
        ),
    ),
}

ALL_COLLECTIONS: tuple[Collection, ...] = tuple(COLLECTIONS)


def spec_for(collection: Collection) -> CollectionSpec:
    return COLLECTIONS[collection]


def match_rules(query_text: str) -> list[Collection]:
    """Deterministic vocabulary routing (cascade level 1).

    Returns every collection whose vocabulary appears in the query, in registry order. Empty means no rule fired
    (the cascade then escalates to the classifier).
    """
    text = query_text.lower()
    return [
        collection
        for collection, spec in COLLECTIONS.items()
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in spec.rule_patterns)
    ]
