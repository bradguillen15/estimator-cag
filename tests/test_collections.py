"""Collection registry: rule routing, date extraction for decay and the hard-filter axes (pure, no DB)."""

from datetime import date

from app.embedding_pipeline.collections import (
    ALL_COLLECTIONS,
    HardFilters,
    match_rules,
    spec_for,
)
from app.embedding_pipeline.schemas import Collection


def test_registry_covers_every_collection() -> None:
    assert set(ALL_COLLECTIONS) == set(Collection)
    assert spec_for(Collection.TRANSCRIPTS).chunk_type == "meeting_segment"
    assert spec_for(Collection.TECHNICAL_DOCS).chunk_type == "doc_section"
    assert spec_for(Collection.BUDGETS).chunk_type == "budget_component"


def test_rules_route_by_vocabulary() -> None:
    assert match_rules("how much did the budget cost in hours") == [Collection.BUDGETS]
    assert match_rules("what did the client say in the kickoff meeting") == [Collection.TRANSCRIPTS]
    assert match_rules("API reference for the architecture spec") == [Collection.TECHNICAL_DOCS]
    assert match_rules("the weather today") == []  # no signal: escalate


def test_date_extraction_per_collection() -> None:
    assert spec_for(Collection.BUDGETS).date_of({"year": 2021}) == date(2021, 1, 1)
    assert spec_for(Collection.TRANSCRIPTS).date_of({"meeting_date": "2023-09-10"}) == date(2023, 9, 10)
    # Technical docs carry no usable date; bad or missing values degrade to None.
    assert spec_for(Collection.TECHNICAL_DOCS).date_of({"version": "v1.4"}) is None
    assert spec_for(Collection.BUDGETS).date_of({}) is None
    assert spec_for(Collection.TRANSCRIPTS).date_of({"meeting_date": "not-a-date"}) is None


def test_hard_filters_keep_only_axes_the_collection_understands() -> None:
    filters = HardFilters(
        technologies=("node",), sectors=("ecommerce",), min_date=date(2023, 1, 1), version="v3.2"
    )
    assert set(spec_for(Collection.BUDGETS).applicable_filters(filters)) == {"sectors", "technologies", "min_date"}
    assert set(spec_for(Collection.TRANSCRIPTS).applicable_filters(filters)) == {"min_date"}
    assert set(spec_for(Collection.TECHNICAL_DOCS).applicable_filters(filters)) == {"version"}
    assert spec_for(Collection.BUDGETS).applicable_filters(HardFilters()) == {}
