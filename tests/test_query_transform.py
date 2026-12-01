"""Query transform heuristics and schema (pure, no LLM)."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.embedding_pipeline.query_transform import (
    DECOMPOSE,
    DIRECT,
    EXPAND,
    MAX_SUBQUERIES,
    QueryTransformation,
    SubQuery,
    choose_technique,
    direct_plan,
)


def test_choose_technique_by_shape() -> None:
    assert choose_technique("stripe checkout") == DIRECT  # too short
    assert choose_technique("secure mobile banking authentication backend service") == EXPAND
    assert (
        choose_technique(
            "we need oauth and a transaction ledger, plus a stripe checkout, and also "
            "personalized recommendations for the product catalog"
        )
        == DECOMPOSE
    )


def test_multiple_sentences_are_multi_topic() -> None:
    assert choose_technique("Build a loyalty program. Integrate it with SAP billing.") == DECOMPOSE


def test_direct_plan_keeps_the_original_query() -> None:
    plan = direct_plan("anything at all")
    assert plan.technique == DIRECT
    assert [sq.query for sq in plan.subqueries] == ["anything at all"]


def test_schema_caps_subqueries_and_requires_one() -> None:
    too_many = [SubQuery(topic=f"t{i}", query=f"q{i}") for i in range(MAX_SUBQUERIES + 1)]
    with pytest.raises(ValidationError):
        QueryTransformation(subqueries=too_many)
    with pytest.raises(ValidationError):
        QueryTransformation(subqueries=[])
    assert len(QueryTransformation(subqueries=too_many[:MAX_SUBQUERIES]).subqueries) == MAX_SUBQUERIES


def test_new_retrieval_settings_defaults() -> None:
    s = Settings(app_env="test", log_level="INFO", _env_file=None)
    assert s.retrieval_routing_enabled is True and s.query_transform_enabled is True
    assert s.temporal_decay_enabled is False and s.temporal_decay_half_life_days == 900
    assert s.query_max_subqueries == 4 and s.router_max_targets == 3
    assert "/" in s.router_model and "/" in s.query_transform_model
