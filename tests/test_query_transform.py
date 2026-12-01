"""Query transform heuristics and schema (pure, no LLM)."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.exceptions import LLMProviderError
from app.embedding_pipeline.query_transform import (
    DECOMPOSE,
    DIRECT,
    EXPAND,
    MAX_SUBQUERIES,
    QueryTransformation,
    SubQuery,
    choose_technique,
    direct_plan,
    transform_query,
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


class FakeStructuredProvider:
    """Records calls; returns the scripted transformation or raises."""

    def __init__(self, transformation: QueryTransformation | None = None, error: Exception | None = None) -> None:
        self._transformation = transformation
        self._error = error
        self.calls: list[dict] = []

    def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):
        self.calls.append({"system": system_prompt, "user": user_prompt, "schema": schema, "model": model})
        if self._error:
            raise self._error
        return self._transformation


_MULTI = "oauth and a ledger, plus stripe checkout, and also recommendations for the catalog"


def test_disabled_returns_single_direct_query_without_llm() -> None:
    fake = FakeStructuredProvider()
    plan = transform_query("a moderately long single-topic query here", fake, enabled=False)
    assert plan.technique == DIRECT and len(plan.subqueries) == 1
    assert fake.calls == []


def test_short_query_passes_through_without_llm() -> None:
    fake = FakeStructuredProvider()
    assert transform_query("stripe checkout", fake).technique == DIRECT
    assert fake.calls == []


def test_decomposition_parses_caps_and_forwards_model() -> None:
    transformation = QueryTransformation(subqueries=[SubQuery(topic=f"t{i}", query=f"q{i}") for i in range(4)])
    fake = FakeStructuredProvider(transformation)
    plan = transform_query(_MULTI, fake, max_subqueries=2, model="openai/gpt-4o-mini")
    assert plan.technique == DECOMPOSE and len(plan.subqueries) == 2
    assert len(fake.calls) == 1
    assert fake.calls[0]["schema"] is QueryTransformation and fake.calls[0]["model"] == "openai/gpt-4o-mini"


def test_expansion_uses_the_expand_prompt() -> None:
    fake = FakeStructuredProvider(QueryTransformation(subqueries=[SubQuery(topic="a", query="b")]))
    plan = transform_query("secure mobile banking authentication backend service", fake)
    assert plan.technique == EXPAND
    assert "SAME intent" in fake.calls[0]["system"]


def test_generation_failure_degrades_to_direct() -> None:
    fake = FakeStructuredProvider(error=LLMProviderError("down"))
    plan = transform_query("secure mobile banking authentication backend service", fake)
    assert plan.technique == DIRECT
    assert [sq.query for sq in plan.subqueries] == ["secure mobile banking authentication backend service"]
