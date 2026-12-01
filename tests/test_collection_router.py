"""Cascade router: explicit, rules, classifier (fake provider), fallback and the disabled flag."""

from app.embedding_pipeline.collection_router import RouteClassification, route
from app.embedding_pipeline.collections import ALL_COLLECTIONS
from app.embedding_pipeline.schemas import Collection
from app.exceptions import LLMProviderError


class FakeProvider:
    def __init__(self, classification: RouteClassification | None = None, *, fail: bool = False) -> None:
        self._classification = classification
        self._fail = fail
        self.calls = 0
        self.model_seen: str | None = None

    def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):
        self.calls += 1
        self.model_seen = model
        if self._fail:
            raise LLMProviderError("api down")
        return self._classification


_NO_VOCABULARY = "a query with no routing vocabulary at all"


def test_explicit_collections_short_circuit_the_cascade() -> None:
    provider = FakeProvider(RouteClassification(targets=[Collection.BUDGETS], reason="x"))

    decision = route("anything", provider, explicit=[Collection.TRANSCRIPTS])

    assert (decision.level, decision.targets) == ("explicit", [Collection.TRANSCRIPTS])
    assert provider.calls == 0


def test_rules_win_before_the_classifier() -> None:
    provider = FakeProvider(RouteClassification(targets=[Collection.BUDGETS], reason="x"))

    decision = route("what did the client say in the meeting", provider)

    assert (decision.level, decision.targets) == ("rules", [Collection.TRANSCRIPTS])
    assert provider.calls == 0


def test_classifier_runs_when_no_rule_fires() -> None:
    provider = FakeProvider(
        RouteClassification(targets=[Collection.BUDGETS, Collection.TRANSCRIPTS], reason="spans both")
    )

    decision = route(_NO_VOCABULARY, provider, model="openai/gpt-4o-mini")

    assert decision.level == "classifier"
    assert decision.targets == [Collection.BUDGETS, Collection.TRANSCRIPTS]
    assert decision.reason == "spans both"
    assert (provider.calls, provider.model_seen) == (1, "openai/gpt-4o-mini")


def test_classifier_failure_degrades_to_fallback() -> None:
    decision = route(_NO_VOCABULARY, FakeProvider(fail=True))

    assert decision.level == "fallback"
    assert set(decision.targets) == set(ALL_COLLECTIONS)


def test_fallback_without_provider_or_with_classifier_disabled() -> None:
    assert route(_NO_VOCABULARY).level == "fallback"
    provider = FakeProvider(RouteClassification(targets=[Collection.BUDGETS], reason="x"))
    assert route("xyzzy", provider, rules_enabled=False, classifier_enabled=False).level == "fallback"
    assert provider.calls == 0


def test_targets_are_capped_and_deduped() -> None:
    provider = FakeProvider(RouteClassification(targets=[Collection.BUDGETS, Collection.BUDGETS], reason="dup"))
    decision = route("no vocabulary", provider, max_targets=1, rules_enabled=False)
    assert decision.targets == [Collection.BUDGETS]

    many = route("budget meeting documentation", max_targets=2)
    assert many.targets == [Collection.BUDGETS, Collection.TRANSCRIPTS]


def test_disabled_flag_searches_everything_without_touching_the_provider() -> None:
    provider = FakeProvider(RouteClassification(targets=[Collection.BUDGETS], reason="x"))

    decision = route("what did the client say in the meeting", provider, enabled=False)

    assert decision.level == "disabled"
    assert set(decision.targets) == set(ALL_COLLECTIONS)
    assert provider.calls == 0
    # An explicit contract still wins over the flag.
    assert route("x", provider, explicit=[Collection.TECHNICAL_DOCS], enabled=False).level == "explicit"
