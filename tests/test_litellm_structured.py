"""LiteLLMProvider.complete_structured: the schema travels as response_format and the reply is validated."""

from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel

from app.exceptions import LLMProviderError
from app.services.llm.base import GenerationMetrics, StructuredLLMProvider
from app.services.llm.litellm import LiteLLMProvider

_MODELS = ["anthropic/claude-sonnet-5-5", "openai/gpt-test"]
_KEYS = {"anthropic": "key-a", "openai": "key-o"}


class Verdict(BaseModel):
    label: str
    score: int


def _response(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=SimpleNamespace(cached_tokens=0)),
    )


class FakeCompletion:
    def __init__(self, *behaviours: Any) -> None:
        self._behaviours = list(behaviours)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        behaviour = self._behaviours.pop(0)
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour


def _provider(fake: FakeCompletion) -> LiteLLMProvider:
    return LiteLLMProvider(models=_MODELS, api_keys=_KEYS, completion=fake)


def test_returns_a_validated_instance_and_sends_the_schema() -> None:
    fake = FakeCompletion(_response('{"label": "ok", "score": 3}'))
    metrics = GenerationMetrics(model="")
    result = _provider(fake).complete_structured("sys", "usr", Verdict, metrics=metrics)
    assert result == Verdict(label="ok", score=3)
    call = fake.calls[0]
    assert call["response_format"] is Verdict
    assert call["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    assert (metrics.model, metrics.input_tokens, metrics.output_tokens) == (_MODELS[0], 10, 5)


def test_pinned_model_skips_the_fallback_chain() -> None:
    fake = FakeCompletion(_response('{"label": "ok", "score": 1}'))
    _provider(fake).complete_structured("s", "u", Verdict, model="openai/gpt-4o-mini")
    assert [c["model"] for c in fake.calls] == ["openai/gpt-4o-mini"]
    assert fake.calls[0]["api_key"] == "key-o"


def test_invalid_json_falls_back_to_the_next_model() -> None:
    fake = FakeCompletion(_response("not json"), _response('{"label": "ok", "score": 2}'))
    result = _provider(fake).complete_structured("s", "u", Verdict)
    assert result.score == 2
    assert [c["model"] for c in fake.calls] == _MODELS


def test_schema_mismatch_everywhere_raises_a_safe_provider_error() -> None:
    fake = FakeCompletion(_response('{"label": "x"}'), _response('{"label": 1, "score": "a"}'))
    with pytest.raises(LLMProviderError) as exc_info:
        _provider(fake).complete_structured("s", "u", Verdict)
    assert "label" not in str(exc_info.value)


def test_empty_reply_and_transport_error_are_provider_errors() -> None:
    fake = FakeCompletion(_response(None), RuntimeError("sk-SECRET boom"))
    with pytest.raises(LLMProviderError) as exc_info:
        _provider(fake).complete_structured("s", "u", Verdict)
    assert "SECRET" not in str(exc_info.value)


def test_default_path_uses_litellm_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs)
        return _response('{"label": "ok", "score": 7}')

    monkeypatch.setattr(litellm, "completion", fake_completion)
    provider = LiteLLMProvider(models=_MODELS, api_keys=_KEYS)
    assert provider.complete_structured("s", "u", Verdict).score == 7
    assert seen["response_format"] is Verdict


def test_provider_satisfies_the_structured_protocol() -> None:
    provider: StructuredLLMProvider = LiteLLMProvider(models=_MODELS, api_keys=_KEYS)
    assert callable(provider.complete_structured)
