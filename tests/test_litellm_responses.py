"""LiteLLMResponsesProvider: request params, normalization of a turn and error translation (no real API)."""

import asyncio
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel

from app.config import Settings
from app.exceptions import LLMProviderError
from app.services.llm.factory import get_responses_provider
from app.services.llm.responses import LiteLLMResponsesProvider, normalize_response


class Schema(BaseModel):
    answer: str


def _response() -> SimpleNamespace:
    return SimpleNamespace(
        id="resp_1",
        output=[
            SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text="Search first.")]),
            SimpleNamespace(type="function_call", call_id="c1", name="search_budgets", arguments='{"query": "x"}'),
            {"type": "function_call", "call_id": "c2", "name": "calculate_estimate", "arguments": "{}"},
            SimpleNamespace(type="message", content=[SimpleNamespace(text="hi")]),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=4),
    )


class FakeAResponses:
    def __init__(self, behaviour: Any) -> None:
        self.behaviour, self.calls = behaviour, []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return self.behaviour


def test_normalize_reads_typed_and_dict_items() -> None:
    turn = normalize_response(_response())
    assert turn.response_id == "resp_1"
    assert [(c.call_id, c.name) for c in turn.tool_calls] == [("c1", "search_budgets"), ("c2", "calculate_estimate")]
    assert turn.reasoning_summary == "Search first."
    assert turn.text == "hi"
    assert (turn.input_tokens, turn.output_tokens) == (10, 4)


def test_create_response_sends_chaining_reasoning_and_tools() -> None:
    fake = FakeAResponses(_response())
    provider = LiteLLMResponsesProvider({"openai": "k"}, aresponses=fake)
    tools = [{"type": "function", "name": "t"}]
    asyncio.run(provider.create_response(
        model="openai/gpt-5",
        input=[{"role": "user", "content": "hello"}],
        instructions="sys",
        tools=tools,
        reasoning_effort="medium",
        previous_response_id="resp_0",
        text_format=Schema,
    ))
    call = fake.calls[0]
    assert call["model"] == "openai/gpt-5" and call["api_key"] == "k" and call["store"] is True
    assert call["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert call["previous_response_id"] == "resp_0" and call["tools"] == tools and call["text_format"] is Schema
    assert call["instructions"] == "sys"


def test_sdk_errors_become_llm_provider_error() -> None:
    err = litellm.RateLimitError("slow down", llm_provider="openai", model="gpt-5")
    provider = LiteLLMResponsesProvider({"openai": "k"}, aresponses=FakeAResponses(err))
    with pytest.raises(LLMProviderError):
        asyncio.run(provider.create_response(model="openai/gpt-5", input=[]))


def test_conftest_blocks_the_real_entry_point() -> None:
    provider = LiteLLMResponsesProvider({"openai": "k"})
    with pytest.raises(LLMProviderError):  # the blocked stub raises AssertionError, translated like any SDK failure
        asyncio.run(provider.create_response(model="openai/gpt-5", input=[]))


def test_factory_requires_an_openai_key_and_model() -> None:
    base = {"app_env": "test", "log_level": "INFO"}
    assert isinstance(get_responses_provider(Settings(**base, openai_api_key="k")), LiteLLMResponsesProvider)
    with pytest.raises(ValueError):
        get_responses_provider(Settings(**base, openai_api_key=None))
    with pytest.raises(ValueError):
        get_responses_provider(Settings(**base, openai_api_key="k", agent_model="anthropic/claude"))
