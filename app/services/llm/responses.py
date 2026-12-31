"""Responses API through LiteLLM (``litellm.aresponses``): the agent's only door to the LLM.

Part of the LiteLLM boundary: SDK types never leave this module. A turn is normalized into ``ResponsesTurn``; output
items may be typed SDK objects or plain dicts depending on the path LiteLLM took, so both are read.
"""

from collections.abc import Awaitable, Callable, Sequence
from time import perf_counter
from typing import Any

import litellm
import structlog
from pydantic import BaseModel

from app.exceptions import LLMProviderError
from app.request_metrics import record_llm_call
from app.services.llm.base import ResponsesTurn, ToolCall
from app.services.llm.litellm import _cost_usd, _to_provider_error

logger = structlog.get_logger()


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _reasoning_summary(item: Any) -> str | None:
    texts = [str(_get(part, "text")) for part in _get(item, "summary") or [] if _get(part, "text")]
    return " ".join(texts) if texts else None


def _message_text(item: Any) -> str:
    parts = _get(item, "content") or []
    if isinstance(parts, str):
        return parts
    return "".join(str(_get(part, "text")) for part in parts if _get(part, "text"))


def normalize_response(response: Any) -> ResponsesTurn:
    """Maps a Responses API result to a ``ResponsesTurn`` (tool calls, reasoning summary, message text, usage)."""
    calls: list[ToolCall] = []
    summaries: list[str] = []
    texts: list[str] = []
    for item in _get(response, "output") or []:
        kind = _get(item, "type")
        if kind == "function_call":
            calls.append(
                ToolCall(
                    call_id=str(_get(item, "call_id")),
                    name=str(_get(item, "name")),
                    arguments=_get(item, "arguments") or "{}",
                )
            )
        elif kind == "reasoning":
            summary = _reasoning_summary(item)
            if summary:
                summaries.append(summary)
        elif kind == "message":
            texts.append(_message_text(item))
    usage = _get(response, "usage")
    return ResponsesTurn(
        response_id=str(_get(response, "id")),
        tool_calls=calls,
        reasoning_summary=" ".join(summaries) if summaries else None,
        text="".join(texts),
        input_tokens=_get(usage, "input_tokens") if usage else None,
        output_tokens=_get(usage, "output_tokens") if usage else None,
    )


class LiteLLMResponsesProvider:
    """Implements ``ResponsesLLMProvider``. ``api_keys`` is keyed by provider prefix (``openai``)."""

    name = "litellm-responses"

    def __init__(
        self,
        api_keys: dict[str, str],
        timeout: float = 120,
        retries: int = 2,
        aresponses: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self._api_keys = dict(api_keys)
        self._timeout = timeout
        self._retries = retries
        self._aresponses = aresponses

    async def create_response(
        self,
        *,
        model: str,
        input: Sequence[dict[str, Any]],  # noqa: A002 — mirrors the Responses API parameter
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        previous_response_id: str | None = None,
        text_format: type[BaseModel] | None = None,
    ) -> ResponsesTurn:
        params: dict[str, Any] = {
            "model": model,
            "input": list(input),
            "api_key": self._api_keys.get(model.split("/", 1)[0]),
            "timeout": self._timeout,
            "num_retries": self._retries,
            # Server-side state is what lets the next turn chain on previous_response_id with only the new outputs.
            "store": True,
        }
        if instructions is not None:
            params["instructions"] = instructions
        if tools:
            params["tools"] = list(tools)
        if reasoning_effort:
            # "summary: auto" asks for the reasoning summary the trace shows (it may still come back empty).
            params["reasoning"] = {"effort": reasoning_effort, "summary": "auto"}
        if previous_response_id:
            params["previous_response_id"] = previous_response_id
        if text_format is not None:
            params["text_format"] = text_format

        call = self._aresponses or litellm.aresponses
        started_at = perf_counter()
        try:
            response = await call(**params)
            turn = normalize_response(response)
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.warning("llm_responses_failed", model=model, error_type=type(exc).__name__)
            raise _to_provider_error(exc) from exc
        cached = _get(_get(_get(response, "usage"), "input_tokens_details"), "cached_tokens")
        cost = _cost_usd(model, turn.input_tokens, turn.output_tokens, cached)
        record_llm_call(turn.input_tokens, turn.output_tokens, cost)
        logger.info(
            "llm_call_completed",
            served_model=model,
            latency_ms=round((perf_counter() - started_at) * 1000, 1),
            tokens_in=turn.input_tokens,
            tokens_out=turn.output_tokens,
            cached_tokens=cached,
            cost_usd=cost,
        )
        return turn
