"""Text embeddings through LiteLLM. Part of the LiteLLM boundary: SDK types never leave this module."""

from collections.abc import Callable
from typing import Any

import litellm

from app.request_metrics import record_embedding
from app.services.llm.litellm import _cost_usd


class LiteLLMEmbedder:
    """Implements ``EmbeddingProvider``."""

    def __init__(
        self,
        model: str,
        api_key: str,
        timeout: float = 10,
        embedding: Callable[..., Any] | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._embedding = embedding

    def embed(self, text: str) -> list[float]:
        embedding = self._embedding or litellm.embedding
        response = embedding(model=self._model, input=[text], api_key=self._api_key, timeout=self._timeout)
        tokens = getattr(getattr(response, "usage", None), "prompt_tokens", None)
        record_embedding(tokens, _cost_usd(self._model, tokens, 0, 0))
        return [float(value) for value in response.data[0]["embedding"]]
