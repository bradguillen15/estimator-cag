"""Builds the LLM provider (LiteLLM) from the ``LLM_MODELS`` setting."""

from app.config import Settings
from app.services.llm.base import EmbeddingProvider, EstimationLLMProvider, ModerationProvider, ResponsesLLMProvider
from app.services.llm.embeddings import LiteLLMEmbedder
from app.services.llm.litellm import LiteLLMProvider
from app.services.llm.moderation import LiteLLMModerator
from app.services.llm.responses import LiteLLMResponsesProvider


def _require_key(name: str, value: str | None) -> str:
    """Fails at build time (boot / first use), never in the middle of a request."""
    if not value:
        raise ValueError(f"{name} is required by the configured LLM provider but is not set.")
    return value


def _key_by_prefix(settings: Settings) -> dict[str, tuple[str, str | None]]:
    return {
        "anthropic": ("ANTHROPIC_API_KEY", settings.anthropic_api_key),
        "openai": ("OPENAI_API_KEY", settings.openai_api_key),
    }


def _build_provider(settings: Settings, models: list[str], setting_name: str) -> EstimationLLMProvider:
    key_by_prefix = _key_by_prefix(settings)
    if not models:
        raise ValueError(f"{setting_name} must list at least one '<provider>/<model>' entry.")

    api_keys: dict[str, str] = {}
    for model in models:
        prefix = model.split("/", 1)[0]
        if "/" not in model or prefix not in key_by_prefix:
            raise ValueError(
                f"Unsupported {setting_name} entry: {model!r}. "
                f"Use '<provider>/<model>' with a provider in: {', '.join(sorted(key_by_prefix))}"
            )
        env_name, key = key_by_prefix[prefix]
        api_keys[prefix] = _require_key(env_name, key)

    return LiteLLMProvider(
        models=models,
        api_keys=api_keys,
        timeout=settings.llm_timeout,
        retries=settings.llm_retries,
        max_tokens=settings.llm_max_tokens,
    )


def get_llm_provider(settings: Settings) -> EstimationLLMProvider:
    return _build_provider(settings, settings.llm_models, "LLM_MODELS")


def get_critic_provider(settings: Settings) -> EstimationLLMProvider | None:
    """A provider for ``CRITIC_MODEL`` alone, or ``None`` when unset (the caller reuses the main chain)."""
    if not settings.critic_model.strip():
        return None
    return _build_provider(settings, [settings.critic_model.strip()], "CRITIC_MODEL")


def get_moderator(settings: Settings) -> ModerationProvider | None:
    """The moderation backend, or ``None`` when ``MODERATION_ENABLED`` is off."""
    if not settings.moderation_enabled:
        return None
    return LiteLLMModerator(
        api_key=_require_key("OPENAI_API_KEY", settings.openai_api_key),
        timeout=settings.llm_timeout,
        retries=settings.llm_retries,
    )


def get_embedder(settings: Settings) -> EmbeddingProvider:
    """Embeddings for the semantic cache: ``EMBEDDING_MODEL`` is a '<provider>/<model>' entry."""
    key_by_prefix = _key_by_prefix(settings)
    prefix = settings.embedding_model.split("/", 1)[0]
    if "/" not in settings.embedding_model or prefix not in key_by_prefix:
        raise ValueError(
            f"Unsupported EMBEDDING_MODEL: {settings.embedding_model!r}. "
            f"Use '<provider>/<model>' with a provider in: {', '.join(sorted(key_by_prefix))}"
        )
    env_name, key = key_by_prefix[prefix]
    return LiteLLMEmbedder(model=settings.embedding_model, api_key=_require_key(env_name, key))


def get_responses_provider(settings: Settings) -> ResponsesLLMProvider:
    """Responses API provider for the agent. Only OpenAI models are reachable through it (``AGENT_MODEL``)."""
    prefix = settings.agent_model.split("/", 1)[0]
    if "/" not in settings.agent_model or prefix != "openai":
        raise ValueError(f"Unsupported AGENT_MODEL: {settings.agent_model!r}. Use 'openai/<model>' (Responses API).")
    return LiteLLMResponsesProvider(
        api_keys={"openai": _require_key("OPENAI_API_KEY", settings.openai_api_key)},
        timeout=max(settings.llm_timeout, 120),
        retries=settings.llm_retries,
    )
