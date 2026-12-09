"""Logfire boot (session 13): one trace per request, one span per graph node.

* ``logfire.span("node: ...")`` calls in ``services/graph/nodes.py`` become one span per node;
* ``instrument_fastapi`` gives the HTTP request its root span; ``instrument_httpx`` captures the OpenAI / embedding HTTP
  calls; ``instrument_litellm`` records each LiteLLM call as a span when the optional ``logfire[litellm]`` extra is installed.

Nothing is exported without a token: ``send_to_logfire="if-token-present"`` runs the spans locally and exports only when
``LOGFIRE_TOKEN`` is set (read by the SDK itself). Configuration is idempotent and never raises: observability must not
break startup. Note that with a token, LiteLLM prompts and responses are sent to Logfire.
"""

from typing import Any

import structlog
from fastapi import FastAPI

from app.config import settings

log = structlog.get_logger()

_configured = False


def _instrument_litellm(logfire: Any) -> None:
    """Best effort: ``instrument_litellm`` needs the optional ``logfire[litellm]`` extra; without it httpx still traces the calls."""
    try:
        logfire.instrument_litellm()
    except Exception as exc:  # noqa: BLE001
        log.info("logfire_litellm_not_instrumented", reason=str(exc).splitlines()[0][:120])


def configure_logfire(app: FastAPI | None = None) -> bool:
    """Configure Logfire once; ``True`` when it is (or already was) configured. ``app=None`` skips FastAPI instrumentation (CLI runs)."""
    global _configured
    if _configured:
        return True
    try:
        import logfire

        logfire.configure(service_name=settings.logfire_service_name, send_to_logfire="if-token-present", console=False)
        if app is not None:
            logfire.instrument_fastapi(app)
        logfire.instrument_httpx()
        _configured = True
        _instrument_litellm(logfire)
        log.info("logfire_configured", service_name=settings.logfire_service_name)
        return True
    except Exception as exc:  # noqa: BLE001 - observability must never break startup.
        log.warning("logfire_configure_failed", error=str(exc)[:200])
        return False
