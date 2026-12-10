"""Everything the supervisor graph needs from the outside world, injected once when the graph is built.

Nodes never import ``app.dependencies`` or FastAPI. The tools are typed as a Protocol (the session 12 ``AgentTools`` satisfies
it, tests pass a fake), the LLM as the existing ``StructuredLLMProvider``.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from app.services.graph.supervisor.store import EstimateStore
from app.services.llm.base import StructuredLLMProvider


class ToolDispatcher(Protocol):
    """``AgentTools.dispatch``: runs a tool by name and NEVER raises (failures come back as ``{"error": ...}``)."""

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class SupervisorDeps:
    """Collaborators, models, thresholds, flags and robustness knobs of one compiled supervisor graph."""

    provider: StructuredLLMProvider
    tools: ToolDispatcher
    router_model: str
    extraction_model: str
    max_steps: int = 8
    confidence_threshold: float = 0.6
    min_grounded_ratio: float = 0.5
    privilege_strict: bool = False
    audit_args_preview_chars: int = 200
    competition_enabled: bool = False  # session 14 live: price two stances and synthesize a range (SUPERVISOR_COMPETITION_ENABLED)
    divergence_penalty: float = 0.4  # confidence -= divergence_penalty * min(divergence ratio, 1)
    persistence_enabled: bool = False  # session 14 live: sandboxed persistence_agent after an approving gate
    store: EstimateStore | None = None  # the write target; required when persistence_enabled
    retry_max_attempts: int = 3
    retry_initial_interval: float = 0.5
    retry_jitter: bool = True  # random extra delay between attempts (prod); tests switch it off
    node_timeout_seconds: float = 120.0
