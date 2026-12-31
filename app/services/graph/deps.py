"""Everything the graph nodes need from the outside world, injected once when the graph is built.

Nodes never import ``app.dependencies`` or FastAPI. The two agents and the hours estimator are typed as Protocols: the
real ``StructureAgent`` / ``HoursRecoveryAgent`` / ``TaskHoursEstimator`` satisfy them, and tests pass small fakes.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from app.embedding_pipeline.schemas import TaskHoursEstimate
from app.services.agent.schemas import AgentStructure, AgentTaskHoursRun, AgentTaskRef, AgentTrace
from app.services.llm.base import StructuredLLMProvider


class StructureRunner(Protocol):
    async def run(self, brief: str, *, reasoning_effort: str | None = None) -> tuple[AgentStructure, AgentTrace]: ...


class RecoveryRunner(Protocol):
    async def run(self, flagged: list[AgentTaskRef]) -> AgentTaskHoursRun: ...


class HoursEstimator(Protocol):
    async def estimate_one(self, module: str, name: str, description: str | None) -> TaskHoursEstimate: ...


@dataclass(frozen=True)
class GraphDeps:
    """Collaborators, models, flags and robustness knobs of one compiled graph."""

    provider: StructuredLLMProvider
    structure_agent: StructureRunner
    recovery_agent: RecoveryRunner
    hours_estimator: HoursEstimator
    classifier_model: str
    analysis_model: str
    proposal_model: str
    proposal_enabled: bool = True
    effort_by_complexity: Mapping[str, str] = field(default_factory=dict)
    min_reliability: float = 0.35
    contradiction_threshold: float | None = None  # None = synthesis off
    retry_max_attempts: int = 3
    retry_initial_interval: float = 0.5
    retry_jitter: bool = True  # random extra delay between attempts (prod); tests switch it off
    node_timeout_seconds: float = 120.0
