"""Fake collaborators of the estimation graph (no LLM, no embeddings, no DB); shared by the graph tests."""

import asyncio
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from app.embedding_pipeline.schemas import TaskHoursEstimate
from app.exceptions import LLMProviderError, RetrievalError
from app.services.agent.schemas import (
    AgentModuleNode,
    AgentStructure,
    AgentTaskDerivation,
    AgentTaskHoursRun,
    AgentTaskNode,
    AgentTaskRef,
    AgentTrace,
    DeriveTaskHoursNeighbor,
)
from app.services.graph.build import build_graph
from app.services.graph.deps import GraphDeps
from app.services.graph.schemas import CommercialProposal, ComplexityClassification, ReliabilityReport

TRANSCRIPT = "Necesitamos un backend con login y una app móvil para pedidos. " * 3


class FakeStructuredProvider:
    """Replays one canned answer per schema; ``failures[schema_name]`` = how many calls raise before one succeeds."""

    def __init__(self, failures: dict[str, int] | None = None, error: Exception | None = None, sleep: float = 0.0) -> None:
        self.failures = dict(failures or {})
        self.error = error or LLMProviderError("upstream down")
        self.sleep = sleep
        self.calls: list[tuple[str, str, str | None]] = []

    def complete_structured(
        self, system_prompt: str, user_prompt: str, schema: type[BaseModel], model: str | None = None, metrics: Any = None
    ) -> BaseModel:
        self.calls.append((schema.__name__, user_prompt, model))
        if self.sleep:
            import time

            time.sleep(self.sleep)
        if self.failures.get(schema.__name__, 0) > 0:
            self.failures[schema.__name__] -= 1
            raise self.error
        if schema is ComplexityClassification:
            return ComplexityClassification(complexity="high", reformulated_transcript="Backend with login and a mobile app.")
        if schema is ReliabilityReport:
            return ReliabilityReport(overall_confidence="medium", grounded_task_ratio=0.0, summary="Mostly grounded.")
        if schema is CommercialProposal:
            return CommercialProposal(title="Orders platform", executive_summary="x", scope=["Auth"], body_markdown="# Proposal")
        raise AssertionError(f"unexpected schema {schema}")

    def count(self, schema_name: str) -> int:
        return sum(1 for call in self.calls if call[0] == schema_name)


class FakeStructureAgent:
    def __init__(self, error: Exception | None = None) -> None:
        self.error, self.calls = error, []

    async def run(self, brief: str, *, reasoning_effort: str | None = None) -> tuple[AgentStructure, AgentTrace]:
        self.calls.append((brief, reasoning_effort))
        if self.error:
            raise self.error
        modules = [
            AgentModuleNode(
                name="Auth",
                description=None,
                tasks=[AgentTaskNode(name="Login", description="JWT"), AgentTaskNode(name="Ghost", description="Mystery")],
            ),
            AgentModuleNode(name="Mobile", description=None, tasks=[AgentTaskNode(name="App", description=None)]),
        ]
        return AgentStructure(modules=modules, confidence="medium", reasoning="r"), AgentTrace()


class FakeRecoveryAgent:
    """Recovers every flagged task named ``Ghost`` with 60h; records each batch it was asked about."""

    def __init__(self) -> None:
        self.batches: list[list[AgentTaskRef]] = []

    async def run(self, flagged: list[AgentTaskRef]) -> AgentTaskHoursRun:
        self.batches.append(flagged)
        derivations = [
            AgentTaskDerivation(
                module=t.module,
                task=t.task,
                estimated_hours=60,
                reliability=0.7,
                dispersion=0.1,
                has_match=True,
                neighbors=[DeriveTaskHoursNeighbor(estimated_hours=60, distance=0.2, source_id=7, budget_id="B-7")],
            )
            for t in flagged
            if t.task == "Ghost"
        ]
        return AgentTaskHoursRun(derivations=derivations, trace=AgentTrace(), iterations=2)


class FakeHoursEstimator:
    """Login 44h (reliable), App 30h (reliable), everything else unmatched. ``failures[task]`` raises that many times."""

    def __init__(self, failures: dict[str, int] | None = None, always_fail: set[str] | None = None, sleep: float = 0.0) -> None:
        self.failures = dict(failures or {})
        self.always_fail = always_fail or set()
        self.sleep = sleep
        self.calls: list[str] = []

    async def estimate_one(self, module: str, name: str, description: str | None) -> TaskHoursEstimate:
        self.calls.append(name)
        if self.sleep:
            await asyncio.sleep(self.sleep)
        if name in self.always_fail:
            raise RuntimeError("db down")
        if self.failures.get(name, 0) > 0:
            self.failures[name] -= 1
            raise RetrievalError("flaky")
        hours = {"Login": 44, "App": 30}.get(name)
        if hours is None:
            return TaskHoursEstimate(module=module, task=name, has_match=False)
        return TaskHoursEstimate(module=module, task=name, estimated_hours=hours, reliability=0.8, has_match=True)


def make_deps(
    provider: FakeStructuredProvider | None = None,
    structure: FakeStructureAgent | None = None,
    recovery: FakeRecoveryAgent | None = None,
    estimator: FakeHoursEstimator | None = None,
    **overrides: Any,
) -> GraphDeps:
    values: dict[str, Any] = {
        "provider": provider or FakeStructuredProvider(),
        "structure_agent": structure or FakeStructureAgent(),
        "recovery_agent": recovery or FakeRecoveryAgent(),
        "hours_estimator": estimator or FakeHoursEstimator(),
        "classifier_model": "openai/classifier",
        "analysis_model": "openai/analysis",
        "proposal_model": "openai/proposal",
        "effort_by_complexity": {"low": "low", "medium": "medium", "high": "high"},
        "retry_max_attempts": 3,
        "retry_initial_interval": 0.001,
        "retry_jitter": False,
        "node_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return GraphDeps(**values)


def make_graph(deps: GraphDeps | None = None) -> Any:
    return build_graph(deps or make_deps(), InMemorySaver())


def config(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


async def start(graph: Any, thread: str = "t1") -> Any:
    await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": thread}, config(thread))
    return await graph.aget_state(config(thread))
