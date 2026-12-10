"""Fake collaborators of the supervisor graph (no LLM, no embeddings, no DB); shared by the supervisor tests."""

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from app.exceptions import LLMProviderError
from app.services.agent.tools import calculate_estimate, validate_estimate
from app.services.graph.supervisor.build import build_supervisor_graph
from app.services.graph.supervisor.deps import SupervisorDeps
from app.services.graph.supervisor.schemas import (
    ComponentClassification,
    ComponentModel,
    RequirementsExtraction,
    SupervisorDecision,
    SynthesisNarrative,
)
from app.services.graph.supervisor.store import InMemoryEstimateStore

TRANSCRIPT = "Necesitamos un backend para pedidos y una app móvil para los clientes. " * 3
LADDER = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]


class ScriptedProvider:
    """Structured provider: the router follows ``route`` (then ``finish``); extraction/classification are canned.

    ``router_error`` makes every router call raise; ``extraction_failures`` = how many extraction calls raise first.
    """

    def __init__(
        self,
        route: list[str] | None = None,
        components: list[tuple[str, str]] | None = None,
        router_error: Exception | None = None,
        extraction_failures: int = 0,
        synthesis_error: Exception | None = None,
    ) -> None:
        self.route = list(LADDER if route is None else route)
        self.components = components if components is not None else [("Orders backend", "backend"), ("Mobile app", "mobile")]
        self.router_error = router_error
        self.extraction_failures = extraction_failures
        self.synthesis_error = synthesis_error
        self.calls: list[tuple[str, str, str | None]] = []  # (schema, user prompt, model)

    def complete_structured(
        self, system_prompt: str, user_prompt: str, schema: type[BaseModel], model: str | None = None, metrics: Any = None
    ) -> BaseModel:
        self.calls.append((schema.__name__, user_prompt, model))
        if schema is SupervisorDecision:
            if self.router_error:
                raise self.router_error
            target = self.route.pop(0) if self.route else "finish"
            return SupervisorDecision(next_agent=target, reason=f"model picked {target}", confidence="high")  # type: ignore[arg-type]
        if schema is RequirementsExtraction:
            if self.extraction_failures > 0:
                self.extraction_failures -= 1
                raise LLMProviderError("extraction down")
            return RequirementsExtraction(requirements=["Order management backend", " ", "Customer mobile app"])
        if schema is ComponentClassification:
            return ComponentClassification(components=[ComponentModel(name=n, category=c) for n, c in self.components])
        if schema is SynthesisNarrative:
            if self.synthesis_error:
                raise self.synthesis_error
            return SynthesisNarrative(assumptions=["Scope stays closed", " "], open_questions=["Is the legacy interface documented?"])
        raise AssertionError(f"unexpected schema {schema}")

    def count(self, schema_name: str) -> int:
        return sum(1 for call in self.calls if call[0] == schema_name)


class FakeTools:
    """``ToolDispatcher``: ``search_budgets`` answers from ``hours_by_query``; the pure tools run for real.

    ``failing`` = tool names that answer ``{"error": ...}`` (like ``AgentTools.dispatch`` does). Every call is recorded.
    """

    def __init__(self, hours_by_query: dict[str, list[int]] | None = None, failing: set[str] | None = None) -> None:
        self.hours_by_query = hours_by_query if hours_by_query is not None else {"Orders backend": [100, 120, 110], "Mobile app": [200]}
        self.failing = failing or set()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, raw_args))
        if name in self.failing:
            return {"error": f"{name} failed (RuntimeError)."}
        if name == "search_budgets":
            hours = self.hours_by_query.get(raw_args["query"], [])
            items = [
                {"chunk_id": 1000 + i, "budget_id": f"B-{i}", "estimated_hours": h, "distance": 0.2 + i / 100}
                for i, h in enumerate(hours)
            ]
            return {"items": items, "count": len(items), "summary": f"{len(items)} items for {raw_args['query']!r}"}
        if name == "calculate_estimate":
            return calculate_estimate(raw_args)
        if name == "validate_estimate":
            return validate_estimate(raw_args)
        return {"error": f"Unknown tool {name!r}."}

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def make_deps(provider: ScriptedProvider | None = None, tools: FakeTools | None = None, **overrides: Any) -> SupervisorDeps:
    values: dict[str, Any] = {
        "provider": provider or ScriptedProvider(),
        "tools": tools or FakeTools(),
        "router_model": "openai/router",
        "extraction_model": "openai/extraction",
        "retry_max_attempts": 3,
        "retry_initial_interval": 0.001,
        "retry_jitter": False,
        "node_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return SupervisorDeps(**values)


def make_store() -> InMemoryEstimateStore:
    return InMemoryEstimateStore()


def make_graph(deps: SupervisorDeps | None = None) -> Any:
    return build_supervisor_graph(deps or make_deps(), InMemorySaver())


def config(thread: str = "t1") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}, "recursion_limit": 40}


async def start(graph: Any, thread: str = "t1") -> Any:
    await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": thread}, config(thread))
    return await graph.aget_state(config(thread))
