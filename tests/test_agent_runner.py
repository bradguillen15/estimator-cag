"""Agent wiring: DI builds the agent from settings; the runner renders a trace (no network, no DB)."""

import importlib.util
from pathlib import Path

from app.dependencies import get_estimation_agent
from app.services.agent.schemas import AgentComponent, AgentEstimate, AgentRunResult, AgentStep, AgentTrace

_RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "s12" / "run_agent.py"


def _load_runner():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("s12_run_agent", _RUNNER)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_runner_renders_trace_and_estimate() -> None:
    result = AgentRunResult(
        estimate=AgentEstimate(
            components=[AgentComponent(name="Auth", estimated_hours=115, cited_chunk_ids=[3], rationale="why")],
            total_hours=115, assumptions=["a1"], confidence="high",
        ),
        trace=AgentTrace(steps=[AgentStep(step=1, reasoning_summary="r", tool="search_budgets", tool_args={"query": "q"}, observation="o")]),
        iterations=3,
    )
    text = _load_runner().render(result)
    assert "STEP 1" in text and "TOTAL: 115" in text and "[chunks: 3]" in text and "stopped=completed" in text
    assert "without a structured estimate" in _load_runner().render(AgentRunResult(trace=AgentTrace(), iterations=1, stopped_reason="max_iterations"))


def test_dependency_is_none_without_an_openai_key(monkeypatch) -> None:  # noqa: ANN001
    from app import dependencies

    monkeypatch.setattr(dependencies, "get_rag_retriever", lambda: None)
    assert get_estimation_agent() is None


def test_dependency_wires_settings(monkeypatch) -> None:  # noqa: ANN001
    from app import dependencies

    monkeypatch.setattr(dependencies, "get_rag_retriever", lambda: object())
    monkeypatch.setattr(dependencies.settings, "openai_api_key", "test-key")
    agent = get_estimation_agent()
    assert agent is not None
    assert (agent._model, agent._effort, agent._max_iterations) == (  # noqa: SLF001
        dependencies.settings.agent_model, dependencies.settings.agent_reasoning_effort, dependencies.settings.agent_max_iterations
    )
