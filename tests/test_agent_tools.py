"""Agent tools: deterministic arithmetic, schema strictness and the retriever-backed search (fake retriever)."""

import asyncio
from typing import Any

import pytest

from app.embedding_pipeline.schemas import SearchHit, SearchResponse
from app.services.agent.tools import (
    CONTINGENCY_FACTOR,
    TOOL_SCHEMAS,
    AgentTools,
    calculate_estimate,
    validate_estimate,
)


def _hit(chunk_id: int, hours: int | None, sector: str = "logistics") -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        content="Component:   Auth\nDescription: JWT",
        distance=0.123456,
        metadata={"budget_id": f"B-{chunk_id}", "client_sector": sector, "estimated_hours": hours},
    )


class FakeRetriever:
    def __init__(self, hits: list[SearchHit], fail: bool = False) -> None:
        self.hits, self.fail, self.calls = hits, fail, []

    async def search(self, *, query: str, k: int, mode: str | None = None, rerank: bool | None = None) -> SearchResponse:
        self.calls.append({"query": query, "k": k, "mode": mode, "rerank": rerank})
        if self.fail:
            raise RuntimeError("db down")
        return SearchResponse(
            query=query, k=k, mode="vector", rerank=True, search_time_ms=0, embed_ms=0, retrieval_ms=0, rerank_ms=0,
            results=self.hits,
        )


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_calculate_uses_median_plus_contingency_and_flags_empty() -> None:
    out = calculate_estimate(
        {"components": [{"name": "A", "reference_amounts": [100, 300, 200]}, {"name": "B", "reference_amounts": []}]}
    )
    assert out["components"][0]["estimated_hours"] == round(200 * (1 + CONTINGENCY_FACTOR), 1) == 230.0
    assert out["components"][1] == {"name": "B", "reference_count": 0, "estimated_hours": 0.0, "unbudgeted": True}
    assert out["total_hours"] == 230.0
    assert "unbudgeted" in out["summary"]


def test_validate_flags_each_class_of_problem() -> None:
    out = validate_estimate(
        {
            "components": [
                {"name": "A", "estimated_hours": 1000, "reference_amounts": [100]},
                {"name": "B", "estimated_hours": 10, "reference_amounts": []},
            ],
            "total_hours": 5,
        }
    )
    assert out["ok"] is False
    text = " ".join(out["issues"])
    assert "outside the plausible range" in text and "no historical reference" in text and "does not match" in text
    ok = validate_estimate({"components": [{"name": "A", "estimated_hours": 115, "reference_amounts": [100]}], "total_hours": 115})
    assert ok == {"ok": True, "issues": [], "summary": "estimate passed all guardrails"}


def _assert_strict(schema: dict[str, Any]) -> None:
    if schema.get("type") == "object" or "properties" in schema:
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        for child in schema["properties"].values():
            _assert_strict(child)
    if "items" in schema:
        _assert_strict(schema["items"])


@pytest.mark.parametrize("tool", TOOL_SCHEMAS, ids=lambda t: t["name"])
def test_tool_schemas_are_flat_and_strict(tool: dict[str, Any]) -> None:
    assert tool["type"] == "function" and tool["strict"] is True and "function" not in tool
    _assert_strict(tool["parameters"])


def test_search_wraps_the_retriever_as_vector_plus_rerank() -> None:
    retriever = FakeRetriever([_hit(1, 120), _hit(2, None, "finance")])
    out = _run(AgentTools(retriever, search_k=3).search_budgets({"query": "auth backend", "filters": None}))
    assert retriever.calls == [{"query": "auth backend", "k": 3, "mode": "vector", "rerank": True}]
    assert out["count"] == 2
    assert out["items"][0] == {
        "chunk_id": 1, "budget_id": "B-1", "sector": "logistics", "estimated_hours": 120, "distance": 0.1235,
        "preview": "Component: Auth Description: JWT",
    }
    assert "hours=[120]" in out["summary"]


def test_search_filters_by_sector_and_appends_component_type() -> None:
    retriever = FakeRetriever([_hit(1, 120), _hit(2, 90, "finance")])
    out = _run(
        AgentTools(retriever).search_budgets(
            {"query": "erp", "filters": {"sectors": ["Finance"], "component_type": "integration"}}
        )
    )
    assert [i["chunk_id"] for i in out["items"]] == [2]
    assert retriever.calls[0]["query"] == "erp (integration)"


def test_empty_sector_filter_names_the_sectors_found() -> None:
    # Regression: a sector absent from the corpus burned one iteration per retry; the observation must tell the model.
    retriever = FakeRetriever([_hit(1, 120, "finance"), _hit(2, 90, "ecommerce"), _hit(3, 80, "finance")])
    out = _run(AgentTools(retriever).search_budgets({"query": "tms", "filters": {"sectors": ["logistics"], "component_type": None}}))
    assert out["count"] == 0
    assert "logistics" in out["summary"]
    assert "ecommerce, finance" in out["summary"]
    assert "without the sector filter" in out["summary"]


def test_dispatch_turns_failures_into_error_observations() -> None:
    tools = AgentTools(FakeRetriever([], fail=True))
    assert "Unknown tool" in _run(tools.dispatch("nope", {}))["error"]
    assert "Invalid arguments" in _run(tools.dispatch("calculate_estimate", {"components": "x"}))["error"]
    assert "search_budgets failed" in _run(tools.dispatch("search_budgets", {"query": "q", "filters": None}))["error"]
    assert _run(tools.dispatch("calculate_estimate", {"components": []}))["total_hours"] == 0.0


def test_search_never_returns_more_than_search_k() -> None:
    retriever = FakeRetriever([_hit(1, 120), _hit(2, 90), _hit(3, 80)])
    out = _run(AgentTools(retriever, search_k=2).search_budgets({"query": "auth", "filters": None}))
    assert [item["chunk_id"] for item in out["items"]] == [1, 2]
