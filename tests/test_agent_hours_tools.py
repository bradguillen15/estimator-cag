"""Hours-recovery tools (session 12 live): task search, deterministic derivation and the historical-task searcher."""

import asyncio
from typing import Any

from app.embedding_pipeline.agent_retrieval import HistoricalTaskSearcher
from app.embedding_pipeline.schemas import EmbeddedChunk, SearchHit
from app.embedding_pipeline.task_hours import distance_weighted_consensus
from app.services.agent.tools import HOURS_TOOL_SCHEMAS, TaskHoursTools, derive_task_hours
from tests.fakes_vector_store import FakeChunkStore


def _task_hit(chunk_id: int, hours: int | None, sector: str = "logistics", distance: float = 0.3) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id, document_id=1, chunk_type="historical_task", content="Task: OAuth login", distance=distance,
        metadata={"budget_id": f"B-{chunk_id}", "client_sector": sector, "estimated_hours": hours},
    )


class FakeTaskSearch:
    def __init__(self, hits: list[SearchHit], fail: bool = False) -> None:
        self.hits, self.fail, self.queries = hits, fail, []

    async def search(self, query: str) -> list[SearchHit]:
        self.queries.append(query)
        if self.fail:
            raise RuntimeError("db down")
        return self.hits


def _tools(hits: list[SearchHit], fail: bool = False) -> TaskHoursTools:
    return TaskHoursTools(FakeTaskSearch(hits, fail), distance_weighted_consensus)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_hours_tool_schemas_are_flat_and_strict() -> None:
    def check(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["properties"]) == set(node["required"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    assert [t["name"] for t in HOURS_TOOL_SCHEMAS] == ["search_historical_tasks", "derive_task_hours", "validate_estimate"]
    for tool in HOURS_TOOL_SCHEMAS:
        assert tool["type"] == "function" and tool["strict"] is True and "function" not in tool
        check(tool["parameters"])
    assert "logistics" not in HOURS_TOOL_SCHEMAS[0]["description"]


def test_derive_task_hours_uses_the_injected_consensus() -> None:
    args = {
        "module": "Auth", "task": "Login",
        "neighbors": [
            {"estimated_hours": 40, "distance": 0.2, "source_id": 1, "budget_id": "B-1"},
            {"estimated_hours": 60, "distance": 0.2, "source_id": 2, "budget_id": None},
        ],
    }
    out = derive_task_hours(args, consensus_fn=distance_weighted_consensus)
    hours, reliability, _ = distance_weighted_consensus([(40, 0.2), (60, 0.2)])
    assert out["has_match"] is True and out["estimated_hours"] == hours == 50 and out["reliability"] == reliability

    called: list[Any] = []
    derive_task_hours(args, consensus_fn=lambda pairs: called.append(pairs) or (1, 0.5, 0.0))
    assert called == [[(40, 0.2), (60, 0.2)]]


def test_derive_with_no_neighbors_is_an_unresolved_no_match_not_zero_hours() -> None:
    out = derive_task_hours({"module": "M", "task": "T", "neighbors": []}, consensus_fn=distance_weighted_consensus)
    assert out["has_match"] is False and "estimated_hours" not in out and "unresolved" in out["summary"]


def test_search_returns_items_with_hours_and_distance() -> None:
    out = _run(_tools([_task_hit(1, 40), _task_hit(2, 60, sector="finance")]).dispatch("search_historical_tasks", {"query": "login", "filters": None}))
    assert out["count"] == 2 and out["items"][0]["estimated_hours"] == 40 and out["items"][0]["distance"] == 0.3
    assert out["items"][0]["chunk_id"] == 1 and "hours=[40, 60]" in out["summary"]


def test_empty_sector_filter_names_the_sectors_that_do_match() -> None:
    out = _run(_tools([_task_hit(1, 40, sector="finance")]).dispatch(
        "search_historical_tasks", {"query": "login", "filters": {"sectors": ["logistics"]}}
    ))
    assert out["count"] == 0 and "finance" in out["summary"] and "without the sector filter" in out["summary"]


def test_no_hits_and_tool_failures_are_observations() -> None:
    assert "no historical tasks" in _run(_tools([]).dispatch("search_historical_tasks", {"query": "q", "filters": None}))["summary"]
    failed = _run(_tools([], fail=True).dispatch("search_historical_tasks", {"query": "q", "filters": None}))
    assert "RuntimeError" in failed["error"] and "db down" not in failed["error"]
    assert "Invalid arguments" in _run(_tools([]).dispatch("derive_task_hours", {"module": "M"}))["error"]
    assert "Unknown tool" in _run(_tools([]).dispatch("nope", {}))["error"]
    assert _run(_tools([]).dispatch("validate_estimate", {"components": [], "total_hours": 0}))["ok"] is False


def test_searcher_keeps_task_chunks_under_the_threshold_with_hours() -> None:
    store = FakeChunkStore()

    class _Embedder:
        def embed_one(self, text: str) -> list[float]:
            return [1.0, 0.0]

    async def seed() -> None:
        async with store.transaction() as tx:
            for path, vec, hours in (("t1", [1.0, 0.0], 40), ("t2", [1.0, 0.05], None), ("t3", [0.0, 1.0], 80)):
                await tx.add_document_with_chunks(
                    source_path=path, document_type="task", metadata={},
                    chunks=[EmbeddedChunk(chunk_id=path, text=path, token_count=1, embedding=vec, metadata={"estimated_hours": hours})],
                    chunk_type="historical_task",
                )

    _run(seed())
    searcher = HistoricalTaskSearcher(embedder=_Embedder(), store=store, top_k=5, distance_threshold=0.6)  # type: ignore[arg-type]
    hits = _run(searcher.search("login"))
    assert [h.metadata["estimated_hours"] for h in hits] == [40]
