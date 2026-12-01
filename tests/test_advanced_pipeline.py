"""Advanced retrieval pipeline: pure helpers, stage wiring with fakes, and the ``POST /search/advanced`` contract.

No Postgres, no real LLM/embedding/reranker: a fake store, embedder, reranker and structured provider.
"""

import asyncio
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import get_advanced_retriever
from app.embedding_pipeline.advanced_pipeline import (
    AdvancedRetriever,
    StageConfig,
    advanced_retrieve,
    fuse_collection,
    ignored_filter_names,
)
from app.embedding_pipeline.collection_router import RouteClassification
from app.embedding_pipeline.collections import HardFilters
from app.embedding_pipeline.query_transform import DECOMPOSE, EXPAND, QueryTransformation, SubQuery
from app.embedding_pipeline.retriever import CollectionHits, RerankerUnavailableError
from app.embedding_pipeline.schemas import Collection, EmbeddedChunk, SearchHit
from app.main import app
from tests.fakes_vector_store import FakeChunkStore, StoredDocument


def _hit(chunk_id: int) -> SearchHit:
    return SearchHit(chunk_id=chunk_id, document_id=1, chunk_type="t", content=f"c{chunk_id}", distance=0.2, metadata={})


def _hits(vector_ids: list[int]) -> CollectionHits:
    return CollectionHits(
        collection=Collection.BUDGETS,
        candidates={cid: _hit(cid) for cid in vector_ids},
        vector_ids=vector_ids,
        lexical_ids=[],
    )


def test_expansion_fuses_by_consensus_rrf() -> None:
    fused = fuse_collection([_hits([1, 2, 3]), _hits([3, 4, 5])], technique=EXPAND, mode="vector", rrf_k=60)

    assert fused[0].chunk_id == 3  # the only chunk both variants surface


def test_decomposition_fuses_by_coverage_round_robin() -> None:
    fused = fuse_collection([_hits([1, 2, 3]), _hits([3, 4, 5])], technique=DECOMPOSE, mode="vector", rrf_k=60)

    assert [hit.chunk_id for hit in fused] == [1, 3, 2, 4, 5]


def test_ignored_filter_names_lists_only_non_empty_filters() -> None:
    assert ignored_filter_names(HardFilters()) == []
    filters = HardFilters(sectors=("finance",), min_date=date(2024, 1, 1))
    assert ignored_filter_names(filters) == ["sectors", "min_date"]


def test_stage_config_defaults_come_from_settings_and_overrides_win() -> None:
    settings = Settings(_env_file=None, retrieval_routing_enabled=False, rerank_top_n=7, search_mode="hybrid")  # type: ignore[call-arg]
    base = StageConfig.from_settings(settings)
    assert base.routing_enabled is False and base.top_k == 7 and base.mode == "hybrid"

    effective = base.with_overrides(routing_enabled=True, rerank=None, top_k=3)
    assert effective.routing_enabled is True and effective.top_k == 3
    assert effective.rerank == base.rerank  # None = keep the default


# --- pipeline with fakes ---


def _chunk(text: str, vector: list[float], **metadata: object) -> EmbeddedChunk:
    return EmbeddedChunk(chunk_id=text, text=text, metadata=dict(metadata), token_count=1, embedding=vector)


class _FakeEmbedder:
    """Every sub-query embeds to the same vector (the fake store ranks by it)."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = vector or [1.0, 0.0]
        self.queries: list[str] = []

    def embed_one(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vector


class _FakeReranker:
    """Scores by a fixed per-content table (default 0), so tests control the cross-encoder order."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [self.scores.get(document, 0.0) for document in documents]


class _FakeProvider:
    def __init__(self, *, transformation: QueryTransformation | None = None, targets: list[Collection] | None = None):
        self.transformation = transformation
        self.targets = targets

    def complete_structured(self, system_prompt, user_prompt, schema, model=None, metrics=None):
        if schema is QueryTransformation:
            assert self.transformation is not None
            return self.transformation
        return RouteClassification(targets=self.targets or [Collection.BUDGETS], reason="fake")


def _store() -> FakeChunkStore:
    budgets = [
        _chunk("budget near", [1.0, 0.0], year=2020),
        _chunk("budget far", [0.0, 1.0], year=2024),
    ]
    transcripts = [_chunk("meeting near", [1.0, 0.1], meeting_date="2024-06-01")]
    docs = [_chunk("doc near", [1.0, 0.2])]
    return FakeChunkStore(
        documents=[
            StoredDocument(1, "b", "historical_budget", {}, budgets),
            StoredDocument(2, "t", "transcript", {}, transcripts, collection=Collection.TRANSCRIPTS, chunk_type="meeting_segment"),
            StoredDocument(3, "d", "doc", {}, docs, collection=Collection.TECHNICAL_DOCS, chunk_type="doc_section"),
        ]
    )


def _run(query: str = "budget", *, stages: StageConfig, **kwargs):
    return asyncio.run(
        advanced_retrieve(
            query=query, stages=stages, embedder=_FakeEmbedder(), store=_store(), reference_date=date(2025, 1, 1), **kwargs
        )
    )


_PLAIN = StageConfig(mode="vector", rerank=False, routing_enabled=False, query_transform_enabled=False, top_k=10)


def test_routing_disabled_searches_every_collection_and_merges_round_robin() -> None:
    outcome = _run(stages=_PLAIN)

    assert outcome.routing.level == "disabled"
    assert set(outcome.cardinality) >= {"budgets", "transcripts", "technical_docs", "pool", "results"}
    # Round-robin across collections: each collection's best hit comes before any collection's second hit.
    assert [hit.content for hit in outcome.hits][:3] == ["budget near", "meeting near", "doc near"]
    assert {hit.collection for hit in outcome.hits} == set(Collection)
    assert outcome.technique == "direct" and len(outcome.subqueries) == 1


def test_explicit_collections_skip_the_router() -> None:
    outcome = _run(stages=_PLAIN.with_overrides(routing_enabled=True), explicit_collections=[Collection.TRANSCRIPTS])

    assert outcome.routing.level == "explicit"
    assert [hit.collection for hit in outcome.hits] == [Collection.TRANSCRIPTS]


def test_rule_routing_uses_the_matched_collection_only() -> None:
    outcome = _run("what was discussed in the meeting", stages=_PLAIN.with_overrides(routing_enabled=True))

    assert outcome.routing.level == "rules" and outcome.routing.targets == [Collection.TRANSCRIPTS]
    assert {hit.collection for hit in outcome.hits} == {Collection.TRANSCRIPTS}


def test_classifier_routing_runs_in_a_thread_with_the_injected_provider() -> None:
    provider = _FakeProvider(targets=[Collection.TECHNICAL_DOCS])

    outcome = _run("xyzzy plugh", stages=_PLAIN.with_overrides(routing_enabled=True), provider=provider)

    assert outcome.routing.level == "classifier"
    assert {hit.collection for hit in outcome.hits} == {Collection.TECHNICAL_DOCS}


def test_query_transform_runs_one_recall_per_subquery() -> None:
    transformation = QueryTransformation(subqueries=[SubQuery(topic="a", query="alpha"), SubQuery(topic="b", query="beta")])
    embedder = _FakeEmbedder()

    outcome = asyncio.run(
        advanced_retrieve(
            query="secure mobile banking authentication backend service",
            stages=_PLAIN.with_overrides(query_transform_enabled=True),
            embedder=embedder,
            store=_store(),
            provider=_FakeProvider(transformation=transformation),
            explicit_collections=[Collection.BUDGETS],
        )
    )

    assert outcome.technique == EXPAND
    assert [sq.query for sq in outcome.subqueries] == ["alpha", "beta"]
    assert sorted(embedder.queries) == ["alpha", "beta"]


def test_rerank_orders_by_cross_encoder_and_sigmoids_the_scores() -> None:
    reranker = _FakeReranker({"budget far": 5.0, "budget near": -5.0})
    stages = _PLAIN.with_overrides(rerank=True, top_k=2, rerank_top_n=2)

    outcome = _run(stages=stages, reranker=reranker, explicit_collections=[Collection.BUDGETS])

    assert [hit.content for hit in outcome.hits] == ["budget far", "budget near"]
    assert outcome.hits[0].rerank_score == 5.0
    assert 0.9 < outcome.hits[0].score < 1.0 and 0.0 < outcome.hits[1].score < 0.1  # sigmoid, never negative
    assert outcome.cardinality["reranked"] == 2


def test_rerank_without_reranker_fails_fast() -> None:
    with pytest.raises(RerankerUnavailableError):
        _run(stages=_PLAIN.with_overrides(rerank=True))


def test_temporal_decay_demotes_older_documents_using_registry_dates() -> None:
    # Equal cross-encoder score: only age breaks the tie. The 2020 budget loses to the 2024 one.
    reranker = _FakeReranker({"budget near": 1.0, "budget far": 1.0})
    stages = _PLAIN.with_overrides(rerank=True, rerank_top_n=2, temporal_decay_enabled=True, half_life_days=365)

    outcome = _run(stages=stages, reranker=reranker, explicit_collections=[Collection.BUDGETS])

    assert [hit.content for hit in outcome.hits] == ["budget far", "budget near"]
    assert outcome.hits[0].document_date == date(2024, 1, 1)
    assert outcome.hits[0].score > outcome.hits[1].score


def test_hard_filters_are_reported_as_ignored() -> None:
    outcome = _run(stages=_PLAIN, hard_filters=HardFilters(sectors=("finance",)))

    assert outcome.ignored_filters == ["sectors"]


# --- endpoint ---


def _client(retriever: AdvancedRetriever | None) -> TestClient:
    app.dependency_overrides[get_advanced_retriever] = lambda: retriever
    return TestClient(app)


def _retriever(**kwargs: object) -> AdvancedRetriever:
    defaults = StageConfig(mode="vector", rerank=False, routing_enabled=False, query_transform_enabled=False)
    return AdvancedRetriever(embedder=_FakeEmbedder(), store=_store(), defaults=defaults, **kwargs)  # type: ignore[arg-type]


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_endpoint_returns_hits_and_diagnostics() -> None:
    response = _client(_retriever()).post("/search/advanced", json={"query": "budget", "k": 4})

    assert response.status_code == 200
    body = response.json()
    assert body["k"] == 4 and len(body["results"]) == 4
    assert body["routing"]["level"] == "disabled" and set(body["routing"]["targets"]) == {c.value for c in Collection}
    assert body["technique"] == "direct" and body["subqueries"] == [{"topic": "original", "query": "budget"}]
    assert body["stages"] == {
        "mode": "vector",
        "rerank": False,
        "routing": False,
        "query_transform": False,
        "temporal_decay": False,
    }
    assert body["cardinality"]["results"] == 4 and body["ignored_filters"] == []
    assert {"collection", "score", "document_date", "metadata"} <= set(body["results"][0])


def test_endpoint_toggle_overrides_collections_and_ignored_filters() -> None:
    payload = {"query": "x", "collections": ["transcripts"], "mode": "hybrid", "sectors": ["finance"]}

    body = _client(_retriever()).post("/search/advanced", json=payload).json()

    assert body["stages"]["mode"] == "hybrid"
    assert body["routing"]["level"] == "explicit" and body["routing"]["targets"] == ["transcripts"]
    assert {hit["collection"] for hit in body["results"]} == {"transcripts"}
    assert body["ignored_filters"] == ["sectors"]


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "x", "k": 0}, {"query": "x", "mode": "fuzzy"}])
def test_endpoint_invalid_request_is_422(payload: dict) -> None:
    assert _client(_retriever()).post("/search/advanced", json=payload).status_code == 422


def test_endpoint_without_retriever_is_500() -> None:
    assert _client(None).post("/search/advanced", json={"query": "x"}).status_code == 500


def test_endpoint_rerank_without_reranker_is_500() -> None:
    response = _client(_retriever()).post("/search/advanced", json={"query": "x", "rerank": True})

    assert response.status_code == 500 and response.json()["detail"] == "Reranking is not available."


def test_endpoint_store_failure_is_500() -> None:
    class _Broken(FakeChunkStore):
        async def search(self, *args, **kwargs):
            raise RuntimeError("db down")

    retriever = _retriever()
    retriever.store = _Broken()

    assert _client(retriever).post("/search/advanced", json={"query": "x"}).status_code == 500

