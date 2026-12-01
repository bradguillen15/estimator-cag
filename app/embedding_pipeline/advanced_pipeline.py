"""Advanced multi-index retrieval pipeline (session 10 live).

Stage order: the cheap and exclusionary first, the expensive and fine last, the soft at the close::

    routing -> query transform -> per-collection x per-sub-query recall -> fusion -> rerank -> temporal decay -> top-k

Every stage is gated by :class:`StageConfig`: the pipeline is the maximum path, not the mandatory one.

* Fusion is differentiated by technique: expansion variants (and a direct query) by consensus (RRF), decomposition
  sub-queries by coverage (round-robin). Collections are merged round-robin, keyed by ``(collection, chunk_id)``
  because chunk ids repeat across collections.
* Reranking scores raw cross-encoder logits; they go through a sigmoid before temporal decay, which is a 0..1
  multiplier and would otherwise invert negative scores.
* ``document_date`` is read from the chunk metadata through the collections registry (``date_of``).
* Hard filters are NOT applied: the chunk store has no metadata filtering yet. The endpoint reports them as ignored.

Sync work (router/transform LLM calls, embeddings, the cross-encoder) runs in worker threads; the store is async.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from datetime import date

import structlog

from app.config import Settings
from app.embedding_pipeline.collection_router import RoutingDecision, route
from app.embedding_pipeline.collections import HardFilters, spec_for
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.fusion import reciprocal_rank_fusion, round_robin_merge
from app.embedding_pipeline.query_transform import DECOMPOSE, SubQuery, transform_query
from app.embedding_pipeline.reranker import Reranker
from app.embedding_pipeline.retriever import CollectionHits, RerankerUnavailableError, SearchMode, recall_one
from app.embedding_pipeline.schemas import Collection, CollectionHit, SearchHit
from app.embedding_pipeline.store import ChunkStore
from app.embedding_pipeline.temporal import apply_temporal_decay, sigmoid
from app.services.llm.base import StructuredLLMProvider

log = structlog.get_logger()


@dataclass(frozen=True)
class StageConfig:
    """Which advanced stages run, plus their parameters. Pure data."""

    mode: SearchMode = "hybrid"
    rerank: bool = True
    routing_enabled: bool = True
    query_transform_enabled: bool = True
    temporal_decay_enabled: bool = False
    top_k: int = 5
    recall_k: int = 50
    rerank_top_n: int = 5
    rrf_k: int = 60
    half_life_days: float = 900
    max_subqueries: int = 4
    max_targets: int = 3
    router_model: str | None = None
    query_transform_model: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> StageConfig:
        """The defaults of every stage, as configured."""
        return cls(
            mode=settings.search_mode,
            rerank=settings.rerank_enabled,
            routing_enabled=settings.retrieval_routing_enabled,
            query_transform_enabled=settings.query_transform_enabled,
            temporal_decay_enabled=settings.temporal_decay_enabled,
            top_k=settings.rerank_top_n,
            recall_k=settings.rerank_recall_k,
            rerank_top_n=settings.rerank_top_n,
            rrf_k=settings.rrf_k,
            half_life_days=settings.temporal_decay_half_life_days,
            max_subqueries=settings.query_max_subqueries,
            max_targets=settings.router_max_targets,
            router_model=settings.router_model,
            query_transform_model=settings.query_transform_model,
        )

    def with_overrides(self, **overrides: object) -> StageConfig:
        """A copy with every override that is not ``None`` applied (request toggles over settings)."""
        return replace(self, **{name: value for name, value in overrides.items() if value is not None})


@dataclass
class AdvancedOutcome:
    """Results plus the diagnostics that explain how they were obtained."""

    hits: list[CollectionHit]
    routing: RoutingDecision
    technique: str
    subqueries: list[SubQuery]
    cardinality: dict[str, int] = field(default_factory=dict)
    ignored_filters: list[str] = field(default_factory=list)


def ignored_filter_names(filters: HardFilters) -> list[str]:
    """Names of the non-empty hard filters (all of them are ignored; see the module docstring)."""
    return [name for name in ("technologies", "sectors", "min_date", "version") if getattr(filters, name)]


def _hit_key(hit: CollectionHit) -> tuple[Collection, int]:
    """Cross-collection identity: chunk ids are unique only within a collection."""
    return (hit.collection, hit.chunk_id)


def fuse_collection(
    hits_per_subquery: list[CollectionHits], *, technique: str, mode: SearchMode, rrf_k: int
) -> list[SearchHit]:
    """One collection's per-sub-query results as a single ordered list.

    Decomposition -> round-robin (coverage across topics); expansion and direct -> RRF (consensus by position).
    """
    ordered = [hits.fused_order(mode=mode, rrf_k=rrf_k) for hits in hits_per_subquery]
    if technique == DECOMPOSE:
        return round_robin_merge(ordered, key=lambda hit: hit.chunk_id)
    by_id: dict[int, SearchHit] = {}
    for hits in ordered:
        for hit in hits:
            by_id.setdefault(hit.chunk_id, hit)
    fused = reciprocal_rank_fusion([[hit.chunk_id for hit in hits] for hits in ordered], k=rrf_k)
    return [by_id[chunk_id] for chunk_id, _score in fused]


def _tag(collection: Collection, hit: SearchHit) -> CollectionHit:
    """Stamp the collection and the document date (read from the collection's own metadata schema)."""
    return CollectionHit(
        **hit.model_dump(exclude={"document_date"}),
        collection=collection,
        document_date=spec_for(collection).date_of(hit.metadata),
    )


async def advanced_retrieve(
    *,
    query: str,
    stages: StageConfig,
    embedder: OpenAIEmbedder,
    store: ChunkStore,
    provider: StructuredLLMProvider | None = None,
    reranker: Reranker | None = None,
    explicit_collections: list[Collection] | None = None,
    hard_filters: HardFilters | None = None,
    reference_date: date | None = None,
) -> AdvancedOutcome:
    """Run the full pipeline. Raises :class:`RerankerUnavailableError` if reranking is on and ``reranker`` is None."""
    if stages.rerank and reranker is None:
        raise RerankerUnavailableError("Reranking was requested but no reranker is configured.")
    reference_date = reference_date or date.today()
    transform_enabled = stages.query_transform_enabled and provider is not None

    # Routing and transform are independent sync LLM calls: run them concurrently in threads.
    plan, routing = await asyncio.gather(
        asyncio.to_thread(
            transform_query,
            query,
            provider,
            enabled=transform_enabled,
            model=stages.query_transform_model,
            max_subqueries=stages.max_subqueries,
        ),
        asyncio.to_thread(
            route,
            query,
            provider,
            explicit=explicit_collections,
            enabled=stages.routing_enabled,
            max_targets=stages.max_targets,
            model=stages.router_model,
        ),
    )

    vectors = await asyncio.gather(*(asyncio.to_thread(embedder.embed_one, sq.query) for sq in plan.subqueries))

    async def _recall(collection: Collection, sq: SubQuery, vector: list[float]) -> CollectionHits:
        return await recall_one(
            store,
            query_text=sq.query,
            query_vector=vector,
            mode=stages.mode,
            k=stages.top_k,
            recall_k=stages.recall_k,
            will_rerank=stages.rerank,
            collection=collection,
        )

    recalled = await asyncio.gather(
        *(_recall(collection, sq, vector) for collection in routing.targets for sq, vector in zip(plan.subqueries, vectors))
    )

    # Sub-queries are contiguous per collection in `recalled`.
    width = len(plan.subqueries)
    cardinality: dict[str, int] = {}
    per_collection: list[list[CollectionHit]] = []
    for index, collection in enumerate(routing.targets):
        fused = fuse_collection(
            list(recalled[index * width : (index + 1) * width]),
            technique=plan.technique,
            mode=stages.mode,
            rrf_k=stages.rrf_k,
        )
        cardinality[collection.value] = len(fused)
        per_collection.append([_tag(collection, hit) for hit in fused])

    pool = round_robin_merge(per_collection, key=_hit_key)[: stages.recall_k]
    cardinality["pool"] = len(pool)

    if stages.rerank and pool:
        assert reranker is not None
        logits = await asyncio.to_thread(reranker.score, query, [hit.content for hit in pool])
        ranked = sorted(zip(pool, logits, strict=True), key=lambda pair: pair[1], reverse=True)
        ranked = ranked[: max(stages.top_k, stages.rerank_top_n)]
        cardinality["reranked"] = len(ranked)
        # Sigmoid: non-negative base so the multiplicative decay preserves order.
        scored = [(hit.model_copy(update={"rerank_score": logit}), sigmoid(logit)) for hit, logit in ranked]
    else:
        scored = [(hit, 1.0 / (position + 1)) for position, hit in enumerate(pool)]

    if stages.temporal_decay_enabled:
        scored = apply_temporal_decay(scored, half_life_days=stages.half_life_days, reference_date=reference_date)

    final = [hit.model_copy(update={"score": score}) for hit, score in scored[: stages.top_k]]
    cardinality["results"] = len(final)
    log.info(
        "advanced_retrieve_done",
        technique=plan.technique,
        routing_level=routing.level,
        targets=[target.value for target in routing.targets],
        subqueries=len(plan.subqueries),
        cardinality=cardinality,
    )
    return AdvancedOutcome(
        hits=final,
        routing=routing,
        technique=plan.technique,
        subqueries=plan.subqueries,
        cardinality=cardinality,
        ignored_filters=ignored_filter_names(hard_filters or HardFilters()),
    )


@dataclass
class AdvancedRetriever:
    """The pipeline with its collaborators bound; ``defaults`` come from settings, requests override toggles."""

    embedder: OpenAIEmbedder
    store: ChunkStore
    defaults: StageConfig
    provider: StructuredLLMProvider | None = None
    reranker: Reranker | None = None

    async def search(
        self,
        *,
        query: str,
        stages: StageConfig,
        explicit_collections: list[Collection] | None = None,
        hard_filters: HardFilters | None = None,
    ) -> tuple[AdvancedOutcome, int]:
        """Run the pipeline; returns the outcome and the wall-clock time in ms."""
        started = time.perf_counter()
        outcome = await advanced_retrieve(
            query=query,
            stages=stages,
            embedder=self.embedder,
            store=self.store,
            provider=self.provider,
            reranker=self.reranker,
            explicit_collections=explicit_collections,
            hard_filters=hard_filters,
        )
        return outcome, int((time.perf_counter() - started) * 1000)
