"""Pydantic models for the embedding pipeline.

Input side mirrors the normalized historical-budget JSON (a budget with a list
of components). Chunks carry the embeddable text and, once embedded, the vector;
the HTTP responses carry identifiers and metrics, never vectors (session 8).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Closed universe of client sectors present in the sample dataset. Kept as a
# Literal so a typo or an unexpected sector fails validation loudly instead of
# silently leaking into the metadata.
class Collection(StrEnum):
    """Chunk collections (session 10 multi-index): one table, metadata schema and vector index each.

    Lives here so the retrieval layer and the persistence layer share it without importing each other.
    """

    BUDGETS = "budgets"
    TRANSCRIPTS = "transcripts"
    TECHNICAL_DOCS = "technical_docs"


Sector = Literal[
    "finance",
    "ecommerce",
    "healthcare",
    "industrial",
    "logistics",
    "education",
    "media",
    "government",
]
Complexity = Literal["low", "medium", "high"]


def _storable(value: Any) -> Any:
    """Postgres cannot store NUL nor half a surrogate pair: a 422 here instead of a 500 (or a failed job) later."""
    if isinstance(value, str):
        if "\x00" in value or any("\ud800" <= char <= "\udfff" for char in value):
            raise ValueError("Text contains characters that cannot be stored.")
    elif isinstance(value, dict):
        for item in value.values():
            _storable(item)
    elif isinstance(value, list):
        for item in value:
            _storable(item)
    return value


class _TextModel(BaseModel):
    _check_text = model_validator(mode="before")(_storable)


class ClientMetadata(BaseModel):
    """Who the budget belongs to. Travels as filterable context, not embedded."""

    name: str = Field(description="Client company name.")
    sector: Sector = Field(description="Client business sector.")
    country: str = Field(description="ISO-ish country code, e.g. 'ES'.")


class BudgetComponent(BaseModel):
    """A single line item of a historical budget."""

    component_id: str = Field(description="Stable id within the budget, e.g. 'AUTH-001'.")
    name: str = Field(description="Short human-readable component name.")
    description: str = Field(description="Detailed description of the work.")
    module: str | None = Field(
        default=None, description="Functional module the task belongs to (task-level corpus only)."
    )
    tech_stack: list[str] = Field(
        default_factory=list, description="Technologies involved in this component."
    )
    estimated_hours: int = Field(ge=0, description="Hours estimated for this component.")
    complexity: Complexity = Field(description="Coarse complexity bucket.")
    dependencies: list[str] = Field(
        default_factory=list, description="component_ids this one depends on."
    )


class Budget(_TextModel):
    """A complete historical budget with its components."""

    budget_id: str = Field(description="Stable budget id, e.g. 'BUD-2024-014'.")
    client_metadata: ClientMetadata
    project_summary: str = Field(description="One-line summary of the project.")
    main_technology: str = Field(description="Primary technology / stack of the project.")
    year: int = Field(ge=2000, le=2100, description="Year the budget was produced.")
    total_estimated_hours: int = Field(ge=0, description="Sum of component hours, as recorded.")
    components: list[BudgetComponent] = Field(min_length=1, description="Budget line items.")


class Chunk(BaseModel):
    """A fragment ready to be embedded.

    ``text`` is what gets sent to the embeddings API; ``metadata`` carries
    filterable fields that travel alongside the chunk but are NOT embedded.
    """

    chunk_id: str = Field(description="Traceable id, format '{budget_id}::{component_id}'.")
    text: str = Field(description="Embeddable text: parent context + component detail.")
    metadata: dict = Field(default_factory=dict, description="Filterable, non-embedded fields.")
    token_count: int = Field(ge=0, description="Token count of ``text`` (tiktoken).")


class EmbeddedChunk(Chunk):
    """A :class:`Chunk` with its embedding vector attached."""

    embedding: list[float] = Field(
        description="Dense embedding vector (1536 dims for text-embedding-3-small)."
    )


class IngestRequest(_TextModel):
    """Payload for ``POST /embeddings/ingest``: one request = one document.

    ``content`` is validated as a :class:`Budget`, so a malformed budget is a 422 before the database or the
    embeddings API are touched.
    """

    source_path: str = Field(min_length=1, description="Provenance of the document; unique per ingest.")
    document_type: str = Field(
        min_length=1, max_length=50, description="Document family, e.g. 'historical_budget'."
    )
    content: Budget = Field(description="Full budget JSON, as produced upstream.")


class IngestResponse(BaseModel):
    """Response for ``POST /embeddings/ingest``: identifiers and metrics. Vectors stay in pgvector."""

    document_id: int = Field(description="Primary key of the persisted document.")
    chunks_created: int = Field(ge=0, description="Chunks persisted for this document.")
    embedding_dimension: int = Field(ge=0, description="Dimensionality of the stored vectors.")
    ingestion_time_ms: int = Field(ge=0, description="Wall-clock ingest time.")


class SearchRequest(_TextModel):
    """Payload for ``POST /search``."""

    query: str = Field(min_length=1, max_length=2000, description="Free-text semantic query.")
    k: int = Field(default=5, ge=1, le=50, description="Number of nearest chunks to return.")
    mode: Literal["vector", "hybrid"] | None = Field(
        default=None, description="Search mode; omitted = the SEARCH_MODE setting."
    )
    rerank: bool | None = Field(
        default=None,
        description="Cross-encoder reranking; omitted = the RERANK_ENABLED setting. When on, the response holds "
        "RERANK_TOP_N hits instead of k.",
    )


class CollectionStats(BaseModel):
    """Size of one chunk collection and whether its vector index exists (``ChunkStore.corpus_stats``)."""

    collection: Collection
    documents: int = Field(ge=0, description="Distinct documents that own chunks in the collection.")
    chunks: int = Field(ge=0)
    hnsw_indexed: bool = Field(description="Whether the collection's HNSW halfvec index exists.")


class SearchHit(BaseModel):
    """One ranked chunk. ``chunk_id`` is the database key; the traceable corpus id travels in ``metadata``."""

    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float | None = Field(
        default=None, description="Cosine distance (lower = more similar); null for lexical-only hits."
    )
    rrf_score: float | None = Field(default=None, description="Reciprocal Rank Fusion score (hybrid mode only).")
    rerank_score: float | None = Field(default=None, description="Cross-encoder score (when reranked).")
    document_date: date | None = Field(
        default=None, description="Date of the source document; read by temporal decay (undated = no penalty)."
    )
    metadata: dict


class SearchResponse(BaseModel):
    """Response for ``POST /search``."""

    query: str
    k: int
    mode: Literal["vector", "hybrid"] = Field(description="Effective search mode.")
    rerank: bool = Field(description="Whether the cross-encoder reranked the candidates.")
    search_time_ms: int = Field(ge=0)
    embed_ms: int = Field(ge=0, description="Query embedding time (0 when a precomputed vector was supplied).")
    retrieval_ms: int = Field(ge=0, description="Database retrieval time (vector, plus lexical and fusion in hybrid).")
    rerank_ms: int = Field(ge=0, description="Cross-encoder rescoring time (0 when not reranked).")
    results: list[SearchHit]


class CollectionHit(SearchHit):
    """A :class:`SearchHit` of the advanced pipeline: it also says which collection it came from (chunk ids are only
    unique within one) and carries the final score after rerank (sigmoid) and temporal decay."""

    collection: Collection
    score: float | None = Field(default=None, description="Final ranking score (rerank sigmoid x decay, else positional).")


class AdvancedSearchRequest(_TextModel):
    """Payload for ``POST /search/advanced``. A ``None`` toggle means "use the setting"."""

    query: str = Field(min_length=1, max_length=2000, description="Free-text query.")
    k: int = Field(default=5, ge=1, le=50, description="Number of results to return.")
    collections: list[Collection] | None = Field(
        default=None, description="Search exactly these collections (routing level 'explicit', no router)."
    )
    mode: Literal["vector", "hybrid"] | None = None
    rerank: bool | None = None
    routing_enabled: bool | None = None
    query_transform_enabled: bool | None = None
    temporal_decay_enabled: bool | None = None
    # Hard filters are accepted and reported but NOT applied yet: the chunk store has no metadata filtering.
    technologies: list[str] | None = None
    sectors: list[str] | None = None
    min_date: date | None = None
    doc_version: str | None = None


class RoutingInfo(BaseModel):
    level: str
    targets: list[Collection]
    reason: str


class SubQueryInfo(BaseModel):
    topic: str
    query: str


class StagesInfo(BaseModel):
    """The effective stage configuration of one request."""

    mode: Literal["vector", "hybrid"]
    rerank: bool
    routing: bool
    query_transform: bool
    temporal_decay: bool


class AdvancedSearchResponse(BaseModel):
    """Results plus how they were obtained (routing, technique, sub-queries, per-stage cardinalities)."""

    query: str
    k: int
    stages: StagesInfo
    routing: RoutingInfo
    technique: str
    subqueries: list[SubQueryInfo]
    cardinality: dict[str, int] = Field(
        description="Hits per stage: one entry per searched collection (after per-collection fusion), then "
        "'pool' (cross-collection merge), 'reranked' (when reranking) and 'results'."
    )
    ignored_filters: list[str] = Field(
        description="Hard filters present in the request that were not applied (unsupported by the store)."
    )
    search_time_ms: int = Field(ge=0)
    results: list[CollectionHit]


class TaskNeighbor(BaseModel):
    """One historical task that matched the query task, for transparency."""

    source_id: int = Field(description="Database id of the matched historical_task chunk.")
    budget_id: str | None = Field(default=None, description="Traceable parent corpus id.")
    estimated_hours: int = Field(ge=0, description="Hours recorded for this historical task.")
    distance: float = Field(description="Cosine distance to the query task (lower = closer).")


class HourRange(BaseModel):
    """Honest-uncertainty range for a task whose historical neighbours disagree (the point estimate is kept)."""

    low: int = Field(ge=0, description="Lowest neighbour hours.")
    high: int = Field(ge=0, description="Highest neighbour hours.")
    reason: str = Field(description="Why the range exists (which sources disagree).")


class TaskHoursEstimate(BaseModel):
    """Hours derived for one task from the historical task corpus.

    ``has_match=False`` (no neighbour under the distance threshold) leaves ``estimated_hours``, ``reliability`` and
    ``dispersion`` null: the caller flags the row and a human supplies the number.
    """

    module: str = Field(description="Module the task belongs to (echoed back).")
    task: str = Field(description="Task name (echoed back).")
    estimated_hours: int | None = Field(default=None, ge=0, description="Weighted-consensus hours, or null.")
    reliability: float | None = Field(
        default=None, ge=0.0, le=1.0, description="0..1 confidence in the hours (closeness x neighbour agreement)."
    )
    has_match: bool = Field(description="Whether any neighbour crossed the distance threshold.")
    dispersion: float | None = Field(
        default=None, ge=0.0, description="Spread of neighbour hours (coefficient of variation); higher = less agreement."
    )
    neighbors: list[TaskNeighbor] = Field(default_factory=list, description="Neighbours behind the consensus.")
    hours_range: HourRange | None = Field(
        default=None, description="min..max of the neighbours when their dispersion crosses the contradiction threshold."
    )


class TaskHoursTaskInput(BaseModel):
    """One task to estimate (name + optional description)."""

    name: str = Field(min_length=1)
    description: str | None = None


class TaskHoursModuleInput(BaseModel):
    """One module with its tasks."""

    name: str = Field(min_length=1)
    tasks: list[TaskHoursTaskInput] = Field(default_factory=list)


class TaskHoursRequest(BaseModel):
    """Payload for ``POST /estimate/tasks/hours``."""

    modules: list[TaskHoursModuleInput] = Field(min_length=1)


class TaskHoursResult(BaseModel):
    """Per-task hours estimates, in the order the tasks were submitted."""

    tasks: list[TaskHoursEstimate] = Field(default_factory=list)



# --- Corpus expansion (session 11 live): POST /embeddings/index/runs, GET /embeddings/index/jobs/{id}, /stats ---

IndexJobStatus = Literal["pending", "running", "completed", "failed"]


class IndexRunRequest(BaseModel):
    """A batch of NEW budgets to add to the corpus (``chunks`` collection); ones already present are skipped."""

    documents: list[Budget] = Field(min_length=1, max_length=200)
    document_type: str = Field(default="historical_budget", min_length=1, max_length=50)


class IndexRunResponse(BaseModel):
    job_id: uuid.UUID
    documents_total: int
    status: IndexJobStatus


class IndexJobView(BaseModel):
    """Progress of a corpus-expansion job; ``documents_processed`` counts indexed plus skipped documents."""

    job_id: uuid.UUID
    status: IndexJobStatus
    documents_processed: int
    error_message: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class CorpusStats(BaseModel):
    collections: list[CollectionStats]
    total_chunks: int
