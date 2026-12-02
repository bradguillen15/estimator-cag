"""Vector store abstraction for the embedding pipeline (session 8).

The ingest service sees these Protocols only; the Postgres + pgvector implementation lives in
``app/persistence/repositories/chunks.py``, the only place that touches SQLAlchemy.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Protocol

from app.embedding_pipeline.schemas import Collection, CollectionStats, EmbeddedChunk, SearchHit

# The structural chunker emits one chunk per budget component.
BUDGET_COMPONENT = "budget_component"


class DuplicateDocumentError(Exception):
    """A document with the same ``source_path`` is already ingested."""

    def __init__(self, document_id: int) -> None:
        super().__init__(f"Document already ingested (id={document_id})")
        self.document_id = document_id


class ChunkStoreTransaction(Protocol):
    """Operations that run inside one database transaction (committed on exit, rolled back on error)."""

    async def find_document_id(self, source_path: str) -> int | None: ...

    async def find_document_id_by_budget_id(self, budget_id: str) -> int | None:
        """A document whose metadata carries ``budget_id``, whatever its ``source_path``."""
        ...

    async def add_document_with_chunks(
        self,
        *,
        source_path: str,
        document_type: str,
        metadata: dict,
        chunks: list[EmbeddedChunk],
        collection: Collection = Collection.BUDGETS,
        chunk_type: str = BUDGET_COMPONENT,
    ) -> int:
        """Insert the document (always in ``documents``) and its chunks into ``collection``. Raises :class:`DuplicateDocumentError` when ``source_path`` is
        already taken (the unique index decides, so concurrent ingests cannot both win)."""
        ...


class ChunkStore(Protocol):
    def transaction(self) -> AbstractAsyncContextManager[ChunkStoreTransaction]: ...

    async def search(
        self,
        query_vector: list[float],
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """The ``k`` chunks of ``collection`` nearest to ``query_vector`` by cosine distance, closest first.

        ``chunk_types`` (optional) keeps only chunks whose ``chunk_type`` is in the list."""
        ...

    async def search_lexical(
        self,
        query_text: str,
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """The ``k`` chunks best matching ``query_text`` by full-text search, best first.

        Terms are OR-ed (a long description would match nothing with AND). ``distance`` is ``None`` on these hits:
        a lexical match has no cosine distance. ``collection`` / ``chunk_types`` behave as in :meth:`search`. A query without searchable terms returns an empty list.
        """
        ...

    async def corpus_stats(self) -> list[CollectionStats]:
        """One entry per collection: distinct documents, chunks and whether its HNSW index exists."""
        ...
