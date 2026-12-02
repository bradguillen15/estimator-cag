"""In-memory ``ChunkStore`` with real transaction semantics: writes land only if the block exits cleanly."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from app.embedding_pipeline.schemas import Collection, CollectionStats, EmbeddedChunk, SearchHit
from app.embedding_pipeline.store import BUDGET_COMPONENT, DuplicateDocumentError


@dataclass
class StoredDocument:
    id: int
    source_path: str
    document_type: str
    metadata: dict
    chunks: list[EmbeddedChunk]
    collection: Collection = Collection.BUDGETS
    chunk_type: str = BUDGET_COMPONENT


@dataclass
class FakeChunkStore:
    documents: list[StoredDocument] = field(default_factory=list)
    rollbacks: int = 0
    open_transactions: int = 0

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_FakeTransaction]:
        tx = _FakeTransaction(self)
        self.open_transactions += 1
        try:
            yield tx
        except BaseException:
            self.rollbacks += 1
            raise
        finally:
            self.open_transactions -= 1
        self.documents.extend(tx.pending)

    def _chunks(self, collection: Collection, chunk_types: list[str] | None):
        for document in self.documents:
            if document.collection != collection:
                continue
            if chunk_types is not None and document.chunk_type not in chunk_types:
                continue
            for index, chunk in enumerate(document.chunks):
                yield document, index, chunk

    async def search(
        self,
        query_vector: list[float],
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        hits = [
            SearchHit(
                chunk_id=document.id * 1000 + index,
                document_id=document.id,
                chunk_type=document.chunk_type,
                content=chunk.text,
                distance=_cosine_distance(query_vector, chunk.embedding),
                metadata=chunk.metadata,
            )
            for document, index, chunk in self._chunks(collection, chunk_types)
        ]
        return sorted(hits, key=lambda hit: hit.distance)[:k]

    async def search_lexical(
        self,
        query_text: str,
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """OR-semantics term overlap: stands in for ``ts_rank_cd`` (no distance, like the Postgres store)."""
        terms = set(query_text.lower().split())
        scored = []
        for document, index, chunk in self._chunks(collection, chunk_types):
            overlap = len(terms & set(chunk.text.lower().split()))
            if overlap:
                hit = SearchHit(
                    chunk_id=document.id * 1000 + index,
                    document_id=document.id,
                    chunk_type=document.chunk_type,
                    content=chunk.text,
                    distance=None,
                    metadata=chunk.metadata,
                )
                scored.append((-overlap, hit.chunk_id, hit))
        return [hit for _, _, hit in sorted(scored, key=lambda item: item[:2])[:k]]


    async def corpus_stats(self) -> list[CollectionStats]:
        return [
            CollectionStats(
                collection=collection,
                documents=sum(1 for d in self.documents if d.collection == collection and d.chunks),
                chunks=sum(len(d.chunks) for d in self.documents if d.collection == collection),
                hnsw_indexed=True,
            )
            for collection in Collection
        ]


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1 - dot / (math.hypot(*a) * math.hypot(*b))


class _FakeTransaction:
    def __init__(self, store: FakeChunkStore) -> None:
        self._store = store
        self.pending: list[StoredDocument] = []

    async def find_document_id(self, source_path: str) -> int | None:
        return next((d.id for d in self._store.documents if d.source_path == source_path), None)

    async def find_document_id_by_budget_id(self, budget_id: str) -> int | None:
        return next((d.id for d in self._store.documents if d.metadata.get("budget_id") == budget_id), None)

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
        # Mirrors the unique index on source_path (independent of the find_document_id fast path).
        for document in self._store.documents:
            if document.source_path == source_path:
                raise DuplicateDocumentError(document.id)
        document = StoredDocument(
            id=len(self._store.documents) + len(self.pending) + 1,
            source_path=source_path,
            document_type=document_type,
            metadata=metadata,
            chunks=chunks,
            collection=collection,
            chunk_type=chunk_type,
        )
        self.pending.append(document)
        return document.id
