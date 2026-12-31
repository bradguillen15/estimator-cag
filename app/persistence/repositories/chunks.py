"""Postgres + pgvector ``ChunkStore`` (async, asyncpg). Callers see Protocols and schemas, never ORM rows."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import Select, Text, cast, func, literal_column, select, text
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.embedding_pipeline.schemas import Collection, CollectionStats, EmbeddedChunk, SearchHit
from app.embedding_pipeline.store import BUDGET_COMPONENT, DuplicateDocumentError
from app.persistence.models import (
    EMBEDDING_DIMENSIONS,
    ChunkRow,
    DocumentRow,
    TechnicalDocChunkRow,
    TranscriptChunkRow,
)


_MODEL_BY_COLLECTION: dict[Collection, type[ChunkRow | TranscriptChunkRow | TechnicalDocChunkRow]] = {
    Collection.BUDGETS: ChunkRow,
    Collection.TRANSCRIPTS: TranscriptChunkRow,
    Collection.TECHNICAL_DOCS: TechnicalDocChunkRow,
}


def _model_for(collection: Collection) -> type[ChunkRow | TranscriptChunkRow | TechnicalDocChunkRow]:
    return _MODEL_BY_COLLECTION[collection]


def _search_statement(
    query_vector: list[float],
    k: int,
    collection: Collection = Collection.BUDGETS,
    chunk_types: list[str] | None = None,
) -> Select:
    """k-NN statement ordered by cosine distance on the ``halfvec`` cast of the embedding.

    The cast must match the expression of the collection's ``*_embedding_halfvec_idx`` (migrations 0003 / 0005)
    exactly; otherwise the planner silently ignores the HNSW index and falls back to a sequential scan.
    """
    model = _model_for(collection)
    distance = cast(model.embedding, HALFVEC(EMBEDDING_DIMENSIONS)).cosine_distance(query_vector)
    stmt = (
        select(
            model.id,
            model.document_id,
            model.chunk_type,
            model.content,
            model.metadata_,
            distance.label("distance"),
        )
        .where(model.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    if chunk_types is not None:
        stmt = stmt.where(model.chunk_type.in_(chunk_types))
    return stmt


def _lexical_statement(
    query_text: str,
    k: int,
    collection: Collection = Collection.BUDGETS,
    chunk_types: list[str] | None = None,
) -> Select:
    """Full-text statement over ``content_tsv`` (GIN index of migrations 0004 / 0005), OR semantics.

    ``plainto_tsquery`` sanitizes arbitrary user text (no operator injection) but joins the terms with ``&``; the
    ``replace`` turns it into ``|`` so a long project description matches any of its terms and ``ts_rank_cd``
    orders by how many/how close they are. An all-stop-word query yields an empty tsquery that matches nothing.
    The config (``english``) must match the one of the generated column.
    """
    tsquery = cast(
        func.replace(
            cast(func.plainto_tsquery(literal_column("'english'::regconfig"), query_text), Text), "&", "|"
        ),
        TSQUERY,
    )
    model = _model_for(collection)
    stmt = (
        select(
            model.id,
            model.document_id,
            model.chunk_type,
            model.content,
            model.metadata_,
        )
        .where(model.content_tsv.op("@@")(tsquery))
        .order_by(func.ts_rank_cd(model.content_tsv, tsquery).desc(), model.id)
        .limit(k)
    )
    if chunk_types is not None:
        stmt = stmt.where(model.chunk_type.in_(chunk_types))
    return stmt


class SqlChunkStoreTransaction:
    """Works on a session whose transaction is owned by :meth:`PostgresChunkStore.transaction`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_document_id(self, source_path: str) -> int | None:
        stmt = select(DocumentRow.id).where(DocumentRow.source_path == source_path).limit(1)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def find_document_id_by_budget_id(self, budget_id: str) -> int | None:
        stmt = select(DocumentRow.id).where(DocumentRow.metadata_["budget_id"].astext == budget_id).limit(1)
        return (await self._session.execute(stmt)).scalar_one_or_none()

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
        model = _model_for(collection)
        document = DocumentRow(source_path=source_path, document_type=document_type, metadata_=metadata)
        try:
            # Savepoint: a unique violation rolls back only this insert, so the lookup below still works.
            async with self._session.begin_nested():
                self._session.add(document)
                await self._session.flush()  # assigns document.id; nothing is committed yet
        except IntegrityError:
            existing_id = await self.find_document_id(source_path)
            if existing_id is None:
                raise
            raise DuplicateDocumentError(existing_id) from None
        self._session.add_all(
            model(
                document_id=document.id,
                chunk_type=chunk_type,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_={"chunk_id": chunk.chunk_id, "token_count": chunk.token_count, **chunk.metadata},
            )
            for chunk in chunks
        )
        return document.id


class PostgresChunkStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[SqlChunkStoreTransaction]:
        """One session, one transaction: commit when the block exits, roll back if it raises."""
        async with self._session_factory() as session, session.begin():
            yield SqlChunkStoreTransaction(session)

    async def search(
        self,
        query_vector: list[float],
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """k-NN by cosine distance (pgvector ``<=>``), served by the collection's HNSW halfvec index (migrations 0003 / 0005).

        Cosine rather than L2 or inner product: OpenAI embeddings are normalized, so the ranking would match, but
        cosine is the RAG convention and matches the ``halfvec_cosine_ops`` operator class of the index. The index
        is an expression index, so the ORDER BY must use the exact same ``embedding::halfvec(1536)`` cast and a
        cosine operator; anything else (plain ``embedding <=> q``, ``<->``) is silently a sequential scan.
        """
        stmt = _search_statement(query_vector, k, collection, chunk_types)
        async with self._session_factory() as session:
            # An HNSW scan returns at most ef_search rows (40 by default), whatever the LIMIT says.
            await session.execute(text(f"SET LOCAL hnsw.ef_search = {min(max(int(k), 40), 1000)}"))
            rows = (await session.execute(stmt)).all()
        return [
            SearchHit(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_type=row.chunk_type,
                content=row.content,
                distance=float(row.distance),
                metadata=row.metadata_,
            )
            for row in rows
        ]

    async def search_lexical(
        self,
        query_text: str,
        k: int,
        *,
        collection: Collection = Collection.BUDGETS,
        chunk_types: list[str] | None = None,
    ) -> list[SearchHit]:
        """Full-text search (``content_tsv @@ tsquery``, GIN-served), ranked by ``ts_rank_cd``; no distance."""
        stmt = _lexical_statement(query_text, k, collection, chunk_types)
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()
        return [
            SearchHit(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_type=row.chunk_type,
                content=row.content,
                distance=None,
                metadata=row.metadata_,
            )
            for row in rows
        ]

    async def corpus_stats(self) -> list[CollectionStats]:
        """Per collection: distinct documents, chunks and whether ``{table}_embedding_halfvec_idx`` exists."""
        index_exists = text("SELECT EXISTS (SELECT 1 FROM pg_indexes WHERE indexname = :name)")
        stats: list[CollectionStats] = []
        async with self._session_factory() as session:
            for collection, model in _MODEL_BY_COLLECTION.items():
                chunks = (await session.execute(select(func.count()).select_from(model))).scalar_one()
                documents = (await session.execute(select(func.count(func.distinct(model.document_id))))).scalar_one()
                indexed = (
                    await session.execute(index_exists, {"name": f"{model.__tablename__}_embedding_halfvec_idx"})
                ).scalar_one()
                stats.append(
                    CollectionStats(
                        collection=collection, documents=int(documents), chunks=int(chunks), hnsw_indexed=bool(indexed)
                    )
                )
        return stats
