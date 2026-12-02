"""``ChunkStore.corpus_stats`` over the in-memory store (the Postgres query itself is not exercised in tests)."""

import asyncio

from app.embedding_pipeline.schemas import Collection, EmbeddedChunk
from tests.fakes_vector_store import FakeChunkStore


def _chunk(chunk_id: int) -> EmbeddedChunk:
    return EmbeddedChunk(chunk_id=str(chunk_id), text="t", token_count=1, metadata={}, embedding=[1.0, 0.0])


async def _seed(store: FakeChunkStore) -> None:
    async with store.transaction() as tx:
        await tx.add_document_with_chunks(
            source_path="a", document_type="budget", metadata={}, chunks=[_chunk(0), _chunk(1)]
        )
        await tx.add_document_with_chunks(
            source_path="b", document_type="transcript", metadata={}, chunks=[_chunk(0)],
            collection=Collection.TRANSCRIPTS, chunk_type="transcript_segment",
        )


def test_corpus_stats_has_one_entry_per_collection() -> None:
    store = FakeChunkStore()
    asyncio.run(_seed(store))
    stats = {s.collection: s for s in asyncio.run(store.corpus_stats())}
    assert set(stats) == set(Collection)
    assert (stats[Collection.BUDGETS].documents, stats[Collection.BUDGETS].chunks) == (1, 2)
    assert (stats[Collection.TRANSCRIPTS].documents, stats[Collection.TRANSCRIPTS].chunks) == (1, 1)
    assert (stats[Collection.TECHNICAL_DOCS].documents, stats[Collection.TECHNICAL_DOCS].chunks) == (0, 0)
