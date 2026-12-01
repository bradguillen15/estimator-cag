"""Multi-index corpus: sample JSON -> chunks (pure) and ingest through the fake store with a fake embedder."""

import asyncio
import json
from pathlib import Path

from app.embedding_pipeline.collections import spec_for
from app.embedding_pipeline.schemas import Chunk, Collection, EmbeddedChunk
from scripts.s10 import build_multi_index_corpus as corpus
from tests.fakes_vector_store import FakeChunkStore

_DATA = Path(__file__).resolve().parent.parent / "data"
TRANSCRIPTS = json.loads((_DATA / "transcripts_sample.json").read_text(encoding="utf-8"))
DOCS = json.loads((_DATA / "technical_docs_sample.json").read_text(encoding="utf-8"))


def _count(text: str) -> int:
    return len(text.split())


class _FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        self.calls += 1
        return [EmbeddedChunk(**chunk.model_dump(), embedding=[1.0, 0.0]) for chunk in chunks]


def test_transcript_chunks_one_per_segment_with_dates_and_ids() -> None:
    transcript = TRANSCRIPTS[0]
    chunks = corpus.transcript_chunks(_count, transcript)

    assert len(chunks) == len(transcript["segments"])
    assert chunks[0].chunk_id == f"{transcript['transcript_id']}::{transcript['segments'][0]['segment_id']}"
    assert chunks[0].metadata["transcript_id"].startswith("TR-")
    spec = spec_for(Collection.TRANSCRIPTS)
    assert spec.date_of(chunks[0].metadata) is not None  # temporal decay can read the meeting date
    assert transcript["segments"][0]["text"] in chunks[0].text


def test_doc_chunks_one_per_section_with_version() -> None:
    doc = DOCS[0]
    chunks = corpus.doc_chunks(_count, doc)

    assert len(chunks) == len(doc["sections"])
    assert chunks[0].metadata["doc_id"].startswith("DOC-")
    assert chunks[0].metadata["version"] == doc["version"]
    assert spec_for(Collection.TECHNICAL_DOCS).date_of(chunks[0].metadata) is None


def test_ingest_all_stores_each_collection_with_its_chunk_type_and_is_idempotent() -> None:
    store = FakeChunkStore()
    embedder = _FakeEmbedder()

    def run() -> dict[str, tuple[int, int]]:
        return asyncio.run(
            corpus.ingest_all(store, embedder.embed_many, _count, transcripts=TRANSCRIPTS, docs=DOCS)
        )

    assert run() == {"transcripts": (len(TRANSCRIPTS), 0), "technical_docs": (len(DOCS), 0)}
    by_collection = {c: [d for d in store.documents if d.collection == c] for c in Collection}
    assert len(by_collection[Collection.TRANSCRIPTS]) == len(TRANSCRIPTS)
    assert all(d.chunk_type == "meeting_segment" for d in by_collection[Collection.TRANSCRIPTS])
    assert all(d.chunk_type == "doc_section" for d in by_collection[Collection.TECHNICAL_DOCS])
    assert all(d.document_type == "meeting_transcript" for d in by_collection[Collection.TRANSCRIPTS])
    assert by_collection[Collection.BUDGETS] == []
    assert embedder.calls == len(TRANSCRIPTS) + len(DOCS)  # one embed call per document

    # Second run: everything already present, nothing embedded again.
    assert run() == {"transcripts": (0, len(TRANSCRIPTS)), "technical_docs": (0, len(DOCS))}
    assert embedder.calls == len(TRANSCRIPTS) + len(DOCS)

    # Searchable per collection through the store.
    hits = asyncio.run(store.search([1.0, 0.0], 3, collection=Collection.TRANSCRIPTS))
    assert hits and all(h.chunk_type == "meeting_segment" for h in hits)
