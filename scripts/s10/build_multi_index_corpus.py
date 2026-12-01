#!/usr/bin/env python3
"""Ingest the session 10 transcript and technical-doc collections (multi-index).

The budgets corpus goes in over HTTP (``POST /embeddings/ingest``); this script seeds the two NEW collections
(``transcripts`` and ``technical_docs``) straight through the project's ``ChunkStore``, with the same embedder as
the endpoint. One chunk per transcript segment and per doc section, each with its collection's own metadata schema
(transcripts: ``meeting_date`` + speakers; docs: ``version``) and the ``chunk_type`` from the collection registry, so
routing, hard filters and temporal decay return sensible results. Source ids are ``TR-*`` and ``DOC-*``.

Idempotent: a document whose ``source_path`` already exists is skipped. To wipe::

    DELETE FROM documents WHERE document_type IN ('meeting_transcript', 'technical_doc');

Manual tool: it makes BILLED embedding calls and is never part of pytest or CI. Usage (repo root, schema migrated)::

    uv run python scripts/s10/build_multi_index_corpus.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embedding_pipeline.collections import spec_for  # noqa: E402
from app.embedding_pipeline.schemas import Chunk, Collection, EmbeddedChunk  # noqa: E402
from app.embedding_pipeline.store import ChunkStore, DuplicateDocumentError  # noqa: E402

TRANSCRIPTS_PATH = ROOT / "data" / "transcripts_sample.json"
DOCS_PATH = ROOT / "data" / "technical_docs_sample.json"

TRANSCRIPT_DOCUMENT_TYPE = "meeting_transcript"
DOC_DOCUMENT_TYPE = "technical_doc"

TokenCounter = Callable[[str], int]


def _chunk(count_tokens: TokenCounter, *, chunk_id: str, header: str, body: str, metadata: dict) -> Chunk:
    """One embeddable chunk: a small contextual header plus the body text."""
    text = f"{header}\n{body}".strip()
    return Chunk(chunk_id=chunk_id, text=text, metadata=metadata, token_count=count_tokens(text))


def transcript_chunks(count_tokens: TokenCounter, transcript: dict) -> list[Chunk]:
    """One chunk per transcript segment."""
    tid = transcript["transcript_id"]
    header = f"Meeting: {transcript['project']} ({transcript['meeting_date']})"
    return [
        _chunk(
            count_tokens,
            chunk_id=f"{tid}::{segment['segment_id']}",
            header=f"{header} - topic: {segment['topic']}",
            body=segment["text"],
            metadata={
                "transcript_id": tid,
                "segment_id": segment["segment_id"],
                "project": transcript["project"],
                "meeting_date": transcript["meeting_date"],
                "speakers": segment.get("speakers", []),
                "topic": segment["topic"],
            },
        )
        for segment in transcript["segments"]
    ]


def doc_chunks(count_tokens: TokenCounter, doc: dict) -> list[Chunk]:
    """One chunk per doc section."""
    did = doc["doc_id"]
    header = f"Doc: {doc['title']} (version {doc['version']})"
    return [
        _chunk(
            count_tokens,
            chunk_id=f"{did}::{section['section_id']}",
            header=f"{header} - {section['heading']}",
            body=section["text"],
            metadata={
                "doc_id": did,
                "section_id": section["section_id"],
                "heading": section["heading"],
                "version": doc["version"],
                "component": doc.get("component", "unknown"),
            },
        )
        for section in doc["sections"]
    ]


def transcript_document_metadata(transcript: dict) -> dict:
    return {
        "source_id": transcript["transcript_id"],
        "project": transcript["project"],
        "meeting_date": transcript["meeting_date"],
    }


def doc_document_metadata(doc: dict) -> dict:
    return {"source_id": doc["doc_id"], "title": doc["title"], "version": doc["version"]}


async def ingest_collection(
    store: ChunkStore,
    embed_many: Callable[[list[Chunk]], list[EmbeddedChunk]],
    count_tokens: TokenCounter,
    *,
    items: list[dict],
    source_file: str,
    document_type: str,
    collection: Collection,
    build_chunks: Callable[[TokenCounter, dict], list[Chunk]],
    build_metadata: Callable[[dict], dict],
) -> tuple[int, int]:
    """Embed and persist each document of one collection; returns ``(ingested, skipped)``.

    No transaction is open while embedding (the API may sleep through rate-limit retries).
    """
    spec = spec_for(collection)
    created = skipped = 0
    for item in items:
        metadata = build_metadata(item)
        source_path = f"{source_file}::{metadata['source_id']}"

        async with store.transaction() as tx:
            if await tx.find_document_id(source_path) is not None:
                skipped += 1
                continue

        embedded = await asyncio.to_thread(embed_many, build_chunks(count_tokens, item))

        try:
            async with store.transaction() as tx:
                await tx.add_document_with_chunks(
                    source_path=source_path,
                    document_type=document_type,
                    metadata=metadata,
                    chunks=embedded,
                    collection=collection,
                    chunk_type=spec.chunk_type,
                )
        except DuplicateDocumentError:  # a concurrent run won the race
            skipped += 1
            continue
        created += 1
    return created, skipped


async def ingest_all(
    store: ChunkStore,
    embed_many: Callable[[list[Chunk]], list[EmbeddedChunk]],
    count_tokens: TokenCounter,
    *,
    transcripts: list[dict],
    docs: list[dict],
) -> dict[str, tuple[int, int]]:
    return {
        "transcripts": await ingest_collection(
            store,
            embed_many,
            count_tokens,
            items=transcripts,
            source_file="data/transcripts_sample.json",
            document_type=TRANSCRIPT_DOCUMENT_TYPE,
            collection=Collection.TRANSCRIPTS,
            build_chunks=transcript_chunks,
            build_metadata=transcript_document_metadata,
        ),
        "technical_docs": await ingest_collection(
            store,
            embed_many,
            count_tokens,
            items=docs,
            source_file="data/technical_docs_sample.json",
            document_type=DOC_DOCUMENT_TYPE,
            collection=Collection.TECHNICAL_DOCS,
            build_chunks=doc_chunks,
            build_metadata=doc_document_metadata,
        ),
    }


async def main() -> int:
    from app.dependencies import get_chunk_store, get_openai_embedder
    from app.embedding_pipeline.chunker import EMBEDDING_MODEL
    import tiktoken

    embedder = get_openai_embedder()
    if embedder is None:
        print("ERROR: no OpenAI client available (OPENAI_API_KEY missing).", file=sys.stderr)
        return 1
    encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)

    def count_tokens(text: str) -> int:
        return len(encoding.encode(text, disallowed_special=()))

    transcripts = json.loads(TRANSCRIPTS_PATH.read_text(encoding="utf-8"))
    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    results = await ingest_all(
        get_chunk_store(), embedder.embed_many, count_tokens, transcripts=transcripts, docs=docs
    )
    for label, (created, skipped) in results.items():
        print(f"{label}: {created} ingested, {skipped} already present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
