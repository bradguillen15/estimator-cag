"""Incremental corpus expansion (session 11 live): add NEW budgets and index them.

A thin batch loop over ``EmbeddingIngestService.ingest`` (chunk -> embed -> persist, with its duplicate guard), so no
ingest logic is re-implemented. It skips documents already present (same ``budget_id`` in the document metadata,
whatever the ``source_path``, or the same ``source_path``) instead of failing the batch, and reports per-document progress through ``on_progress``. Budgets land in the ``chunks`` collection, where the
HNSW halfvec index picks them up incrementally. The same embedding model is used; re-embedding the existing corpus is
out of scope.

``CorpusIndexService`` also owns the background job around the loop (job row via the injected ``JobsScope``, so the
router stays HTTP-only) and the corpus stats. Jobs repositories are sync, so their short writes run in a thread.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import structlog

from app.embedding_pipeline.ingest_service import EmbeddingIngestService
from app.embedding_pipeline.schemas import Budget, CorpusStats
from app.embedding_pipeline.store import ChunkStore, DuplicateDocumentError
from app.exceptions import IngestionJobNotFoundError
from app.services.ingestion.jobs import Job, JobsRepository
from app.services.ingestion.orchestrator import JobsScope

log = structlog.get_logger()

T = TypeVar("T")

SOURCE_PREFIX = "corpus-expansion"
JOB_SOURCE_NAME = "corpus-expansion"


@dataclass(frozen=True)
class CorpusExpansionResult:
    documents_indexed: int
    documents_skipped: int
    chunks_created: int


class CorpusIndexService:
    def __init__(self, ingest: EmbeddingIngestService, *, store: ChunkStore, jobs_scope: JobsScope) -> None:
        self._ingest = ingest
        self._store = store
        self._jobs_scope = jobs_scope

    async def expand(
        self,
        documents: list[Budget],
        *,
        document_type: str = "historical_budget",
        source_prefix: str = SOURCE_PREFIX,
        on_progress: Callable[[int], None] | None = None,
    ) -> CorpusExpansionResult:
        """Adds every document; one already present is skipped. ``on_progress`` gets indexed + skipped after each."""
        indexed = skipped = chunks = 0
        for document in documents:
            source_path = f"{source_prefix}::{document.budget_id}"
            # The budget id is the identity: the same budget may already be in under another source path (seed ingest).
            async with self._store.transaction() as tx:
                existing_id = await tx.find_document_id_by_budget_id(document.budget_id)
            if existing_id is not None:
                skipped += 1
                log.info("corpus_expansion_skip_duplicate", source_path=source_path, existing_document_id=existing_id)
                if on_progress is not None:
                    on_progress(indexed + skipped)
                continue
            try:
                response = await self._ingest.ingest(source_path=source_path, document_type=document_type, budget=document)
                indexed += 1
                chunks += response.chunks_created
            except DuplicateDocumentError:
                skipped += 1
                log.info("corpus_expansion_skip_duplicate", source_path=source_path)
            except Exception as exc:
                exc.add_note(document.budget_id)  # run_job names the document that stopped the batch
                raise
            if on_progress is not None:
                on_progress(indexed + skipped)
        log.info("corpus_expansion_done", documents_indexed=indexed, documents_skipped=skipped, chunks_created=chunks)
        return CorpusExpansionResult(documents_indexed=indexed, documents_skipped=skipped, chunks_created=chunks)

    # --- job lifecycle (pending -> running -> completed | failed) ---

    async def start_run(self) -> Job:
        return await asyncio.to_thread(self._jobs_call, lambda repo: repo.create(JOB_SOURCE_NAME))

    async def run_job(self, job_id: uuid.UUID, documents: list[Budget], document_type: str) -> None:
        """Background entry point: never raises, the job row carries the outcome."""
        try:
            await self._job_write(lambda repo: repo.mark_running(job_id))

            def progress(count: int) -> None:
                # One short blocking write per document (each one embeds, so this is negligible). It stays inline,
                # not fire-and-forget, so a late progress write can never overwrite the final count.
                self._jobs_call(lambda repo: repo.set_documents_count(job_id, count))

            result = await self.expand(documents, document_type=document_type, on_progress=progress)
            await self._job_write(lambda repo: repo.mark_completed(job_id, documents_count=result.documents_indexed + result.documents_skipped))
        except Exception as exc:  # noqa: BLE001 — record the failure, keep the details in the log.
            log.error("corpus_expansion_failed", job_id=str(job_id), error_type=type(exc).__name__, error=str(exc)[:400])
            # The text of the exception carries SQL and vectors: it stays in the log.
            where = "".join(f" in budget {note}" for note in getattr(exc, "__notes__", [])[-1:])
            message = f"{type(exc).__name__}{where}"
            try:
                await self._job_write(lambda repo: repo.mark_failed(job_id, error_message=message))
            except Exception as write_exc:  # noqa: BLE001
                log.error("corpus_expansion_mark_failed_failed", job_id=str(job_id), error=str(write_exc)[:200])

    async def get_job(self, job_id: uuid.UUID) -> Job:
        job = await asyncio.to_thread(self._jobs_call, lambda repo: repo.get(job_id))
        if job is None:
            raise IngestionJobNotFoundError(job_id)
        return job

    async def stats(self) -> CorpusStats:
        collections = await self._store.corpus_stats()
        return CorpusStats(collections=collections, total_chunks=sum(c.chunks for c in collections))

    def _jobs_call(self, fn: Callable[[JobsRepository], T]) -> T:
        with self._jobs_scope() as repo:
            return fn(repo)

    async def _job_write(self, fn: Callable[[JobsRepository], object]) -> None:
        await asyncio.to_thread(self._jobs_call, fn)
