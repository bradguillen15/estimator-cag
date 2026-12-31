"""Corpus expansion (session 11 live): the batch loop, the background job and the three endpoints (fakes only)."""

import asyncio
import json
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.dependencies import get_corpus_index_service
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import EMBEDDING_DIM, OpenAIEmbedder
from app.embedding_pipeline.index_service import CorpusIndexService
from app.embedding_pipeline.ingest_service import EmbeddingIngestService
from app.embedding_pipeline.schemas import Budget
from app.main import app
from app.services.ingestion.jobs import InMemoryJobsRepository
from tests.fakes_vector_store import FakeChunkStore
from tests.test_embeddings_ingest_persist import _FakeEmbeddings

_SAMPLE = Path(__file__).resolve().parent.parent / "data" / "budgets_sample.json"


def _budgets(n: int = 2) -> list[dict]:
    return json.loads(_SAMPLE.read_text())[:n]


def _service(store: FakeChunkStore, repo: InMemoryJobsRepository, *, fail: bool = False) -> CorpusIndexService:
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=_FakeEmbeddings(fail=fail)))  # type: ignore[arg-type]
    ingest = EmbeddingIngestService(chunker=JSONStructuralChunker(), embedder=embedder, store=store)
    return CorpusIndexService(ingest, store=store, jobs_scope=lambda: nullcontext(repo))


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_expand_indexes_new_documents_and_reports_progress() -> None:
    store, repo, progress = FakeChunkStore(), InMemoryJobsRepository(), []
    docs = [Budget.model_validate(b) for b in _budgets(2)]
    result = asyncio.run(_service(store, repo).expand(docs, on_progress=progress.append))
    assert (result.documents_indexed, result.documents_skipped) == (2, 0)
    assert result.chunks_created == sum(len(d.components) for d in docs)
    assert progress == [1, 2]
    assert all(d.source_path.startswith("corpus-expansion::") for d in store.documents)
    assert EMBEDDING_DIM == len(store.documents[0].chunks[0].embedding)


def test_expand_skips_documents_already_present() -> None:
    store, repo = FakeChunkStore(), InMemoryJobsRepository()
    docs = [Budget.model_validate(b) for b in _budgets(2)]
    service = _service(store, repo)
    asyncio.run(service.expand(docs[:1]))
    result = asyncio.run(service.expand(docs))
    assert (result.documents_indexed, result.documents_skipped, len(store.documents)) == (1, 1, 2)


def test_expand_skips_a_budget_already_ingested_under_another_source_path() -> None:
    # Regression: the seed ingest stores BUD-x as `data/budgets_sample.json::BUD-x`; expansion used to look only at
    # `corpus-expansion::BUD-x`, so the same budget was indexed twice and duplicated every retrieval hit.
    store, repo = FakeChunkStore(), InMemoryJobsRepository()
    doc = Budget.model_validate(_budgets(1)[0])
    service = _service(store, repo)
    asyncio.run(service._ingest.ingest(source_path=f"data/budgets_sample.json::{doc.budget_id}", document_type="historical_budget", budget=doc))
    result = asyncio.run(service.expand([doc]))
    assert (result.documents_indexed, result.documents_skipped, len(store.documents)) == (0, 1, 1)


def _client(service: CorpusIndexService | None) -> TestClient:
    app.dependency_overrides[get_corpus_index_service] = lambda: service
    return TestClient(app)


def test_run_returns_202_and_the_job_completes_with_progress() -> None:
    store, repo = FakeChunkStore(), InMemoryJobsRepository()
    client = _client(_service(store, repo))
    response = client.post("/embeddings/index/runs", json={"documents": _budgets(2)})
    assert response.status_code == 202
    body = response.json()
    assert body["documents_total"] == 2 and body["status"] == "pending"
    job = client.get(f"/embeddings/index/jobs/{body['job_id']}").json()  # the background task already ran
    assert job["status"] == "completed" and job["documents_processed"] == 2 and job["error_message"] is None
    assert len(store.documents) == 2


def test_failed_expansion_marks_the_job_failed() -> None:
    client = _client(_service(FakeChunkStore(), InMemoryJobsRepository(), fail=True))
    body = client.post("/embeddings/index/runs", json={"documents": _budgets(1)}).json()
    job = client.get(f"/embeddings/index/jobs/{body['job_id']}").json()
    assert job["status"] == "failed"
    assert job["error_message"] == f"RuntimeError in budget {_budgets(1)[0]['budget_id']}"  # the raw text stays in the log


def test_unknown_job_is_404() -> None:
    response = _client(_service(FakeChunkStore(), InMemoryJobsRepository())).get(f"/embeddings/index/jobs/{uuid.uuid4()}")
    assert response.status_code == 404


def test_stats_report_every_collection_and_total() -> None:
    store, repo = FakeChunkStore(), InMemoryJobsRepository()
    client = _client(_service(store, repo))
    client.post("/embeddings/index/runs", json={"documents": _budgets(1)})
    body = client.get("/embeddings/index/stats").json()
    names = {c["collection"]: c for c in body["collections"]}
    assert set(names) == {"budgets", "transcripts", "technical_docs"}
    assert names["budgets"]["documents"] == 1 and body["total_chunks"] == names["budgets"]["chunks"] > 0


@pytest.mark.parametrize("method,path", [("post", "/embeddings/index/runs"), ("get", "/embeddings/index/stats")])
def test_endpoints_return_503_without_an_embedder(method: str, path: str) -> None:
    client = _client(None)
    kwargs = {"json": {"documents": _budgets(1)}} if method == "post" else {}
    assert getattr(client, method)(path, **kwargs).status_code == 503


def test_empty_batch_is_a_422() -> None:
    assert _client(None).post("/embeddings/index/runs", json={"documents": []}).status_code == 422


def test_a_finished_job_counts_the_skipped_documents_too() -> None:
    service = _service(FakeChunkStore(), InMemoryJobsRepository())
    client = _client(service)
    for _ in range(2):  # the second run skips both
        job_id = client.post("/embeddings/index/runs", json={"documents": _budgets(2)}).json()["job_id"]
        assert client.get(f"/embeddings/index/jobs/{job_id}").json()["documents_processed"] == 2
