"""The task-corpus generator output is valid, ingestable and deterministic (session 10 live)."""

import asyncio
import importlib.util
from pathlib import Path

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.schemas import Budget, EmbeddedChunk
from tests.fakes_vector_store import FakeChunkStore

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "s10" / "build_task_corpus.py"
_spec = importlib.util.spec_from_file_location("build_task_corpus", _SCRIPT)
assert _spec and _spec.loader
generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generator)


def test_generated_corpus_validates_as_budget() -> None:
    budgets = [Budget.model_validate(project) for project in generator.generate_corpus(count=6, seed=1)]

    assert len(budgets) == 6
    for budget in budgets:
        assert budget.components and all(c.module for c in budget.components)
        assert budget.total_estimated_hours == sum(c.estimated_hours for c in budget.components)


def test_generation_is_deterministic_for_a_seed() -> None:
    assert generator.generate_corpus(count=4, seed=7) == generator.generate_corpus(count=4, seed=7)


def test_budget_ids_are_unique_and_the_corpus_is_task_granular() -> None:
    corpus = generator.generate_corpus(count=12, seed=90)

    ids = [project["budget_id"] for project in corpus]
    assert len(ids) == len(set(ids))
    assert sum(len(project["components"]) for project in corpus) >= 120
    assert len({c["module"] for project in corpus for c in project["components"]}) >= 8


def test_default_corpus_is_large_and_diverse() -> None:
    budgets = [Budget.model_validate(project) for project in generator.generate_corpus()]

    assert len(budgets) == 60
    assert sum(len(b.components) for b in budgets) >= 800
    assert {b.client_metadata.sector for b in budgets} == {
        "finance", "ecommerce", "healthcare", "industrial", "logistics", "education", "media", "government",
    }
    assert len({c.module for b in budgets for c in b.components}) >= 20


def test_committed_corpus_matches_the_default_generation() -> None:
    import json

    committed = json.loads((Path(generator.OUT_PATH)).read_text(encoding="utf-8"))

    assert committed == generator.generate_corpus()


def test_chunks_carry_the_module_and_ingest_is_idempotent_with_historical_task_type() -> None:
    corpus = generator.generate_corpus(count=2, seed=3)
    chunker = JSONStructuralChunker()

    def embed_many(chunks):  # noqa: ANN001, ANN202
        return [EmbeddedChunk(**chunk.model_dump(), embedding=[0.0, 1.0]) for chunk in chunks]

    store = FakeChunkStore()
    first = asyncio.run(generator.ingest_corpus(corpus, store, embed_many, chunker))
    second = asyncio.run(generator.ingest_corpus(corpus, store, embed_many, chunker))

    assert first == (2, 0) and second == (0, 2)
    assert {d.chunk_type for d in store.documents} == {"historical_task"}
    chunk = store.documents[0].chunks[0]
    assert chunk.text.count("Module: ") == 1 and chunk.metadata["module"] and "estimated_hours" in chunk.metadata
