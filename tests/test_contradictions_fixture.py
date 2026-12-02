"""The contradictions fixture (session 11 live) is valid, ingestable and really produces a hours range."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.schemas import Budget, EmbeddedChunk
from app.embedding_pipeline.task_hours import HISTORICAL_TASK_CHUNK_TYPE, _consensus
from app.config import settings
from tests.fakes_vector_store import FakeChunkStore
from tests.test_task_hours import _estimator, _hit

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "s11" / "build_contradictions.py"
_spec = importlib.util.spec_from_file_location("build_contradictions", _SCRIPT)
assert _spec and _spec.loader
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SHARED_TASK = "Real-time notifications delivery service"


def _tasks() -> list[dict]:
    return [c for p in script.load_fixture() for c in p["components"] if c["name"] == SHARED_TASK]


def test_fixture_validates_as_budget_and_shares_one_task_name() -> None:
    corpus = script.load_fixture()
    assert len(corpus) == 2
    for project in corpus:
        # The recorded total is copied verbatim from the reference fixture and is not the sum of its components.
        assert Budget.model_validate(project).components
    assert sorted(t["estimated_hours"] for t in _tasks()) == [40, 90]


def test_the_pair_crosses_the_contradiction_threshold() -> None:
    _hours, _reliability, dispersion = _consensus([(t["estimated_hours"], 0.1) for t in _tasks()])
    assert dispersion > settings.synthesis_contradiction_threshold


def test_estimator_turns_the_pair_into_a_40_to_90_range() -> None:
    estimator, _ = _estimator([_hit(1, 40, 0.1), _hit(2, 90, 0.1)], synthesis_enabled=True)
    result = asyncio.run(estimator.estimate_one("Notifications", SHARED_TASK, None))
    assert result.hours_range is not None and (result.hours_range.low, result.hours_range.high) == (40, 90)


def test_ingest_uses_the_historical_task_chunk_type() -> None:
    builder = script._load_task_corpus_module()
    assert builder.CHUNK_TYPE == HISTORICAL_TASK_CHUNK_TYPE
    store = FakeChunkStore()

    def embed_many(chunks):  # noqa: ANN001, ANN202
        return [EmbeddedChunk(**c.model_dump(), embedding=[1.0, 0.0]) for c in chunks]

    created, skipped = asyncio.run(
        builder.ingest_corpus(script.load_fixture(), store, embed_many, JSONStructuralChunker())
    )
    assert (created, skipped) == (2, 0)
    assert {d.chunk_type for d in store.documents} == {HISTORICAL_TASK_CHUNK_TYPE}
    # Idempotent: a second run skips both.
    assert asyncio.run(builder.ingest_corpus(script.load_fixture(), store, embed_many, JSONStructuralChunker())) == (0, 2)
