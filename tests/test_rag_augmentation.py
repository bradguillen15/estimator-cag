"""Context augmentation (session 11 live): extractive compression, edge-loaded reorder and the estimator wiring."""

import asyncio

from app.embedding_pipeline.schemas import SearchHit
from app.services.rag.augmentation import augment_hits, compress_hit, extract_key_points, reorder_edge_loaded
from tests.test_rag_estimation import DESCRIPTION, FakeRetriever, FakeStructured, _service


def _hit(chunk_id: int, content: str = "x") -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id, document_id=chunk_id + 100, chunk_type="budget_component", content=content,
        metadata={"budget_id": f"B-{chunk_id}"},
    )


def test_extract_keeps_name_figure_and_id_lines_only() -> None:
    text = "Some prose about the client.\nComponent: Booking\nEstimated hours: 40\nNOTE::urgent\nMore filler"
    assert extract_key_points(text) == "Component: Booking\nEstimated hours: 40\nNOTE::urgent"


def test_extract_never_empties_a_chunk() -> None:
    assert extract_key_points("\n  first line\nsecond line\n") == "first line"
    assert extract_key_points("") == ""


def test_compress_preserves_ids_and_does_not_mutate() -> None:
    hit = _hit(1, "filler\nEstimated hours: 12")
    out = compress_hit(hit)
    assert out.content == "Estimated hours: 12"
    assert (out.chunk_id, out.document_id, out.metadata) == (hit.chunk_id, hit.document_id, hit.metadata)
    assert hit.content == "filler\nEstimated hours: 12"


def test_reorder_puts_best_at_both_ends() -> None:
    ids = [h.chunk_id for h in reorder_edge_loaded([_hit(i) for i in range(1, 6)])]
    assert ids == [1, 3, 5, 4, 2]
    assert [h.chunk_id for h in reorder_edge_loaded([_hit(1), _hit(2)])] == [1, 2]
    assert reorder_edge_loaded([]) == []


def test_augment_flags_are_independent() -> None:
    hits = [_hit(i, f"filler\nhours {i}") for i in (1, 2, 3)]
    assert [h.content for h in augment_hits(hits, compress=False, reorder=False)] == [h.content for h in hits]
    assert [h.chunk_id for h in augment_hits(hits, compress=True, reorder=False)] == [1, 2, 3]
    assert [h.content for h in augment_hits(hits, compress=True, reorder=False)] == ["hours 1", "hours 2", "hours 3"]
    assert [h.chunk_id for h in augment_hits(hits, compress=False, reorder=True)] == [1, 3, 2]


def test_estimator_applies_augmentation_and_keeps_citations_valid() -> None:
    hits = [_hit(7, "filler\nEstimated hours: 40"), _hit(9, "filler\nEstimated hours: 40"), _hit(11, "more")]
    provider = FakeStructured()
    result = asyncio.run(
        _service(FakeRetriever(hits), provider, augmentation_enabled=True).estimate(DESCRIPTION)
    )
    assert result.retrieved_chunk_ids == [7, 11, 9]
    assert "filler" not in provider.calls[0]["user"]
    assert result.citation_report.dangling == 0


def test_estimator_leaves_context_untouched_when_disabled() -> None:
    hits = [_hit(7, "filler\nEstimated hours: 40"), _hit(9, "x"), _hit(11, "y")]
    provider = FakeStructured()
    result = asyncio.run(_service(FakeRetriever(hits), provider).estimate(DESCRIPTION))
    assert result.retrieved_chunk_ids == [7, 9, 11]
    assert "filler" in provider.calls[0]["user"]
