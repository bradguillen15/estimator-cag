"""Round-robin merge: coverage over consensus (the decomposition fusion). Pure logic, no I/O."""

from app.embedding_pipeline.fusion import round_robin_merge


def test_interleaves_lists_position_by_position() -> None:
    assert round_robin_merge([[1, 2, 3], [4, 5, 6]]) == [1, 4, 2, 5, 3, 6]


def test_dedupes_keeping_first_occurrence() -> None:
    assert round_robin_merge([[1, 2], [1, 3]]) == [1, 2, 3]


def test_uneven_lists_drain_the_longer_one() -> None:
    assert round_robin_merge([[1], [2, 3, 4]]) == [1, 2, 3, 4]


def test_coverage_beats_consensus() -> None:
    assert round_robin_merge([[10, 11, 12, 13], [99]])[:2] == [10, 99]


def test_composite_key_avoids_cross_collection_id_collisions() -> None:
    merged = round_robin_merge([[("budget", 1), ("budget", 2)], [("transcript", 1)]], key=lambda pair: pair)
    assert ("budget", 1) in merged and ("transcript", 1) in merged
    assert len(merged) == 3


def test_falsy_items_are_kept() -> None:
    assert round_robin_merge([[0, 1], [2]]) == [0, 2, 1]


def test_empty_input() -> None:
    assert round_robin_merge([]) == []
    assert round_robin_merge([[], []]) == []
