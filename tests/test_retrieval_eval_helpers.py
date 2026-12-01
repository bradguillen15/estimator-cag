"""Pure helpers of the retrieval measurement script (the runner itself needs live services)."""

import json
from pathlib import Path

import pytest

from app.embedding_pipeline.schemas import Collection
from evals.retrieval.run import (
    CONFIGS,
    chunks_per_budget,
    load_golden,
    max_achievable,
    percentile,
    precision_at,
    relevant_ids,
    source_id_of,
)

ROOT = Path(__file__).resolve().parents[1]


def _corpus_ids() -> set[str]:
    ids = set(chunks_per_budget())
    ids |= {t["transcript_id"] for t in json.loads((ROOT / "data/transcripts_sample.json").read_text("utf-8"))}
    ids |= {d["doc_id"] for d in json.loads((ROOT / "data/technical_docs_sample.json").read_text("utf-8"))}
    return ids


def test_golden_set_labels_exist_in_the_corpus() -> None:
    corpus = _corpus_ids()
    golden = load_golden()

    assert len({entry["id"] for entry in golden}) == len(golden)
    for entry in golden:
        assert entry["query"] and relevant_ids(entry)
        assert relevant_ids(entry) <= corpus


def test_relevant_ids_prefers_source_ids_and_falls_back_to_budget_ids() -> None:
    assert relevant_ids({"relevant_source_ids": ["TR-1"], "relevant_budget_ids": ["B"]}) == {"TR-1"}
    assert relevant_ids({"relevant_budget_ids": ["B"]}) == {"B"}
    assert relevant_ids({}) == set()


def test_source_id_of_reads_the_collection_specific_key() -> None:
    assert source_id_of(Collection.BUDGETS, {"budget_id": "BUD-1"}) == "BUD-1"
    assert source_id_of(Collection.TRANSCRIPTS, {"transcript_id": "TR-1"}) == "TR-1"
    assert source_id_of(Collection.TECHNICAL_DOCS, {"doc_id": "DOC-1"}) == "DOC-1"
    assert source_id_of(Collection.BUDGETS, {}) == ""


def test_named_configs_are_a_to_h_with_the_expected_stage_toggles() -> None:
    by_id = {config.id: config for config in CONFIGS}

    assert list(by_id) == list("ABCDEFGH")
    assert by_id["A"].stages.mode == "vector" and not by_id["A"].stages.rerank
    assert by_id["D"].stages.mode == "hybrid" and by_id["D"].stages.rerank
    assert by_id["E"].stages.temporal_decay_enabled and by_id["E"].explicit == [Collection.BUDGETS]
    assert by_id["F"].stages.routing_enabled and by_id["F"].explicit is None
    assert by_id["G"].stages.query_transform_enabled and not by_id["G"].stages.routing_enabled
    full = by_id["H"].stages
    assert full.routing_enabled and full.query_transform_enabled and full.temporal_decay_enabled
    assert all(config.stages.top_k == 5 for config in CONFIGS)


def test_precision_chunk_and_budget_level() -> None:
    chunk_p, budget_p = precision_at(["A", "A", "B", "C", "A"], {"A", "B"}, top=5)

    assert chunk_p == pytest.approx(4 / 5)
    assert budget_p == pytest.approx(2 / 3)
    assert precision_at([], {"A"}, top=5) == (0.0, 0.0)


def test_max_achievable_is_capped_by_relevant_chunks_and_top() -> None:
    assert max_achievable({"A", "B"}, {"A": 2, "B": 1}, top=5) == pytest.approx(3 / 5)
    assert max_achievable({"A"}, {"A": 9}, top=5) == 1.0
    assert max_achievable({"A", "TR-1"}, {"A": 2}, top=5) is None


def test_percentile() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0, 100.0], 95) == 100.0
    assert percentile([5.0], 95) == 5.0


def test_ground_truth_is_derived_from_recorded_budget_hours() -> None:
    """q1-q5 carry a generation ground truth built only from the relevant budgets' recorded hours (session 11)."""
    budgets = {b["budget_id"]: b for b in json.loads((ROOT / "data/budgets_sample.json").read_text("utf-8"))}
    with_truth = [e for e in load_golden() if "ground_truth" in e]
    assert [e["id"] for e in with_truth] == ["q1", "q2", "q3", "q4", "q5"]
    for entry in with_truth:
        for budget_id in entry["relevant_budget_ids"]:
            budget = budgets[budget_id]
            assert budget_id in entry["ground_truth"]
            assert f"{budget['total_estimated_hours']}h in total" in entry["ground_truth"]
            for component in budget["components"]:
                assert f"{component['component_id']} {component['name']} {component['estimated_hours']}h" in entry["ground_truth"]
