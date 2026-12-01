"""Pure pieces of the RAGAS generation eval (no ragas import, no network, no database)."""

import importlib
import sys

import pytest

from app.schemas.rag_estimation import RagEstimate
from evals.generation.samples import (
    METRICS,
    average,
    build_row,
    format_table,
    load_queries,
    render_answer,
    render_results_md,
)


def _estimate(**overrides: object) -> RagEstimate:
    data: dict = {
        "summary": "Portal estimate.",
        "line_items": [
            {"component": "Auth", "hours": 120, "rationale": "Same as AUTH-001.", "grounded": True,
             "sources": [{"chunk_id": 1, "document_id": 1, "evidence": "AUTH-001 120 h"}]},
            {"component": "Loyalty", "hours": None, "rationale": "No analog.", "grounded": False, "sources": []},
        ],
        "total_hours": 120,
        "confidence": "medium",
        "assumptions": ["Single tenant"],
        "insufficient_context": False,
        "insufficient_reason": None,
    }
    data.update(overrides)
    return RagEstimate.model_validate(data)


def test_queries_are_q1_to_q5_with_ground_truth() -> None:
    queries = load_queries()
    assert [q["id"] for q in queries] == ["q1", "q2", "q3", "q4", "q5"]
    assert all(q["query"] and q["ground_truth"] for q in queries)


def test_render_answer_marks_ungrounded_lines_without_hours() -> None:
    text = render_answer(_estimate())
    assert "- Auth: 120 h. Same as AUTH-001." in text
    assert "- Loyalty: no historical data, no hours given." in text
    assert "Total: 120 hours" in text and "Assumptions: Single tenant" in text


def test_render_answer_for_insufficient_context() -> None:
    est = _estimate(line_items=[], total_hours=None, confidence="insufficient", insufficient_context=True,
                    insufficient_reason="nothing retrieved", assumptions=[])
    assert "Insufficient context: nothing retrieved" in render_answer(est)


def test_build_row_has_the_four_ragas_inputs() -> None:
    query = {"id": "q1", "query": "Q?", "ground_truth": "GT"}
    assert build_row(query, "A", ["c1", "c2"]) == {
        "id": "q1", "question": "Q?", "answer": "A", "contexts": ["c1", "c2"], "ground_truth": "GT"
    }


def test_average_skips_missing_scores() -> None:
    assert average([1.0, None, float("nan"), 0.5]) == 0.75
    assert average([None]) is None


def test_table_has_a_row_per_query_and_an_average() -> None:
    rows = [
        {"id": "q1", **dict.fromkeys(METRICS, 1.0)},
        {"id": "q2", **dict.fromkeys(METRICS, 0.5), "context_recall": None},
    ]
    lines = format_table(rows).splitlines()
    assert lines[0].startswith("| query | faithfulness | answer_relevancy | context_precision | context_recall |")
    assert lines[2] == "| q1 | 1.000 | 1.000 | 1.000 | 1.000 |"
    assert lines[3] == "| q2 | 0.500 | 0.500 | 0.500 | n/a |"
    assert lines[4] == "| **average** | 0.750 | 0.750 | 0.750 | 1.000 |"


def test_results_markdown_mentions_models_and_table() -> None:
    md = render_results_md([{"id": "q1", **dict.fromkeys(METRICS, 0.9)}], judge_model="j", embedding_model="e",
                           prompt_version="v2", k=8)
    assert "`j`" in md and "`e`" in md and "`v2`" in md and "| q1 | 0.900" in md


def test_importing_the_runner_does_not_import_ragas() -> None:
    sys.modules.pop("ragas", None)
    importlib.import_module("evals.generation.ragas_run")
    assert "ragas" not in sys.modules
