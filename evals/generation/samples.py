"""Pure pieces of the RAGAS generation eval (session 11): query loading, answer rendering, rows, tables.

No ragas, no network, no database: everything here is covered by offline tests. ``ragas_run.py`` wires it to the real
generator and to RAGAS.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from app.schemas.rag_estimation import RagEstimate

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "retrieval" / "golden_set.json"
QUERY_IDS = ("q1", "q2", "q3", "q4", "q5")
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def load_queries(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    """The golden queries that have a generation ground truth (q1-q5), in file order."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    queries = [entry for entry in entries if entry["id"] in QUERY_IDS and entry.get("ground_truth")]
    if [q["id"] for q in queries] != list(QUERY_IDS):
        raise ValueError(f"golden set must provide ground_truth for {', '.join(QUERY_IDS)}")
    return queries


def _hours(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g}"


def render_answer(estimate: RagEstimate) -> str:
    """The estimate as plain text: the ``answer`` RAGAS judges against the contexts and the question."""
    if estimate.insufficient_context:
        return f"{estimate.summary} Insufficient context: {estimate.insufficient_reason or 'not specified'}."
    lines = [estimate.summary, f"Total: {_hours(estimate.total_hours)} hours. Confidence: {estimate.confidence}."]
    for item in estimate.line_items:
        if item.grounded:
            lines.append(f"- {item.component}: {_hours(item.hours)} h. {item.rationale}")
        else:
            lines.append(f"- {item.component}: no historical data, no hours given. {item.rationale}")
    if estimate.assumptions:
        lines.append("Assumptions: " + "; ".join(estimate.assumptions))
    return "\n".join(lines)


def build_row(query: Mapping[str, Any], answer: str, contexts: Sequence[str]) -> dict[str, Any]:
    """One RAGAS sample: question, answer, contexts (retrieved chunk texts) and ground_truth."""
    return {
        "id": query["id"],
        "question": query["query"],
        "answer": answer,
        "contexts": list(contexts),
        "ground_truth": query["ground_truth"],
    }


def average(scores: Sequence[float | None]) -> float | None:
    """Mean of the usable scores (None and NaN are skipped); None when there is none."""
    usable = [s for s in scores if s is not None and not math.isnan(s)]
    return sum(usable) / len(usable) if usable else None


def _cell(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.3f}"


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Markdown table: one row per query (``id`` + the four metrics) and an average row."""
    header = "| query | " + " | ".join(METRICS) + " |"
    separator = "|" + "---|" * (len(METRICS) + 1)
    body = [f"| {row['id']} | " + " | ".join(_cell(row.get(m)) for m in METRICS) + " |" for row in rows]
    averages = [_cell(average([row.get(m) for row in rows])) for m in METRICS]
    body.append("| **average** | " + " | ".join(averages) + " |")
    return "\n".join([header, separator, *body])


def render_results_md(
    rows: Sequence[Mapping[str, Any]], *, judge_model: str, embedding_model: str, prompt_version: str, k: int
) -> str:
    """The RESULTS.md document written after a real run."""
    return (
        "# RAGAS generation results\n\n"
        "Written by `uv run python -m evals.generation.ragas_run` (overwritten on each run). See `REPORT.md` for the method.\n\n"
        f"- Judge chat model: `{judge_model}`; embeddings: `{embedding_model}`\n"
        f"- RAG prompt version: `{prompt_version}`; chunks in context (k): {k}\n"
        f"- Queries: {', '.join(str(row['id']) for row in rows)}\n\n"
        f"{format_table(rows)}\n\n"
        "`n/a` means RAGAS could not score that metric for that query (error or no usable output); it is excluded from the average.\n"
    )
