"""Offline demo of session 11 citation verification: plants a dangling citation and prints the report.

No LLM, no database, no network. The "retrieved" context has chunks 101-103; the estimate cites those, except one line
that cites chunk 999 (an id the model never saw), plus one line the model declared unsupported.

    uv run python scripts/s11/demo_dangling_citation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.schemas.rag_estimation import RagEstimate  # noqa: E402
from app.services.rag.citations import verify_citations  # noqa: E402

RETRIEVED_CHUNK_IDS = [101, 102, 103]


def _cite(chunk_id: int, quote: str) -> dict:
    return {"chunk_id": chunk_id, "document_id": 1, "evidence": quote}


def build_estimate() -> RagEstimate:
    return RagEstimate.model_validate(
        {
            "summary": "Demo estimate with one planted dangling citation.",
            "line_items": [
                {"component": "OAuth 2.0 backend", "hours": 120, "rationale": "Same scope as AUTH-001.",
                 "grounded": True, "sources": [_cite(101, "AUTH-001 OAuth 2.0 authentication backend - 120 h")]},
                {"component": "PSD2 connectors", "hours": 160, "rationale": "Cited a chunk that was never retrieved.",
                 "grounded": True, "sources": [_cite(102, "PSD2-002 PSD2 open banking connectors - 160 h"),
                                               _cite(999, "PSD2-002 ... 160 h")]},
                {"component": "Loyalty program", "hours": None, "rationale": "No historical analog in the sources.",
                 "grounded": False, "sources": []},
            ],
            "total_hours": 280,
            "confidence": "medium",
            "assumptions": [],
            "insufficient_context": False,
            "insufficient_reason": None,
        }
    )


def main() -> None:
    report = verify_citations(build_estimate(), RETRIEVED_CHUNK_IDS)
    print(f"retrieved chunk ids: {RETRIEVED_CHUNK_IDS}")
    print(report.model_dump_json(indent=2))
    for item in report.dangling_citations:
        print(f"DANGLING: line {item.line_index} ({item.component!r}) cites chunk ids {item.chunk_ids} not in the context")


if __name__ == "__main__":
    main()
