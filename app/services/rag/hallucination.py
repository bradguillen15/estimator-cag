"""Semantic hallucination gate over a grounded RAG estimate (session 11 live).

``verify_citations`` proves referential integrity (every cited chunk id was retrieved). A line can still cite a real
``<source>`` and invent the number. This module adds the semantic layer:

* ``numeric_anchor``: deterministic. The sum of the hours the cited chunks record (metadata ``estimated_hours`` or an
  ``Estimated hours: N`` / ``N h`` figure parsed from the text). No LLM, no cost.
* ``judge_estimate``: ONE batched strict-judge call (``complete_structured``) over every grounded line. Any failure
  degrades to an empty verdict map, so the gate falls back to the anchor alone (logged).
* ``gate_line``: pure combiner of anchor and verdict into ``grounded`` / ``degraded`` / ``insufficient``.
* ``gate_estimate``: the conductor, returning a ``HallucinationReport``.

The rule is asymmetric on purpose: a line may estimate LESS than its sources (one slice of a larger component), but one
that claims substantially MORE than the evidence it cites, or that the judge cannot tie to that evidence, is graded
``degraded``. Knows nothing about HTTP.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence

import structlog

from app.embedding_pipeline.schemas import SearchHit
from app.schemas.rag_estimation import (
    HallucinationReport,
    JudgePanel,
    LineGate,
    LineVerdict,
    RagEstimate,
    RagEstimateLine,
)
from app.services.llm.base import StructuredLLMProvider

log = structlog.get_logger()

_LABELLED_HOURS_RE = re.compile(r"estimated hours:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_UNIT_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:h|hrs|hours)\b", re.IGNORECASE)


def chunk_hours(hit: SearchHit) -> float | None:
    """Hours a chunk records: metadata first, then the text."""
    value = hit.metadata.get("estimated_hours")
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    for pattern in (_LABELLED_HOURS_RE, _UNIT_HOURS_RE):
        matches = pattern.findall(hit.content or "")
        if matches:
            return float(matches[-1])
    return None


def numeric_anchor(line: RagEstimateLine, hits_by_id: Mapping[int, SearchHit]) -> float | None:
    """Sum of the recorded hours of the chunks the line cites (its ceiling); null when none carries hours."""
    hours = [
        h
        for chunk_id in {source.chunk_id for source in line.sources}  # a chunk quoted twice still counts once
        if (hit := hits_by_id.get(chunk_id)) is not None and (h := chunk_hours(hit)) is not None
    ]
    return sum(hours) if hours else None


def gate_line(
    index: int,
    line: RagEstimateLine,
    anchor: float | None,
    verdict: LineVerdict | None,
    *,
    tolerance: float,
    missing: Sequence[int] = (),
) -> LineGate:
    """Pure: combine the anchor and the judge verdict (``None`` when the judge did not run) for one line."""
    if not line.grounded:
        return LineGate(line_index=index, component=line.component, status="insufficient")

    deviation: float | None = None
    numeric_fail = False
    if anchor and anchor > 0 and line.hours is not None:
        deviation = abs(line.hours - anchor) / anchor
        # Only an over-estimate beyond the tolerance is a hallucination signal.
        numeric_fail = (line.hours - anchor) / anchor > tolerance
    judge_fail = verdict is not None and not verdict.entailed

    if not (numeric_fail or judge_fail or missing):
        return LineGate(line_index=index, component=line.component, status="grounded", numeric_deviation=deviation)
    reasons: list[str] = []
    if missing:
        reasons.append(f"cites sources that were not retrieved: {list(missing)}")
    if numeric_fail:
        reasons.append(f"claims {line.hours}h but the cited evidence records {anchor:g}h")
    if judge_fail and verdict is not None and verdict.reason:
        reasons.append(verdict.reason)
    return LineGate(
        line_index=index, component=line.component, status="degraded", numeric_deviation=deviation,
        reason="; ".join(reasons),
    )


_JUDGE_SYSTEM = (
    "You are a strict estimation auditor. For each estimate line you are given the claimed effort in hours and the "
    "VERBATIM evidence it cites from a historical budget. Decide, for each line, whether that evidence genuinely "
    "supports the claimed effort and scope.\n"
    "- entailed=true only when the cited evidence names the same work and its hours are consistent with the claim "
    "(a line may be a fraction of a larger component; that is fine).\n"
    "- entailed=false when the number is not supported by the evidence, e.g. the line claims far MORE than the source "
    "records, or the evidence is about different work. Default to false when in doubt.\n"
    "Return one verdict per line, echoing its line_index and component exactly so verdicts can be matched."
)


def _judge_user_message(grounded: Sequence[tuple[int, RagEstimateLine]]) -> str:
    blocks = []
    for index, line in grounded:
        evidence = " | ".join(f'"{source.evidence}"' for source in line.sources)
        blocks.append(
            f"<line>\nline_index: {index}\ncomponent: {line.component}\nclaimed_hours: {line.hours}\n"
            f"cited_evidence: {evidence}\n</line>"
        )
    return "Audit each of the following estimate lines. Return one verdict per line.\n\n" + "\n".join(blocks)


async def judge_estimate(
    estimate: RagEstimate, *, provider: StructuredLLMProvider, model: str
) -> dict[int, LineVerdict] | None:
    """One batched judge call over the grounded lines: ``{line_index: verdict}``.

    ``None`` when the judge failed (the gate then relies on the anchor alone); empty when there is nothing to judge.
    """
    grounded = [(i, line) for i, line in enumerate(estimate.line_items) if line.grounded and line.sources]
    if not grounded:
        return {}
    try:
        panel = await asyncio.to_thread(
            provider.complete_structured, _JUDGE_SYSTEM, _judge_user_message(grounded), JudgePanel, model
        )
    except Exception as exc:  # noqa: BLE001 — a judge failure must not sink the gate.
        log.warning("hallucination_judge_failed", error_type=type(exc).__name__, error=str(exc)[:200])
        return None
    return {verdict.line_index: verdict for verdict in panel.verdicts}


async def gate_estimate(
    estimate: RagEstimate,
    hits: Sequence[SearchHit],
    *,
    provider: StructuredLLMProvider,
    judge_model: str,
    tolerance: float,
    use_judge: bool = True,
) -> HallucinationReport:
    """Grades every line grounded / degraded / insufficient; ``use_judge=False`` is the free anchor-only path."""
    hits_by_id = {hit.chunk_id: hit for hit in hits}
    verdicts = await judge_estimate(estimate, provider=provider, model=judge_model) if use_judge else None
    gates = [
        gate_line(
            i,
            line,
            numeric_anchor(line, hits_by_id),
            (verdicts or {}).get(i),
            tolerance=tolerance,
            missing=sorted({source.chunk_id for source in line.sources} - hits_by_id.keys()),
        )
        for i, line in enumerate(estimate.line_items)
    ]
    return HallucinationReport(
        total_lines=len(gates),
        grounded_lines=sum(g.status == "grounded" for g in gates),
        degraded_lines=sum(g.status == "degraded" for g in gates),
        insufficient_lines=sum(g.status == "insufficient" for g in gates),
        judge_used=verdicts is not None,
        lines=gates,
    )
