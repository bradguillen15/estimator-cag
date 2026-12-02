"""Synthesis of task-hour neighbours that disagree (session 11 live).

The task-hours consensus (``task_hours._consensus``) averages the nearest historical tasks into one number. That is
right when the neighbours agree and misleading when they do not: 40h and 90h average to a confident-looking 65h that
hides a 2x disagreement. When the dispersion (coefficient of variation) crosses the contradiction threshold, this
module makes the disagreement first-class: an ``HourRange`` (min..max of the neighbours) with a templated reason.
Deterministic and free (the LLM-phrased reason of the reference session is deliberately not ported). The point
``estimated_hours`` is untouched; the range travels alongside it. Pure: no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.embedding_pipeline.schemas import HourRange, TaskNeighbor


def is_contradiction(dispersion: float | None, threshold: float) -> bool:
    return dispersion is not None and dispersion > threshold


def synthesize_range(neighbors: Sequence[TaskNeighbor], dispersion: float | None, *, threshold: float) -> HourRange | None:
    """An ``HourRange`` when the neighbours contradict beyond ``threshold``, else ``None``."""
    if not neighbors or not is_contradiction(dispersion, threshold):
        return None
    hours = sorted(neighbor.estimated_hours for neighbor in neighbors)
    low, high = hours[0], hours[-1]
    return HourRange(
        low=low,
        high=high,
        reason=(
            f"Historical sources disagree ({low}h vs {high}h across {len(neighbors)} analogs); "
            "the estimate depends on scope that is not pinned down yet."
        ),
    )
