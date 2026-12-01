"""Temporal decay: down-weight stale finalists (session 10 live).

An embedding encodes what a chunk SAYS, not when it was written or whether it is still true. Temporal decay is the
SOFT counterpart of a hard date filter: it multiplies relevance by an exponential decay, so recency breaks ties
without silencing history.

``weight = 0.5 ** (age_days / half_life_days)``: a chunk exactly one half-life old keeps half its score.

It is applied LAST, on the finalists, AFTER reranking: the cross-encoder decides relevance, decay only adjusts the
final order. Applying it earlier would distort the candidate set the reranker sees.

Precondition: base scores must be NON-NEGATIVE. Decay is a 0..1 multiplier, so a negative base would move UP toward
zero and invert the order. Reranker logits are unbounded, so the caller maps them through a sigmoid first (see
:func:`sigmoid`).

Pure and synchronous. The reference date is injected so tests stay deterministic.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Protocol, TypeVar


class _Dated(Protocol):
    document_date: date | None


T = TypeVar("T", bound=_Dated)


def sigmoid(logit: float) -> float:
    """Map an unbounded score (e.g. a cross-encoder logit) to ``(0, 1)``, preserving order."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


def decay_weight(age_days: float, half_life_days: float) -> float:
    """Exponential decay multiplier in ``(0, 1]``.

    A non-positive ``half_life_days`` disables decay (1.0); a future or zero age is not penalised (1.0).
    """
    if half_life_days <= 0 or age_days <= 0:
        return 1.0
    return 0.5 ** (age_days / half_life_days)


def apply_temporal_decay(
    scored_items: list[tuple[T, float]],
    *,
    half_life_days: float,
    reference_date: date,
) -> list[tuple[T, float]]:
    """Re-weight ``(item, base_score)`` finalists by recency and re-sort best first.

    Items without a ``document_date`` keep weight 1.0. Returns ``(item, decayed_score)`` pairs.
    """
    weighted: list[tuple[T, float]] = []
    for item, base in scored_items:
        if item.document_date is not None:
            weight = decay_weight((reference_date - item.document_date).days, half_life_days)
        else:
            weight = 1.0
        weighted.append((item, base * weight))
    weighted.sort(key=lambda pair: pair[1], reverse=True)
    return weighted
