"""Per-task hours estimation by vector search (session 10 live).

Derives the hours of each task from the historical task corpus (``chunk_type='historical_task'``, built by
``scripts/s10/build_task_corpus.py``):

1. compose a search text from the task (module + name + description),
2. embed it and run a k-NN over the historical tasks (cosine, filtered by ``chunk_type``),
3. keep the neighbours under the distance threshold and combine their recorded ``estimated_hours`` into one number by
   a DISTANCE-WEIGHTED CONSENSUS, with a reliability score that blends how close the neighbours are with how much
   they agree.

A task with no neighbour under the threshold gets NO hours (``has_match=False``): the caller flags it and a human
supplies the number. Vector search only (no hybrid / rerank): the threshold needs a cosine distance, which lexical
hits do not have. The consensus is a pure function.
"""

from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass

import structlog

from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import (
    SearchHit,
    TaskHoursEstimate,
    TaskHoursModuleInput,
    TaskHoursResult,
    TaskNeighbor,
)
from app.embedding_pipeline.store import ChunkStore
from app.embedding_pipeline.synthesis import synthesize_range

log = structlog.get_logger()

HISTORICAL_TASK_CHUNK_TYPE = "historical_task"
# Floor on the inverse-distance weight so an exact match (distance ~ 0) does not blow up to an infinite weight and
# silence every other neighbour.
_WEIGHT_EPS = 1e-3


def compose_task_search_text(module: str, name: str, description: str | None) -> str:
    """The embeddable query text of one task, shaped like the historical-task chunk text (module + name + detail)."""
    parts = []
    if module:
        parts.append(f"Module: {module}")
    parts.append(f"Task: {name}")
    if description:
        parts.append(description)
    return "\n".join(parts)


def _consensus(neighbors: list[tuple[int, float]]) -> tuple[int, float, float]:
    """Distance-weighted consensus over ``(hours, distance)`` neighbours -> ``(hours, reliability, dispersion)``.

    * ``hours``: inverse-distance weighted mean of the neighbour hours, rounded.
    * ``reliability``: ``weighted_similarity * (1 - min(dispersion, 1))`` in ``[0, 1]``: high only when the
      neighbours are both CLOSE and in AGREEMENT.
    * ``dispersion``: coefficient of variation of the neighbour hours (std / mean).

    Precondition: ``neighbors`` is non-empty (the caller handles the no-match case first).
    """
    weights = [1.0 / (_WEIGHT_EPS + dist) for _hours, dist in neighbors]
    total_w = sum(weights)
    hours_values = [hours for hours, _dist in neighbors]

    weighted_hours = sum(w * h for w, (h, _d) in zip(weights, neighbors, strict=True)) / total_w
    # Weighted mean of per-neighbour similarity (1 - cosine distance, floored at 0).
    weighted_similarity = (
        sum(w * max(0.0, 1.0 - dist) for w, (_h, dist) in zip(weights, neighbors, strict=True)) / total_w
    )

    mean_hours = statistics.fmean(hours_values)
    dispersion = statistics.pstdev(hours_values) / mean_hours if len(hours_values) > 1 and mean_hours > 0 else 0.0

    reliability = max(0.0, min(1.0, weighted_similarity * (1.0 - min(dispersion, 1.0))))
    return round(weighted_hours), round(reliability, 3), round(dispersion, 3)


# Public name of the consensus primitive: the session 12 agent injects it as its ``derive_task_hours`` arithmetic, so the
# agent decides the search and the numbers stay the same deterministic ones as the per-task path.
distance_weighted_consensus = _consensus


def _usable(hits: list[SearchHit], distance_threshold: float) -> list[SearchHit]:
    """Hits close enough and carrying recorded hours."""
    return [
        hit
        for hit in hits
        if hit.distance is not None
        and hit.distance <= distance_threshold
        and hit.metadata.get("estimated_hours") is not None
    ]


@dataclass
class TaskHoursEstimator:
    """Estimates task hours with its collaborators bound; ``top_k`` and ``distance_threshold`` come from settings."""

    embedder: OpenAIEmbedder
    store: ChunkStore
    top_k: int = 5
    distance_threshold: float = 0.45
    synthesis_enabled: bool = False
    contradiction_threshold: float = 0.35

    async def estimate_one(self, module: str, name: str, description: str | None) -> TaskHoursEstimate:
        text = compose_task_search_text(module, name, description)
        vector = await asyncio.to_thread(self.embedder.embed_one, text)
        hits = await self.store.search(vector, self.top_k, chunk_types=[HISTORICAL_TASK_CHUNK_TYPE])
        usable = _usable(hits, self.distance_threshold)
        if not usable:
            return TaskHoursEstimate(module=module, task=name, has_match=False)

        neighbors = [
            TaskNeighbor(
                source_id=hit.chunk_id,
                budget_id=hit.metadata.get("budget_id"),
                estimated_hours=int(hit.metadata["estimated_hours"]),
                distance=float(hit.distance),  # type: ignore[arg-type]  # filtered non-None by _usable
            )
            for hit in usable
        ]
        hours, reliability, dispersion = _consensus([(n.estimated_hours, n.distance) for n in neighbors])
        return TaskHoursEstimate(
            module=module,
            task=name,
            estimated_hours=hours,
            reliability=reliability,
            has_match=True,
            dispersion=dispersion,
            neighbors=neighbors,
            hours_range=(
                synthesize_range(neighbors, dispersion, threshold=self.contradiction_threshold)
                if self.synthesis_enabled
                else None
            ),
        )

    async def estimate_all(self, modules: list[TaskHoursModuleInput]) -> TaskHoursResult:
        """Every task across all modules, one k-NN each fanned out concurrently; submission order is preserved."""
        estimates = await asyncio.gather(
            *(self.estimate_one(module.name, task.name, task.description) for module in modules for task in module.tasks)
        )
        matched = sum(1 for estimate in estimates if estimate.has_match)
        log.info(
            "task_hours_done",
            tasks=len(estimates),
            matched=matched,
            flagged=len(estimates) - matched,
            top_k=self.top_k,
            distance_threshold=self.distance_threshold,
        )
        return TaskHoursResult(tasks=list(estimates))
