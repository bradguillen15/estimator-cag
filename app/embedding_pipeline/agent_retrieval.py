"""Historical-task search for the session 12 agent's ``search_historical_tasks`` tool.

Wraps the same primitives as the deterministic per-task path (embed, k-NN over ``chunk_type='historical_task'``,
distance threshold, recorded hours required) but takes a free-text query the agent writes, so it can reformulate the
search where the fixed per-task query found nothing. The agent only holds the structural ``TaskSearch`` Protocol
(``app/services/agent/tools.py``); this class is injected by DI.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import SearchHit
from app.embedding_pipeline.store import ChunkStore
from app.embedding_pipeline.task_hours import HISTORICAL_TASK_CHUNK_TYPE, _usable


@dataclass
class HistoricalTaskSearcher:
    """Closest historical tasks (vector only) under the distance threshold that record their hours."""

    embedder: OpenAIEmbedder
    store: ChunkStore
    top_k: int = 5
    distance_threshold: float = 0.6

    async def search(self, query: str) -> list[SearchHit]:
        vector = await asyncio.to_thread(self.embedder.embed_one, query)
        hits = await self.store.search(vector, self.top_k, chunk_types=[HISTORICAL_TASK_CHUNK_TYPE])
        return _usable(hits, self.distance_threshold)
