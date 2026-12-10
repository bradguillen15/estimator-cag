"""The write target of the persistence agent: a Protocol plus the in-process implementation.

Kept apart from ``sandbox.py`` so ``deps.py`` can type the injected store without importing the privilege layer (which imports
``deps``). A database-backed store would be a new class behind the same Protocol; there is no migration in this session.

``save`` is write-once and idempotent per ``estimation_id``: the same estimate again is a no-op success (a resumed or retried
node cannot write twice), a DIFFERENT estimate for an already saved run is refused with ``{"ok": False, "error": "conflict"}``.
"""

import asyncio
import hashlib
import json
from typing import Any, Protocol


def _digest(estimate: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(estimate, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class EstimateStore(Protocol):
    """Where an approved estimate goes. ``save`` never raises for a business refusal: it answers ``{"ok": False, "error": ...}``."""

    async def save(self, estimation_id: str, estimate: dict[str, Any]) -> dict[str, Any]: ...

    async def get(self, estimation_id: str) -> dict[str, Any] | None: ...


class InMemoryEstimateStore:
    """In-process ``EstimateStore``: write-once per ``estimation_id`` and idempotent on an identical replay."""

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}
        self._digests: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def save(self, estimation_id: str, estimate: dict[str, Any]) -> dict[str, Any]:
        digest = _digest(estimate)
        async with self._lock:
            known = self._digests.get(estimation_id)
            if known is None:
                self._rows[estimation_id] = dict(estimate)
                self._digests[estimation_id] = digest
                return {"ok": True, "created": True, "estimation_id": estimation_id, "summary": "estimate stored"}
            if known == digest:
                return {"ok": True, "created": False, "estimation_id": estimation_id, "summary": "already stored (identical); no-op"}
            return {
                "ok": False,
                "error": "conflict",
                "estimation_id": estimation_id,
                "summary": "a different estimate is already stored for this run; saves are write-once",
            }

    async def get(self, estimation_id: str) -> dict[str, Any] | None:
        row = self._rows.get(estimation_id)
        return dict(row) if row is not None else None

    def __len__(self) -> int:
        return len(self._rows)
