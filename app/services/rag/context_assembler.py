"""Turns retrieved hits into the ``<source>`` block of the RAG prompt.

Every chunk is wrapped in its own element carrying the ``chunk_id`` and ``document_id`` the model must cite, so the
sources stay distinguishable and a later step can verify citations against ``chunk_ids`` (the exact set given to the
model). Pure: no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.embedding_pipeline.schemas import SearchHit
from app.schemas.rag_estimation import ContextChunkRef

_SOURCE_TAG_RE = re.compile(r"<(/?)\s*source\b", re.IGNORECASE)
_ATTR_UNSAFE_RE = re.compile(r'["<>\n\r]')


@dataclass(frozen=True)
class AssembledContext:
    block: str
    chunk_ids: tuple[int, ...]
    refs: tuple[ContextChunkRef, ...]


def _budget_id(hit: SearchHit) -> str | None:
    value = hit.metadata.get("budget_id")
    return _ATTR_UNSAFE_RE.sub("", str(value)) if value else None


def _wrap(hit: SearchHit) -> str:
    attrs = [f'chunk_id="{hit.chunk_id}"', f'document_id="{hit.document_id}"']
    budget_id = _budget_id(hit)
    if budget_id:
        attrs.append(f'budget_id="{budget_id}"')
    attrs.append(f'chunk_type="{_ATTR_UNSAFE_RE.sub("", hit.chunk_type)}"')
    # The content is corpus data: defuse anything that would close or open a source element early.
    content = _SOURCE_TAG_RE.sub(r"<\1 source", hit.content.strip())
    return f"<source {' '.join(attrs)}>\n{content}\n</source>"


def assemble_context(hits: Sequence[SearchHit]) -> AssembledContext:
    """Builds the context block (best hit first, as given) and the set of chunk ids it contains."""
    return AssembledContext(
        block="\n".join(_wrap(hit) for hit in hits),
        chunk_ids=tuple(hit.chunk_id for hit in hits),
        refs=tuple(
            ContextChunkRef(
                chunk_id=hit.chunk_id, document_id=hit.document_id, budget_id=_budget_id(hit), chunk_type=hit.chunk_type
            )
            for hit in hits
        ),
    )
