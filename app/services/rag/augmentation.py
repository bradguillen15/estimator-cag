"""Context augmentation (session 11 live): shape the retrieved chunks before they become the ``<source>`` block.

Two deterministic, free passes (no LLM), each switchable so it can be measured on its own:

* ``compress_hit``: extractive compression. Keeps the lines that carry a name, a figure or an id (the component name and hours
  the generator must ground on) and drops the filler, so the context buys more distinct sources.
* ``reorder_edge_loaded``: a countermeasure to lost-in-the-middle. Puts the strongest sources at both ends of the
  context and buries the weakest in the middle.

Hits are copied, never mutated, and ``chunk_id`` / ``document_id`` / metadata are preserved, so citation verification
against the ids given to the model is unaffected. Pure: no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence

from app.embedding_pipeline.schemas import SearchHit


_NAME_PREFIXES = ("[Project:", "Module:", "Component:")  # what the hours belong to


def extract_key_points(content: str) -> str:
    """Keeps the project / module / component names and the lines with a digit or a ``::`` token; never returns an empty string for non-empty content."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    kept = [line for line in lines if any(ch.isdigit() for ch in line) or "::" in line or line.startswith(_NAME_PREFIXES)]
    if not kept:
        kept = lines[:1]
    return "\n".join(kept)


def compress_hit(hit: SearchHit) -> SearchHit:
    return hit.model_copy(update={"content": extract_key_points(hit.content)})


def reorder_edge_loaded(hits: Sequence[SearchHit]) -> list[SearchHit]:
    """Given hits sorted best first: even ranks go to the head (ascending), odd ranks to the tail (reversed)."""
    head: list[SearchHit] = []
    tail: list[SearchHit] = []
    for index, hit in enumerate(hits):
        (head if index % 2 == 0 else tail).append(hit)
    return head + tail[::-1]


def augment_hits(hits: Sequence[SearchHit], *, compress: bool = True, reorder: bool = True) -> list[SearchHit]:
    """Compress first (cheaper tokens), then reorder for position."""
    out = [compress_hit(hit) for hit in hits] if compress else list(hits)
    return reorder_edge_loaded(out) if reorder else out
