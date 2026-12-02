"""Citation verification (session 11): are the sources a line cites really in the context the model was given?

Pure and offline. The model is asked to cite ``chunk_id``s from the ``<source>`` elements; it can still cite an id it
never saw (a typo, a hallucination, a chunk from another request). Such a "dangling" citation looks grounded but is not,
so each line is classified:

* ``grounded``     - ``grounded=true`` and every cited chunk id was retrieved;
* ``dangling``     - ``grounded=true`` but at least one cited chunk id was not retrieved;
* ``insufficient`` - ``grounded=false`` (the model declared the line unsupported; it carries no hours).

The check does not alter the estimate; the caller decides what to do with the report (the service logs it).
"""

from __future__ import annotations

from collections.abc import Iterable

from app.schemas.rag_estimation import CitationReport, DanglingCitation, RagEstimate


def verify_citations(estimate: RagEstimate, retrieved_chunk_ids: Iterable[int]) -> CitationReport:
    retrieved = set(retrieved_chunk_ids)
    grounded = insufficient = 0
    dangling: list[DanglingCitation] = []
    for index, line in enumerate(estimate.line_items):
        if not line.grounded:
            insufficient += 1
            continue
        missing = sorted({source.chunk_id for source in line.sources} - retrieved)
        if missing:
            dangling.append(DanglingCitation(line_index=index, component=line.component, chunk_ids=missing))
        else:
            grounded += 1
    return CitationReport(
        total_lines=len(estimate.line_items),
        grounded=grounded,
        dangling=len(dangling),
        insufficient=insufficient,
        dangling_citations=dangling,
    )
