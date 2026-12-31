"""One write at a time per graph run: two simultaneous starts or decisions must not both be accepted.

LangGraph lets two ``ainvoke`` calls interleave on one thread, and the last checkpoint wins: a rejection answered with 200
could be lost. In-process on purpose (the API runs as one worker); several workers would need a database lock.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

_BUSY: set[str] = set()


@contextmanager
def exclusive_run(thread_id: str) -> Iterator[None]:
    """Hold ``thread_id`` for the block; 409 when another request already holds it."""
    if thread_id in _BUSY:
        raise HTTPException(status_code=409, detail="Another request for this estimation_id is being processed.")
    _BUSY.add(thread_id)
    try:
        yield
    finally:
        _BUSY.discard(thread_id)
