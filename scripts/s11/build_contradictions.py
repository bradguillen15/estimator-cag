#!/usr/bin/env python3
"""Load the session 11 contradictory-sources fixture (40h vs 90h).

The per-task hours consensus averages the nearest historical tasks into one number. This fixture plants two historical
projects that share a task name, "Real-time notifications delivery service", scoped very differently: a lean
email-only build (40h) and a regulated multi-channel platform (90h). A task that matches both makes the neighbour
dispersion cross ``SYNTHESIS_CONTRADICTION_THRESHOLD`` and synthesis returns a 40-90h range with a reason instead of a
misleading ~65h point.

It is ingested with the same tags as the base task corpus (``historical_task_breakdown`` / ``historical_task``), so it
is retrieved by the same filtered search, and idempotently (an already present project is skipped). Reuses
``ingest_corpus`` from ``scripts/s10/build_task_corpus.py``.

Without flags it only validates the fixture (no network). ``--ingest`` embeds it: BILLED, never run in tests or CI.

    uv run python scripts/s11/build_contradictions.py             # validate only
    uv run python scripts/s11/build_contradictions.py --ingest    # embed and persist (needs OPENAI_API_KEY + Postgres)

Remove it (or the whole task corpus) any time::

    DELETE FROM documents WHERE source_path LIKE 'data/task_corpus.json::TASK-____-900_';
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURE_PATH = ROOT / "data" / "task_corpus_contradictions.json"
_TASK_CORPUS_SCRIPT = ROOT / "scripts" / "s10" / "build_task_corpus.py"


def _load_task_corpus_module():  # noqa: ANN202 — scripts/ is not a package: load the s10 builder by path.
    spec = importlib.util.spec_from_file_location("build_task_corpus", _TASK_CORPUS_SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_fixture(path: Path = FIXTURE_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


async def _ingest(corpus: list[dict]) -> int:
    from app.dependencies import get_chunk_store, get_chunker, get_openai_embedder

    embedder = get_openai_embedder()
    if embedder is None:
        print("ERROR: no OpenAI client available (OPENAI_API_KEY missing).", file=sys.stderr)
        return 1
    ingest_corpus = _load_task_corpus_module().ingest_corpus
    created, skipped = await ingest_corpus(corpus, get_chunk_store(), embedder.embed_many, get_chunker())
    print(f"Contradictions fixture: {created} ingested, {skipped} already present.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Load the contradictory task-corpus fixture.")
    parser.add_argument("--ingest", action="store_true", help="Embed and persist the fixture (BILLED).")
    args = parser.parse_args()

    from app.embedding_pipeline.schemas import Budget

    corpus = load_fixture()
    for project in corpus:
        Budget.model_validate(project)
    print(f"Loaded {len(corpus)} contradictory projects from {FIXTURE_PATH.name} (valid).")
    if args.ingest:
        return asyncio.run(_ingest(corpus))
    print("(validation only; pass --ingest to load into pgvector)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
