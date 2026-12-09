#!/usr/bin/env python3
"""Session 13: run the estimation LangGraph over a meeting transcript and print the final state.

BILLED (two structured LLM calls plus one embedding and rerank search per component), never run in tests or CI. It
needs Postgres with the corpus ingested and ``OPENAI_API_KEY``. Without ``--memory`` the graph is checkpointed in the
project Postgres (``AsyncPostgresSaver``, ``thread_id`` = ``--estimation-id``); with it, in memory.

Logfire is configured before the run, so one run is one trace with one span per node. Set ``LOGFIRE_TOKEN`` to export it
(otherwise nothing is sent) and open the trace link Logfire prints.

    uv run python scripts/s13/run_graph.py --memory
    uv run python scripts/s13/run_graph.py data/transcripts/session12_complex.txt --estimation-id demo-1
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app.config import settings  # noqa: E402
from app.dependencies import get_graph_deps  # noqa: E402
from app.observability import configure_logfire  # noqa: E402
from app.persistence.checkpointer import open_checkpointer  # noqa: E402
from app.services.graph.build import build_graph  # noqa: E402

DEFAULT_TRANSCRIPT = ROOT / "data" / "transcripts" / "session12_complex.txt"


def render(result: dict) -> str:
    rule = "=" * 78
    lines = [rule, f"STATUS: {result.get('status')}", rule, "", "REQUIREMENTS"]
    lines += [f"  - {requirement}" for requirement in result.get("requirements") or []]
    lines += ["", "COMPONENTS"]
    lines += [f"  - {c['name']} [{c['category']}]" for c in result.get("components") or []]
    lines += ["", "BUDGET MATCHES (hours)"]
    lines += [
        f"  - {m['component']}: {m['amount']}h  budget={m['reference_budget_id']}  distance={m['distance']}"
        for m in result.get("budget_matches") or []
    ]
    estimate = result.get("estimate") or {}
    lines += ["", "ESTIMATE"]
    for row in estimate.get("components") or []:
        flag = "  (unbudgeted)" if row["unbudgeted"] else ""
        lines.append(f"  - {row['name']}: {row['estimated_hours']}h from {row['reference_count']} references{flag}")
    lines.append(f"  TOTAL: {estimate.get('total_hours')}h")
    lines += ["", "ERRORS"]
    lines += [f"  - {error}" for error in result.get("errors") or []] or ["  (none)"]
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    deps = get_graph_deps()
    if deps is None:
        print("OPENAI_API_KEY is not set: embeddings are unavailable.", file=sys.stderr)
        return 2
    transcript = Path(args.transcript).read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())
    configure_logfire()
    async with AsyncExitStack() as stack:
        if args.memory:
            checkpointer = InMemorySaver()
        else:
            checkpointer = await stack.enter_async_context(
                open_checkpointer(settings.database_url, settings.graph_checkpointer_connect_timeout)
            )
        graph = build_graph(deps, checkpointer)
        result = await graph.ainvoke(
            {"transcript": transcript, "estimation_id": estimation_id}, {"configurable": {"thread_id": estimation_id}}
        )
    output = f"estimation_id: {estimation_id}\n" + render(result)
    print(output)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the session 13 estimation graph (BILLED).")
    parser.add_argument("transcript", nargs="?", default=str(DEFAULT_TRANSCRIPT), help="Path to a transcript .txt file.")
    parser.add_argument("--estimation-id", help="Checkpointer thread id (default: random UUID).")
    parser.add_argument("--memory", action="store_true", help="Use an in-memory checkpointer instead of Postgres.")
    parser.add_argument("--out", help="Also write the rendered result to this file.")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
