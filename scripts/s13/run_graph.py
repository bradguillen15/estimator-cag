#!/usr/bin/env python3
"""Session 13: run the multi-agent estimation graph over a meeting transcript, pausing at its two human gates.

BILLED (classifier, structure agent, one embedding search per task, the recovery agent for doubtful tasks, the analysis
agent and, with ``--proposal``, the proposal agent), never run in tests or CI. It needs Postgres with the corpus
ingested and ``OPENAI_API_KEY``. Without ``--memory`` the graph is checkpointed in the project Postgres
(``AsyncPostgresSaver``, ``thread_id`` = ``--estimation-id``); with it, in memory.

The run stops at gate 1 (structure review) and prints that payload. ``--auto-approve`` plays the human: it approves the
structure as proposed, validates the estimate at gate 2 and, with ``--proposal``, asks for the commercial proposal. Without
it the script just shows the first pause (resume a Postgres-checkpointed run through the API with the same id).

Logfire is configured before the run, so one run is one trace with one span per node. Set ``LOGFIRE_TOKEN`` to export it
(otherwise nothing is sent) and open the trace link Logfire prints.

    uv run python scripts/s13/run_graph.py --memory --auto-approve --proposal
    uv run python scripts/s13/run_graph.py data/transcripts/session12_complex.txt --estimation-id demo-1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.config import settings  # noqa: E402
from app.dependencies import get_graph_deps  # noqa: E402
from app.observability import configure_logfire  # noqa: E402
from app.persistence.checkpointer import open_checkpointer  # noqa: E402
from app.services.graph.build import build_graph  # noqa: E402

DEFAULT_TRANSCRIPT = ROOT / "data" / "transcripts" / "session12_complex.txt"
RULE = "=" * 78


def render_pause(snapshot: Any) -> str:
    """The pending gate's payload, as JSON."""
    interrupts = list(snapshot.interrupts or ()) or [i for task in snapshot.tasks for i in task.interrupts]
    value = interrupts[0].value if interrupts else {}
    return f"{RULE}\nPAUSED at gate: {value.get('gate')}\n{RULE}\n{json.dumps(value, indent=2, ensure_ascii=False, default=str)}"


def render_final(values: dict[str, Any]) -> str:
    lines = [RULE, f"STATUS: {values.get('status')}", RULE, "", "ESTIMATE"]
    estimate = values.get("estimate") or {}
    for module in estimate.get("modules") or []:
        lines.append(f"  {module['name']}")
        for task in module["tasks"]:
            hours = f"{task['estimated_hours']}h" if task["estimated_hours"] is not None else "no hours"
            lines.append(f"    - {task['name']}: {hours} (reliability={task['reliability']}, has_match={task['has_match']})")
    lines.append(
        f"  TOTAL: {estimate.get('total_engineer_hours')}h = {estimate.get('total_engineer_days')} days, "
        f"grounded={estimate.get('grounded_task_ratio')}, confidence={estimate.get('confidence')}"
    )
    if values.get("proposal"):
        lines += ["", "PROPOSAL", values["proposal"]]
    lines += ["", "ERRORS"]
    lines += [f"  - {error}" for error in values.get("errors") or []] or ["  (none)"]
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    deps = get_graph_deps()
    if deps is None:
        print("OPENAI_API_KEY is not set: embeddings are unavailable.", file=sys.stderr)
        return 2
    transcript = Path(args.transcript).read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())
    config = {"configurable": {"thread_id": estimation_id}}
    configure_logfire()
    async with AsyncExitStack() as stack:
        if args.memory:
            checkpointer = InMemorySaver()
        else:
            checkpointer = await stack.enter_async_context(
                open_checkpointer(settings.database_url, settings.graph_checkpointer_connect_timeout)
            )
        graph = build_graph(deps, checkpointer)
        outputs = [f"estimation_id: {estimation_id}"]
        await graph.ainvoke({"transcript": transcript, "estimation_id": estimation_id}, config)
        snapshot = await graph.aget_state(config)
        decisions = [
            {"approved": True},
            {"validated": True, "estimate_overrides": {}, "want_proposal": args.proposal},
        ]
        while snapshot.next:
            outputs.append(render_pause(snapshot))
            if not args.auto_approve or not decisions:
                break
            decision = decisions.pop(0)
            outputs.append(f"--auto-approve: resuming with {json.dumps(decision)}")
            await graph.ainvoke(Command(resume=decision), config)
            snapshot = await graph.aget_state(config)
        if not snapshot.next:
            outputs.append(render_final(snapshot.values))
    output = "\n".join(outputs)
    print(output)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the session 13 multi-agent estimation graph (BILLED).")
    parser.add_argument("transcript", nargs="?", default=str(DEFAULT_TRANSCRIPT), help="Path to a transcript .txt file.")
    parser.add_argument("--estimation-id", help="Checkpointer thread id (default: random UUID).")
    parser.add_argument("--memory", action="store_true", help="Use an in-memory checkpointer instead of Postgres.")
    parser.add_argument("--auto-approve", action="store_true", help="Play the human: approve the structure and validate the estimate.")
    parser.add_argument("--proposal", action="store_true", help="With --auto-approve, ask for the commercial proposal at gate 2.")
    parser.add_argument("--out", help="Also write the rendered output to this file.")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
