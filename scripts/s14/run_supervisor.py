#!/usr/bin/env python3
"""Session 14 pre-work: run the supervisor multi-agent graph over a meeting transcript.

BILLED (the router call at every step, the extractor's two LLM calls and one embedding search per component), never run in
tests or CI. It needs Postgres with the corpus ingested and ``OPENAI_API_KEY``. Without ``--memory`` the graph is checkpointed
in the project Postgres (``thread_id`` = ``s14:<--estimation-id>``, the same namespace as the HTTP endpoint); with it, in memory.

The run prints the supervisor's routing history (who decided each hand-over, and why), then either the final state or, when the
review gate trips, the pause payload. ``--decision approve|adjust|reject`` plays the human at the gate (``--note``,
``--overrides '{"components": [...]}'`` for ``adjust``); without it the script stops at the pause (resume a Postgres-checkpointed
run through the API with the same id). The audit trail (every agent action, with its args digest and outcome) and the privilege
violations are printed too.

Logfire is configured before the run, so one run is one trace (set ``LOGFIRE_TOKEN`` to export it; otherwise nothing is sent).

    uv run python scripts/s14/run_supervisor.py --memory                                   # edge case: pauses at the gate
    uv run python scripts/s14/run_supervisor.py data/transcripts/sample_transcript_happy_path.txt --memory
    uv run python scripts/s14/run_supervisor.py --memory --decision adjust --overrides '{"summary": "reviewed"}'

Session 14 live (both off by default, the same flags as SUPERVISOR_COMPETITION_ENABLED / SUPERVISOR_PERSISTENCE_ENABLED):

    uv run python scripts/s14/run_supervisor.py --memory --compete       # conservative vs aggressive range + divergence penalty
    uv run python scripts/s14/run_supervisor.py --memory --persist --decision approve   # the approving gate authorizes the save
    uv run python scripts/s14/run_supervisor.py data/transcripts/s14_edge_cases/no_precedent.txt --memory --compete --persist
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.config import settings  # noqa: E402
from app.dependencies import get_supervisor_deps  # noqa: E402
from app.observability import configure_logfire  # noqa: E402
from app.persistence.checkpointer import open_checkpointer  # noqa: E402
from app.services.graph.supervisor.build import build_supervisor_graph, supervisor_recursion_limit  # noqa: E402
from app.services.graph.supervisor.state import privilege_violations  # noqa: E402
from app.services.graph.supervisor.store import InMemoryEstimateStore  # noqa: E402

DEFAULT_TRANSCRIPT = ROOT / "data" / "transcripts" / "sample_transcript_edge_case.txt"
RULE = "=" * 78


def render_routing(values: dict[str, Any]) -> str:
    lines = [RULE, "ROUTING HISTORY", RULE]
    for row in values.get("routing_history") or []:
        lines.append(f"  step {row['step']}: -> {row['next_agent']:<22} [{row['source']}] {row['reason']}")
    return "\n".join(lines)


def render_competition(values: dict[str, Any]) -> str:
    """The two stances, their arithmetic divergence and the synthesized range (empty without ``--compete``)."""
    proposals = values.get("proposals")
    if not proposals:
        return ""
    lines = [RULE, "COMPETITION (conservative vs aggressive, deterministic priors)", RULE]
    for proposal in proposals:
        lines.append(
            f"  {proposal['stance']:<13} {proposal['total_hours']:>9}h  (percentile {int(proposal['percentile'] * 100)}, "
            f"+{int(proposal['contingency'] * 100)}% contingency)"
        )
    divergence, synthesis = values.get("divergence") or {}, values.get("synthesis") or {}
    lines.append(f"  divergence    ratio {divergence.get('ratio')} ({divergence.get('level')}), spread {divergence.get('spread')}h")
    lines.append(f"  range         {synthesis.get('low')}..{synthesis.get('high')}h  (narrative: {synthesis.get('narrative')})")
    lines += [f"    assumption: {a}" for a in synthesis.get("assumptions") or []]
    lines += [f"    open question: {q}" for q in synthesis.get("open_questions") or []]
    return "\n".join(lines)


def render_audit(values: dict[str, Any]) -> str:
    lines = [RULE, "AUDIT TRAIL", RULE]
    for row in values.get("agent_contributions") or []:
        lines.append(
            f"  step {row['step']}: {row['agent']:<22} {row['action']:<28} {row['outcome']:<7} "
            f"digest={row.get('args_digest') or '-'} {row.get('duration_ms') if row.get('duration_ms') is not None else '-'}ms  {row['summary']}"
        )
    violations = privilege_violations(values)
    lines += ["", f"PRIVILEGE VIOLATIONS: {len(violations)}"] + [f"  - {v['agent']} -> {v['tool']}: {v['summary']}" for v in violations]
    return "\n".join(lines)


def render_pause(snapshot: Any) -> str:
    interrupts = list(snapshot.interrupts or ()) or [i for task in snapshot.tasks for i in task.interrupts]
    value = interrupts[0].value if interrupts else {}
    return f"{RULE}\nPAUSED at gate: {value.get('gate')} (status: awaiting_human_review)\n{RULE}\n" + json.dumps(
        value, indent=2, ensure_ascii=False, default=str
    )


def render_final(values: dict[str, Any]) -> str:
    lines = [RULE, f"STATUS: {values.get('status')}   confidence: {values.get('confidence')}", RULE, "", "ESTIMATE (engineer-hours)"]
    estimate = values.get("estimate") or {}
    for component in estimate.get("components") or []:
        note = " (no historical reference)" if component.get("unbudgeted") else f" ({component.get('reference_count')} references)"
        lines.append(f"  - {component['name']} [{component.get('category')}]: {component['estimated_hours']}h{note}")
    lines.append(f"  TOTAL: {estimate.get('total_hours')}h")
    if estimate.get("range"):
        lines.append(f"  RANGE (competition): {estimate['range']['low']}..{estimate['range']['high']}h")
    saved = values.get("saved")
    if saved is not None:
        lines += ["", "PERSISTENCE: " + ("saved" if saved.get("ok") else f"NOT saved ({saved.get('error')}: {saved.get('summary')})")]
    if values.get("human_decision"):
        lines += ["", f"HUMAN DECISION: {json.dumps(values['human_decision'], ensure_ascii=False)}"]
    lines += ["", "ERRORS"] + ([f"  - {e}" for e in values.get("errors") or []] or ["  (none)"])
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    deps = get_supervisor_deps()
    if deps is None:
        print("OPENAI_API_KEY is not set: embeddings are unavailable.", file=sys.stderr)
        return 2
    store = InMemoryEstimateStore()  # in-process: with --persist the write is visible in the output, nowhere else
    persistence = deps.persistence_enabled or args.persist
    deps = replace(
        deps,
        competition_enabled=deps.competition_enabled or args.compete,
        persistence_enabled=persistence,
        store=(deps.store if deps.store is not None else store) if persistence else None,
    )
    transcript = Path(args.transcript).read_text(encoding="utf-8")
    estimation_id = args.estimation_id or str(uuid4())
    config = {
        "configurable": {"thread_id": f"s14:{estimation_id}"},
        "recursion_limit": supervisor_recursion_limit(settings.supervisor_max_steps),
    }
    configure_logfire()
    async with AsyncExitStack() as stack:
        if args.memory:
            checkpointer: Any = InMemorySaver()
        else:
            checkpointer = await stack.enter_async_context(
                open_checkpointer(settings.database_url, settings.graph_checkpointer_connect_timeout)
            )
        graph = build_supervisor_graph(deps, checkpointer)
        outputs = [f"estimation_id: {estimation_id}"]
        await graph.ainvoke({"transcript": transcript, "estimation_id": estimation_id}, config)
        snapshot = await graph.aget_state(config)
        outputs.append(render_routing(snapshot.values))
        if snapshot.values.get("proposals"):
            outputs.append(render_competition(snapshot.values))
        if snapshot.next:
            outputs.append(render_pause(snapshot))
            if args.decision:
                resume = {"decision": args.decision, "note": args.note, "estimate_overrides": json.loads(args.overrides) if args.overrides else None}
                outputs.append(f"--decision: resuming with {json.dumps(resume, ensure_ascii=False)}")
                await graph.ainvoke(Command(resume=resume), config)
                snapshot = await graph.aget_state(config)
        if not snapshot.next:
            outputs += [render_audit(snapshot.values), render_final(snapshot.values)]
        else:
            outputs.append(render_audit(snapshot.values))
    output = "\n".join(outputs)
    print(output)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the session 14 supervisor multi-agent graph (BILLED).")
    parser.add_argument("transcript", nargs="?", default=str(DEFAULT_TRANSCRIPT), help="Path to a transcript .txt file.")
    parser.add_argument("--estimation-id", help="Checkpointer thread id suffix (default: random UUID).")
    parser.add_argument("--memory", action="store_true", help="Use an in-memory checkpointer instead of Postgres.")
    parser.add_argument("--decision", choices=["approve", "adjust", "reject"], help="Play the human at the review gate.")
    parser.add_argument("--note", help="Reviewer note stored with the decision.")
    parser.add_argument("--overrides", help="JSON estimate overrides for --decision adjust.")
    parser.add_argument("--compete", action="store_true", help="Run the estimate step as a conservative vs aggressive competition.")
    parser.add_argument("--persist", action="store_true", help="Add the sandboxed persistence agent; the approving gate authorizes the save.")
    parser.add_argument("--out", help="Also write the rendered output to this file.")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
