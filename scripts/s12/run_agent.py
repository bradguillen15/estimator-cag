#!/usr/bin/env python3
"""Session 12: run the hand-written estimation agent over a meeting transcript and print its trace.

BILLED (OpenAI Responses API plus query embeddings), never run in tests or CI. It needs Postgres with the corpus
ingested (``scripts/s10/build_task_corpus.py --ingest`` for the task chunks) and ``OPENAI_API_KEY``.

Cost discipline: debug the loop mechanics cheaply first (simple transcript, ``openai/gpt-6.1-terra``, effort ``low``),
then run the complex transcript with the defaults (``openai/gpt-6.2-sol``, effort ``medium``).

    uv run python scripts/s12/run_agent.py data/transcripts/session12_simple.txt --model openai/gpt-6.1-terra --effort low
    uv run python scripts/s12/run_agent.py data/transcripts/session12_complex.txt --out docs/session-12-trace-complex.txt

``--wizard`` runs the two wizard phases the HTTP endpoints serve instead (session 12 live): the agent proposes the
module -> task structure, then the recovery loop derives hours for EVERY proposed task (the endpoint only sends the tasks
the deterministic pass could not ground; here every task is sent so the loop is always exercised).

    uv run python scripts/s12/run_agent.py data/transcripts/session12_meridiano.txt --wizard --model openai/gpt-6.1-terra
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.dependencies import get_chunk_store, get_openai_embedder, get_rag_retriever  # noqa: E402
from app.embedding_pipeline.agent_retrieval import HistoricalTaskSearcher  # noqa: E402
from app.embedding_pipeline.task_hours import distance_weighted_consensus  # noqa: E402
from app.services.agent.loop import EstimationAgent  # noqa: E402
from app.services.agent.phases import HoursRecoveryAgent, StructureAgent  # noqa: E402
from app.services.agent.schemas import AgentRunResult, AgentStructure, AgentTaskHoursRun, AgentTaskRef, AgentTrace  # noqa: E402
from app.services.agent.tools import AgentTools, TaskHoursTools  # noqa: E402
from app.services.llm.factory import get_responses_provider  # noqa: E402


def render(result: AgentRunResult) -> str:
    rule = "=" * 78
    lines = [rule, "AGENT TRACE", rule, result.trace.render(), "", rule]
    lines.append(
        f"FINAL ESTIMATE (iterations={result.iterations}, stopped={result.stopped_reason}, "
        f"tokens in/out={result.input_tokens}/{result.output_tokens})"
    )
    lines.append(rule)
    estimate = result.estimate
    if estimate is None:
        lines.append("(the agent stopped without a structured estimate)")
        return "\n".join(lines)
    for component in estimate.components:
        cited = ", ".join(str(chunk_id) for chunk_id in component.cited_chunk_ids) or "none"
        lines += [f"  - {component.name}: {component.estimated_hours}h  [chunks: {cited}]", f"      {component.rationale}"]
    lines += ["", f"  TOTAL: {estimate.total_hours}h    confidence: {estimate.confidence}"]
    if estimate.assumptions:
        lines.append("  assumptions:")
        lines += [f"    - {assumption}" for assumption in estimate.assumptions]
    return "\n".join(lines)


def render_structure(structure: AgentStructure, trace: AgentTrace) -> str:
    rule = "=" * 78
    lines = [rule, "PHASE 1: STRUCTURE (agent decomposition)", rule, trace.render(), "", f"confidence: {structure.confidence}", ""]
    for module in structure.modules:
        lines.append(f"  # {module.name}")
        lines += [f"    - {task.name}" + (f": {task.description}" if task.description else "") for task in module.tasks]
    return "\n".join(lines)


def render_hours(run: AgentTaskHoursRun) -> str:
    rule = "=" * 78
    lines = [
        "", rule,
        f"PHASE 2: HOURS RECOVERY (iterations={run.iterations}, stopped={run.stopped_reason}, "
        f"tokens in/out={run.input_tokens}/{run.output_tokens})",
        rule, run.trace.render(), "", "DERIVED HOURS",
    ]
    if not run.derivations:
        return "\n".join(lines + ["  (the agent grounded no task)"])
    total = 0
    for d in run.derivations:
        if d.has_match and d.estimated_hours is not None:
            total += d.estimated_hours
            lines.append(f"  - {d.module} / {d.task}: {d.estimated_hours}h (reliability {d.reliability})")
        else:
            lines.append(f"  - {d.module} / {d.task}: unresolved")
    return "\n".join(lines + ["", f"  TOTAL (grounded tasks): {total}h"])


def tasks_from_structure(structure: AgentStructure) -> list[AgentTaskRef]:
    """Every proposed task as a recovery ref (CLI demo: the loop grounds all of them)."""
    return [
        AgentTaskRef(module=m.name, task=t.name, description=t.description, reason="CLI demo: derive hours for every proposed task")
        for m in structure.modules
        for t in m.tasks
    ]


async def _run_wizard(args: argparse.Namespace, brief: str) -> str | None:
    embedder = get_openai_embedder()
    if embedder is None:
        return None
    provider = get_responses_provider(settings)
    search = HistoricalTaskSearcher(
        embedder=embedder, store=get_chunk_store(), top_k=settings.agent_search_k,
        distance_threshold=settings.agent_search_distance_threshold,
    )
    structure, trace = await StructureAgent(provider, model=args.model, reasoning_effort=args.effort).run(brief)
    recovery = HoursRecoveryAgent(
        provider, TaskHoursTools(search, distance_weighted_consensus), model=args.model,
        reasoning_effort=args.effort, max_iterations=args.max_iterations,
    )
    run = await recovery.run(tasks_from_structure(structure))
    return render_structure(structure, trace) + "\n" + render_hours(run)


async def _run(args: argparse.Namespace) -> int:
    path = Path(args.transcript)
    if not path.is_file():
        print(f"ERROR: transcript not found: {path}", file=sys.stderr)
        return 1
    print(f"transcript: {path}\nmodel: {args.model}   effort: {args.effort}   max iterations: {args.max_iterations}\n")
    if args.wizard:
        rendered = await _run_wizard(args, path.read_text(encoding="utf-8"))
        if rendered is None:
            print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
            return 1
        return _emit(rendered, args.out)
    retriever = get_rag_retriever()
    if retriever is None:
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1
    agent = EstimationAgent(
        get_responses_provider(settings),
        AgentTools(retriever, search_k=settings.agent_search_k),
        model=args.model,
        reasoning_effort=args.effort,
        max_iterations=args.max_iterations,
    )
    return _emit(render(await agent.run(path.read_text(encoding="utf-8"))), args.out)


def _emit(rendered: str, out: str | None) -> int:
    print(rendered)
    if out:
        Path(out).write_text(rendered + "\n", encoding="utf-8")
        print(f"\n(trace written to {out})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the session 12 estimation agent (BILLED).")
    parser.add_argument("transcript", help="Path to a meeting transcript .txt file.")
    parser.add_argument("--model", default=settings.agent_model, help="'openai/<model>' (default: AGENT_MODEL).")
    parser.add_argument(
        "--effort", default=settings.agent_reasoning_effort, choices=["minimal", "low", "medium", "high"],
        help="Reasoning effort (default: AGENT_REASONING_EFFORT).",
    )
    parser.add_argument("--max-iterations", type=int, default=settings.agent_max_iterations, help="Loop guard.")
    parser.add_argument("--wizard", action="store_true", help="Run the wizard phases (structure, then hours recovery).")
    parser.add_argument("--out", help="Also write the rendered trace and estimate to this file.")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
