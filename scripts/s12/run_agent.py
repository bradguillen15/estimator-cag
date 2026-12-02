#!/usr/bin/env python3
"""Session 12: run the hand-written estimation agent over a meeting transcript and print its trace.

BILLED (OpenAI Responses API plus query embeddings), never run in tests or CI. It needs Postgres with the corpus
ingested (``scripts/s10/build_task_corpus.py --ingest`` for the task chunks) and ``OPENAI_API_KEY``.

Cost discipline: debug the loop mechanics cheaply first (simple transcript, ``openai/gpt-5-mini``, effort ``minimal``),
then run the complex transcript with the defaults (``openai/gpt-5``, effort ``medium``).

    uv run python scripts/s12/run_agent.py data/transcripts/session12_simple.txt --model openai/gpt-5-mini --effort minimal
    uv run python scripts/s12/run_agent.py data/transcripts/session12_complex.txt --out docs/session-12-trace-complex.txt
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
from app.dependencies import get_rag_retriever  # noqa: E402
from app.services.agent.loop import EstimationAgent  # noqa: E402
from app.services.agent.schemas import AgentRunResult  # noqa: E402
from app.services.agent.tools import AgentTools  # noqa: E402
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


async def _run(args: argparse.Namespace) -> int:
    path = Path(args.transcript)
    if not path.is_file():
        print(f"ERROR: transcript not found: {path}", file=sys.stderr)
        return 1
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
    print(f"transcript: {path}\nmodel: {args.model}   effort: {args.effort}   max iterations: {args.max_iterations}\n")
    rendered = render(await agent.run(path.read_text(encoding="utf-8")))
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
        print(f"\n(trace written to {args.out})")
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
    parser.add_argument("--out", help="Also write the rendered trace and estimate to this file.")
    return asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
