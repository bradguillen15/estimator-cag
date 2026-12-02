"""CLI: RAGAS generation-quality eval of the RAG estimate generator (session 11).

    uv run python -m evals.generation.ragas_run [--limit N] [--judge-model gpt-4o-mini] [--config baseline|gate|augment|full]
    uv run python -m evals.generation.ragas_run --gate [--config full]   # fail (exit 1) on a regression vs baseline.json
    uv run python -m evals.generation.ragas_run --monitor                # faithfulness + answer_relevancy only
    uv run python -m evals.generation.ragas_run --compare                # every stage config, one scoreboard

For each golden query q1-q5 it runs the REAL generator (retrieval config C + structured LLM call, the same service the
endpoint uses), records question / answer / retrieved chunk texts / ground_truth, then scores faithfulness,
answer_relevancy, context_precision and context_recall with a judge chat model and ``text-embedding-3-small``.
Prints a per-query table plus the average and writes ``evals/generation/RESULTS.md`` (plain run only; ``--gate``,
``--monitor`` and ``--compare`` never overwrite it). ``--config`` selects a stage config (``stages.py``).

WARNING: billed (generator LLM + judge LLM + embeddings, several judge calls per metric), needs OPENAI_API_KEY, the LLM
keys of ``LLM_MODELS`` and a live Postgres with the budgets corpus ingested. Never part of pytest/CI. ragas and the
app are imported inside ``main`` so importing this module costs and bills nothing.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from evals.generation.samples import METRICS, build_row, format_table, load_queries, render_answer, render_results_md
from evals.generation.stages import (
    CONFIGS,
    REFERENCE_FREE_METRICS,
    StageConfig,
    averages,
    check_gate,
    citation_summary,
    gate_failed,
    load_baseline,
    render_compare,
    render_gate,
    render_monitor,
    service_flags,
)

RESULTS_PATH = Path(__file__).parent / "RESULTS.md"
DEFAULT_JUDGE_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
# Faithfulness extracts one statement per claim; a line-itemised estimate overflows the default completion budget.
JUDGE_MAX_TOKENS = 4096


class _RecordingRetriever:
    """Wraps the real retriever and remembers the last response, so the eval sees the exact chunk texts the model got."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last: Any = None

    async def search(self, **kwargs: Any) -> Any:
        self.last = await self._inner.search(**kwargs)
        return self.last


async def collect_rows(
    queries: list[dict[str, Any]], config: StageConfig = CONFIGS["baseline"]
) -> tuple[list[dict[str, Any]], str, int]:
    """Run the real generator under ``config`` for every query. Returns ``(rows, prompt_version, k)``."""
    from app.config import settings
    from app.dependencies import get_rag_retriever
    from app.services.llm.factory import get_llm_provider
    from app.services.rag.estimator import RagEstimationService

    inner = get_rag_retriever()
    if inner is None:
        raise SystemExit("OPENAI_API_KEY is not set: the embedder cannot be built.")
    recorder = _RecordingRetriever(inner)
    service = RagEstimationService(
        retriever=recorder,
        provider=get_llm_provider(settings),
        default_k=settings.rag_retrieval_k,
        prompt_version=settings.rag_prompt_version,
        hallucination_judge_model=settings.hallucination_judge_model,
        hallucination_numeric_tolerance=settings.hallucination_numeric_tolerance,
        augmentation_compress=settings.augmentation_compress,
        augmentation_reorder=settings.augmentation_reorder,
        **service_flags(config),
    )
    rows: list[dict[str, Any]] = []
    for query in queries:
        print(f"  generating {query['id']}: {query['query'][:70]}")
        response = await service.estimate(query["query"])
        texts = {hit.chunk_id: hit.content for hit in recorder.last.results}
        contexts = [texts[chunk_id] for chunk_id in response.retrieved_chunk_ids if chunk_id in texts]
        row = build_row(query, render_answer(response.estimate), contexts)
        row["citation_report"] = response.citation_report.model_dump()
        row["hallucination_report"] = response.hallucination_report.model_dump() if response.hallucination_report else None
        rows.append(row)
    return rows, settings.rag_prompt_version, settings.rag_retrieval_k


async def score_rows(
    rows: list[dict[str, Any]], judge_model: str, metrics: tuple[str, ...] = METRICS
) -> list[dict[str, Any]]:
    """Score every row with the requested RAGAS metrics (ragas>=0.4 ``collections`` API, async)."""
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    from app.config import settings

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    llm = llm_factory(judge_model, client=client, max_tokens=JUDGE_MAX_TOKENS)
    embeddings = embedding_factory("openai", model=EMBEDDING_MODEL, client=client)
    faithfulness = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)

    scored: list[dict[str, Any]] = []
    for row in rows:
        print(f"  scoring {row['id']}")
        all_calls = {
            "faithfulness": faithfulness.ascore(
                user_input=row["question"], response=row["answer"], retrieved_contexts=row["contexts"]
            ),
            "answer_relevancy": relevancy.ascore(user_input=row["question"], response=row["answer"]),
            "context_precision": precision.ascore(
                user_input=row["question"], reference=row["ground_truth"], retrieved_contexts=row["contexts"]
            ),
            "context_recall": recall.ascore(
                user_input=row["question"], reference=row["ground_truth"], retrieved_contexts=row["contexts"]
            ),
        }
        calls = {name: call for name, call in all_calls.items() if name in metrics}
        for name, call in all_calls.items():
            if name not in metrics:
                call.close()  # never awaited: the metric was not requested
        results = await asyncio.gather(*calls.values(), return_exceptions=True)
        scores: dict[str, float | None] = {}
        for name, result in zip(calls, results, strict=True):
            if isinstance(result, BaseException):
                print(f"    {name} failed: {type(result).__name__}: {str(result)[:200]}")
                scores[name] = None
            else:
                scores[name] = float(result.value)
        scored.append({**row, **scores})
    return scored


async def _collect_and_score(
    queries: list[dict[str, Any]], config: StageConfig, judge_model: str, metrics: tuple[str, ...]
) -> tuple[list[dict[str, Any]], str, int]:
    print(f"Generating {len(queries)} estimates with the real RAG generator (config={config.id})...")
    rows, prompt_version, k = await collect_rows(queries, config)
    print(f"Scoring with RAGAS (judge={judge_model}, embeddings={EMBEDDING_MODEL}, metrics={', '.join(metrics)})...")
    return await score_rows(rows, judge_model, metrics), prompt_version, k


async def _amain(args: argparse.Namespace) -> int:
    queries = load_queries()[: args.limit]
    config = CONFIGS[args.config]

    if args.compare:
        board = []
        for candidate in CONFIGS.values():
            scored, _, _ = await _collect_and_score(queries, candidate, args.judge_model, METRICS)
            board.append((candidate, averages(scored), citation_summary(scored)))
        print("\n" + render_compare(board))
        return 0

    if args.monitor:
        scored, _, _ = await _collect_and_score(queries, config, args.judge_model, REFERENCE_FREE_METRICS)
        print("\n" + render_monitor(averages(scored, REFERENCE_FREE_METRICS), citation_summary(scored)))
        return 0

    scored, prompt_version, k = await _collect_and_score(queries, config, args.judge_model, METRICS)
    print("\n" + format_table(scored))
    if args.gate:
        baseline, tolerance = load_baseline()
        checks, summary = check_gate(averages(scored), baseline, tolerance), citation_summary(scored)
        print("\n" + render_gate(checks, summary))
        return 1 if gate_failed(checks, summary) else 0
    RESULTS_PATH.write_text(
        render_results_md(scored, judge_model=args.judge_model, embedding_model=EMBEDDING_MODEL, prompt_version=prompt_version, k=k),
        encoding="utf-8",
    )
    print(f"\nWrote {RESULTS_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N queries (cheaper smoke run).")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="OpenAI chat model used as the judge.")
    parser.add_argument("--config", choices=list(CONFIGS), default="baseline", help="Stage config (default: baseline).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate", action="store_true", help="Regression gate against baseline.json; exit 1 on FAIL.")
    mode.add_argument("--monitor", action="store_true", help="Reference-free metrics only; no exit gating.")
    mode.add_argument("--compare", action="store_true", help="Run every stage config and print one scoreboard.")
    return asyncio.run(_amain(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
