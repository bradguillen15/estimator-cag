"""CLI: measure retrieval quality (precision@5) and latency for the named stage configurations A-H.

    uv run python -m evals.retrieval.run [--repeats 5] [--top 5]

Configurations are DATA (``NamedConfig`` wrapping a ``StageConfig``): A vector, B hybrid (vector + full-text, RRF),
C vector + rerank, D hybrid + rerank (the pre-work baselines, budgets only), then E temporal decay, F multi-index
routing, G query transform and H the full pipeline (session 10 live). Add a row by appending a ``NamedConfig``.

WARNING: needs OPENAI_API_KEY (billed: one embedding per sub-query plus the router / transform LLM calls of
configurations F-H, on every measured run), a live Postgres with ALL three collections ingested and migration 0005
applied, and the cross-encoder weights (downloaded on first use). Never part of pytest/CI. The Markdown report is
written to evals/retrieval/RESULTS.md (overwritten on each run).

Labels: ``golden_set.json`` lists the relevant source documents of each query (``relevant_source_ids``: budget,
transcript or doc ids; ``relevant_budget_ids`` is still honoured for the budget-only queries). Chunk-level
precision@5 is the fraction of the top-5 chunks whose source document is relevant; the maximum achievable value per
budget-only query depends on how many chunks the relevant budgets own (``min(5, relevant chunks) / 5``). Document-level
precision@5 is the share of the distinct source documents in the top 5 that are relevant. Latency is END-TO-END
(embedding + routing / transform LLM calls + retrieval + rerank), because that overhead is the cost F-H are weighed by.
A permissive distance threshold is not needed: the advanced pipeline has no relevance floor, so top-k is never
truncated by one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.embedding_pipeline.advanced_pipeline import StageConfig
from app.embedding_pipeline.collections import spec_for
from app.embedding_pipeline.schemas import Collection

HERE = Path(__file__).parent
GOLDEN_PATH = HERE / "golden_set.json"
RESULTS_PATH = HERE / "RESULTS.md"
BUDGETS_PATH = Path(__file__).resolve().parents[2] / "data" / "budgets_sample.json"

BUDGET_ONLY = [Collection.BUDGETS]


@dataclass(frozen=True)
class NamedConfig:
    """One measured configuration: a label, the stage toggles and the routing scope."""

    id: str
    label: str
    stages: StageConfig
    explicit: list[Collection] | None  # None = let the router decide (multi-index)


def _stages(**overrides: Any) -> StageConfig:
    """Eval defaults: every optional stage off, k=5, then the overrides (not read from settings: reproducible)."""
    base: dict[str, Any] = {
        "mode": "vector",
        "rerank": False,
        "routing_enabled": False,
        "query_transform_enabled": False,
        "temporal_decay_enabled": False,
        "top_k": 5,
    }
    base.update(overrides)
    return StageConfig(**base)


# A-D reproduce the pre-work baselines on the budgets collection; E-H add the live-session techniques.
CONFIGS: list[NamedConfig] = [
    NamedConfig("A", "Vector", _stages(mode="vector"), BUDGET_ONLY),
    NamedConfig("B", "Hybrid", _stages(mode="hybrid"), BUDGET_ONLY),
    NamedConfig("C", "Vector+Rerank", _stages(mode="vector", rerank=True), BUDGET_ONLY),
    NamedConfig("D", "Hybrid+Rerank", _stages(mode="hybrid", rerank=True), BUDGET_ONLY),
    NamedConfig("E", "Hybrid+Rerank+Temporal", _stages(mode="hybrid", rerank=True, temporal_decay_enabled=True), BUDGET_ONLY),
    NamedConfig("F", "Multi-index routing", _stages(mode="hybrid", rerank=True, routing_enabled=True), None),
    NamedConfig("G", "Query transform", _stages(mode="hybrid", rerank=True, query_transform_enabled=True), BUDGET_ONLY),
    NamedConfig(
        "H",
        "Full pipeline",
        _stages(
            mode="hybrid",
            rerank=True,
            routing_enabled=True,
            query_transform_enabled=True,
            temporal_decay_enabled=True,
        ),
        None,
    ),
]


@dataclass
class QueryResult:
    config: str
    query_id: str
    chunk_p: float
    source_p: float
    max_p: float | None  # None when the relevant sources are not all budgets (chunk counts unknown)
    latencies_ms: list[float]
    top_sources: list[str]


@dataclass
class ConfigSummary:
    config: NamedConfig
    results: list[QueryResult] = field(default_factory=list)

    @property
    def samples(self) -> list[float]:
        return [ms for result in self.results for ms in result.latencies_ms]


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def relevant_ids(query: dict[str, Any]) -> set[str]:
    """Relevant source ids of a golden query (``relevant_budget_ids`` is the budget-only fallback)."""
    return set(query.get("relevant_source_ids") or query.get("relevant_budget_ids") or [])


def source_id_of(collection: Collection, metadata: dict[str, Any]) -> str:
    """The traceable source id (budget / transcript / doc id) of a hit, read through the collections registry."""
    return str((metadata or {}).get(spec_for(collection).source_id_key, ""))


def chunks_per_budget(path: Path = BUDGETS_PATH) -> dict[str, int]:
    """One chunk per budget component (see the structural chunker)."""
    budgets = json.loads(path.read_text(encoding="utf-8"))
    return {budget["budget_id"]: len(budget["components"]) for budget in budgets}


def precision_at(source_ids: list[str], relevant: set[str], top: int) -> tuple[float, float]:
    """(chunk-level, document-level) precision over the first ``top`` ranked chunks."""
    ranked = source_ids[:top]
    if not ranked:
        return 0.0, 0.0
    chunk_p = sum(1 for source_id in ranked if source_id in relevant) / len(ranked)
    distinct = set(ranked)
    return chunk_p, len(distinct & relevant) / len(distinct)


def max_achievable(relevant: set[str], chunk_counts: dict[str, int], top: int) -> float | None:
    """Best possible chunk precision; ``None`` if a relevant id has no known chunk count (not a budget)."""
    if not relevant <= set(chunk_counts):
        return None
    return min(top, sum(chunk_counts[source_id] for source_id in relevant)) / top


def percentile(samples: list[float], pct: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))]


def render_report(
    summaries: list[ConfigSummary], golden: list[dict[str, Any]], *, repeats: int, top: int, cold_load_ms: float
) -> str:
    lines = [
        "# Retrieval evaluation: precision@%d and latency" % top,
        "",
        f"{len(golden)} golden queries, {repeats} repeats per query and configuration. Latency is end-to-end "
        "(embedding + routing / transform LLM calls + retrieval + rerank).",
        f"Reranker cold load (excluded from latencies): {cold_load_ms:.0f} ms.",
        "",
        "| Config | Stages | Mean P@%d chunk | Mean P@%d source | Median latency ms | p95 latency ms |" % (top, top),
        "|---|---|---|---|---|---|",
    ]
    for summary in summaries:
        medians = [statistics.median(r.latencies_ms) for r in summary.results]
        lines.append(
            f"| {summary.config.id} | {summary.config.label} "
            f"| {statistics.mean(r.chunk_p for r in summary.results):.3f} "
            f"| {statistics.mean(r.source_p for r in summary.results):.3f} "
            f"| {statistics.median(medians):.1f} | {percentile(summary.samples, 95):.1f} |"
        )
    maxes = [r.max_p for r in summaries[0].results if r.max_p is not None]
    if maxes:
        lines += ["", f"Mean maximum achievable chunk P@{top} over the budget-only queries: {statistics.mean(maxes):.3f}."]
    lines += ["", "## Per query", ""]
    lines += [
        f"| Query | Config | P@{top} chunk | Max P@{top} | P@{top} source | Median ms | Top sources |",
        "|---|---|---|---|---|---|---|",
    ]
    for query in golden:
        for summary in summaries:
            r = next(x for x in summary.results if x.query_id == query["id"])
            max_p = "n/a" if r.max_p is None else f"{r.max_p:.2f}"
            lines.append(
                f"| {r.query_id} | {r.config} | {r.chunk_p:.2f} | {max_p} | {r.source_p:.2f} "
                f"| {statistics.median(r.latencies_ms):.1f} | {', '.join(r.top_sources)} |"
            )
    lines.append("")
    return "\n".join(lines)


async def measure(repeats: int, top: int) -> str:
    # Imported here so --help works without settings, database or keys.
    from app.dependencies import get_advanced_retriever

    retriever = get_advanced_retriever()
    if retriever is None:
        raise SystemExit("OPENAI_API_KEY is not configured.")
    if retriever.reranker is None:
        raise SystemExit("The reranker is not available.")

    golden = load_golden()
    chunk_counts = chunks_per_budget()

    started = time.perf_counter()
    await asyncio.to_thread(retriever.reranker.load)
    cold_load_ms = (time.perf_counter() - started) * 1000
    print(f"Reranker cold load: {cold_load_ms:.0f} ms")

    async def run_once(config: NamedConfig, query_text: str) -> list[str]:
        outcome, _ms = await retriever.search(query=query_text, stages=config.stages.with_overrides(top_k=top, rerank_top_n=top), explicit_collections=config.explicit)
        return [source_id_of(hit.collection, hit.metadata) for hit in outcome.hits]

    summaries: list[ConfigSummary] = []
    for config in CONFIGS:
        summary = ConfigSummary(config)
        for query in golden:
            relevant = relevant_ids(query)
            await run_once(config, query["query"])  # discarded warm-up
            latencies: list[float] = []
            source_ids: list[str] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                source_ids = await run_once(config, query["query"])
                latencies.append((time.perf_counter() - t0) * 1000)
            chunk_p, source_p = precision_at(source_ids, relevant, top)
            summary.results.append(
                QueryResult(
                    config.id,
                    query["id"],
                    chunk_p,
                    source_p,
                    max_achievable(relevant, chunk_counts, top),
                    latencies,
                    source_ids[:top],
                )
            )
        summaries.append(summary)
        print(f"Config {config.id} ({config.label}) done")

    return render_report(summaries, golden, repeats=repeats, top=top, cold_load_ms=cold_load_ms)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Precision@k and latency for stage configurations A-H.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per query and configuration.")
    parser.add_argument("--top", type=int, default=5, help="Rank cut-off for precision (and k without rerank).")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.top < 1:
        parser.error("--repeats and --top must be >= 1")

    report = asyncio.run(measure(args.repeats, args.top))
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Written to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
