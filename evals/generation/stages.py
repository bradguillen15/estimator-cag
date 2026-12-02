"""Stage configs and the regression gate of the generation eval (session 11 live). Pure: no ragas, network or database.

A stage config is DATA (which quality stages are on), turned into explicit ``RagEstimationService`` flags, so a run is
"measure, flip a stage, re-measure". ``--gate`` compares the averages with ``baseline.json`` (our measured pre-live
numbers) and fails when a metric drops more than the tolerance below it or a citation dangles. ``--monitor`` reads only
the reference-free metrics (no ground truth needed). All of it is exercised offline; ``ragas_run.py`` wires it to the
real generator.

Goodhart's law: a single metric optimised alone stops measuring quality (faithfulness rewards copying, relevancy
rewards restating the question), so the gate reads the four together.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.generation.samples import METRICS, average

BASELINE_PATH = Path(__file__).parent / "baseline.json"
# The only metrics that need no ground truth: usable on live, unlabelled traffic.
REFERENCE_FREE_METRICS = ("faithfulness", "answer_relevancy")


@dataclass(frozen=True)
class StageConfig:
    """Which session 11 quality stages of the RAG generator are on. Synthesis is absent: it only affects task hours."""

    id: str
    label: str
    gate: bool
    augment: bool


CONFIGS: dict[str, StageConfig] = {
    "baseline": StageConfig("baseline", "Baseline (no quality stages)", gate=False, augment=False),
    "gate": StageConfig("gate", "+ Hallucination gate", gate=True, augment=False),
    "augment": StageConfig("augment", "+ Augmentation", gate=False, augment=True),
    "full": StageConfig("full", "Gate + augmentation", gate=True, augment=True),
}


def service_flags(config: StageConfig) -> dict[str, bool]:
    """The explicit ``RagEstimationService`` constructor flags of a config."""
    return {"augmentation_enabled": config.augment, "hallucination_gate_enabled": config.gate}


def load_baseline(path: Path = BASELINE_PATH) -> tuple[dict[str, float], float]:
    """``(metric -> baseline average, regression tolerance)``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: float(value) for name, value in data["metrics"].items()}, float(data["regression_tolerance"])


def averages(rows: Sequence[Mapping[str, Any]], metrics: Sequence[str] = METRICS) -> dict[str, float | None]:
    return {metric: average([row.get(metric) for row in rows]) for metric in metrics}


def citation_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Dangling citations (a hard fail in the gate) and degraded lines flagged by the hallucination gate."""
    dangling = sum(len((row.get("citation_report") or {}).get("dangling_citations", [])) for row in rows)
    degraded = sum((row.get("hallucination_report") or {}).get("degraded_lines", 0) for row in rows)
    return {"dangling_citations": dangling, "degraded_lines": degraded}


@dataclass(frozen=True)
class MetricCheck:
    metric: str
    baseline: float
    now: float | None
    floor: float
    passed: bool


def check_gate(
    avgs: Mapping[str, float | None], baseline: Mapping[str, float], tolerance: float
) -> list[MetricCheck]:
    """A metric passes when its average is at least ``baseline - tolerance``; a missing average cannot be verified: fail."""
    checks = []
    for metric, base in baseline.items():
        now = avgs.get(metric)
        floor = base - tolerance
        passed = now is not None and not math.isnan(now) and now >= floor
        checks.append(MetricCheck(metric, base, now, floor, passed))
    return checks


def gate_failed(checks: Sequence[MetricCheck], summary: Mapping[str, int]) -> bool:
    return any(not c.passed for c in checks) or summary["dangling_citations"] > 0


def _fmt(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.3f}"


def render_gate(checks: Sequence[MetricCheck], summary: Mapping[str, int]) -> str:
    lines = [
        "Offline regression gate (golden set + ground truth)",
        f"{'metric':<20} {'baseline':>9} {'now':>8} {'floor':>8}  verdict",
    ]
    for c in checks:
        lines.append(f"{c.metric:<20} {_fmt(c.baseline):>9} {_fmt(c.now):>8} {_fmt(c.floor):>8}  {'PASS' if c.passed else 'FAIL'}")
    dangling = summary["dangling_citations"]
    lines.append(f"{'dangling_citations':<20} {0:>9} {dangling:>8} {0:>8}  {'PASS' if dangling == 0 else 'FAIL'}")
    lines.append(f"(degraded lines flagged by the hallucination gate: {summary['degraded_lines']})")
    lines.append(f"GATE: {'BLOCK' if gate_failed(checks, summary) else 'DEPLOY'}")
    return "\n".join(lines)


def render_monitor(avgs: Mapping[str, float | None], summary: Mapping[str, int]) -> str:
    lines = ["Reference-free monitor (no ground truth)"]
    lines += [f"{metric:<20} {_fmt(avgs.get(metric)):>8}" for metric in REFERENCE_FREE_METRICS]
    lines.append(f"{'dangling_citations':<20} {summary['dangling_citations']:>8}")
    lines.append(f"{'degraded_lines':<20} {summary['degraded_lines']:>8}")
    lines.append("(no exit gating: a health read)")
    return "\n".join(lines)


def render_compare(board: Sequence[tuple[StageConfig, Mapping[str, float | None], Mapping[str, int]]]) -> str:
    header = f"{'config':<30}" + "".join(f"{m[:14]:>16}" for m in METRICS) + f"{'dangling':>10}{'degraded':>10}"
    lines = ["Config scoreboard (measure, flip a stage, re-measure)", header]
    for config, avgs, summary in board:
        cells = "".join(f"{_fmt(avgs.get(m)):>16}" for m in METRICS)
        lines.append(f"{config.label:<30}{cells}{summary['dangling_citations']:>10}{summary['degraded_lines']:>10}")
    return "\n".join(lines)
