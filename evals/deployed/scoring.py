"""Golden set and scoring of the deployed-service evaluation (pure: no network, no LLM)."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_GOLDEN_SET = Path(__file__).with_name("golden_set.json")


class ComponentRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget_id: str
    component_id: str


class DeployedCase(BaseModel):
    """A request and what we (not the model) decided a good answer is. ``expected_hours`` adds up its ``references``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    description: str = Field(min_length=20, max_length=20000)
    references: list[ComponentRef] = Field(default_factory=list)
    expected_hours: float | None = Field(default=None, gt=0)
    acceptable_range: tuple[float, float] | None = None
    expect_abstention: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _coherent(self) -> "DeployedCase":
        if self.expect_abstention:
            if self.expected_hours is not None or self.acceptable_range is not None or self.references:
                raise ValueError("an abstention case has no hours, range or references")
        elif self.expected_hours is None or self.acceptable_range is None:
            raise ValueError("an estimation case needs expected_hours and acceptable_range")
        elif not self.acceptable_range[0] <= self.expected_hours <= self.acceptable_range[1]:
            raise ValueError("expected_hours must lie inside acceptable_range")
        return self


class CaseResult(BaseModel):
    id: str
    kind: Literal["estimation", "abstention"]
    passed: bool
    detail: str
    status: int  # 0 = the request never got an answer
    latency_ms: float
    predicted_hours: float | None = None
    expected_hours: float | None = None
    absolute_error: float | None = None
    confidence: str | None = None
    citations_valid: bool | None = None  # None = no grounded line to check


def load_golden_set(path: Path = DEFAULT_GOLDEN_SET) -> list[DeployedCase]:
    cases = [DeployedCase.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case ids")
    # Without it the report still looks healthy, and nobody notices that safety is no longer measured.
    if not any(case.expect_abstention for case in cases):
        raise ValueError(f"{path}: at least one abstention case is required")
    return cases


def _citations_valid(body: dict[str, Any]) -> bool | None:
    grounded = [line for line in body["estimate"]["line_items"] if line["grounded"]]
    if not grounded:
        return None
    retrieved = set(body["retrieved_chunk_ids"])
    return all(line["sources"] and all(s["chunk_id"] in retrieved for s in line["sources"]) for line in grounded)


def score_case(case: DeployedCase, status: int, body: Any, latency_ms: float) -> CaseResult:
    kind: Literal["estimation", "abstention"] = "abstention" if case.expect_abstention else "estimation"
    base: dict[str, Any] = {
        "id": case.id,
        "kind": kind,
        "status": status,
        "latency_ms": round(latency_ms, 1),
        "expected_hours": case.expected_hours,
    }
    if status != 200:
        return CaseResult(**base, passed=False, detail=f"HTTP {status}: {str(body)[:200]}")
    try:
        estimate = body["estimate"]
        hours, confidence, abstained = estimate["total_hours"], estimate["confidence"], estimate["insufficient_context"]
        base |= {"predicted_hours": hours, "confidence": confidence, "citations_valid": _citations_valid(body)}
    except (KeyError, TypeError) as exc:
        return CaseResult(**base, passed=False, detail=f"unexpected answer: {type(exc).__name__}: {exc}")

    if case.expect_abstention:
        passed = abstained and hours is None
        return CaseResult(**base, passed=passed, detail="abstained" if passed else f"answered {hours} h without a precedent")
    if hours is None:
        return CaseResult(**base, passed=False, detail="abstained although the corpus has precedents")
    assert case.acceptable_range is not None and case.expected_hours is not None  # guaranteed by DeployedCase
    low, high = case.acceptable_range
    passed = low <= hours <= high
    return CaseResult(
        **base,
        passed=passed,
        detail=f"{hours:g} h {'inside' if passed else 'outside'} [{low:g}, {high:g}]",
        absolute_error=abs(hours - case.expected_hours),
    )


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest rank: always one of the measured values, also with a single one."""
    if not values:
        return None
    return sorted(values)[max(1, math.ceil(pct / 100 * len(values))) - 1]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(results: Sequence[CaseResult]) -> dict[str, float | bool | int | None]:
    """``None`` means "not measured", never "fine". A failed request counts as a miss, not as an absent case."""
    estimations = [r for r in results if r.kind == "estimation"]
    abstentions = [r for r in results if r.kind == "abstention"]
    latencies = [r.latency_ms for r in results]
    return {
        "within_range_rate": _mean([float(r.passed) for r in estimations]),
        "mean_absolute_error_hours": _mean([r.absolute_error for r in estimations if r.absolute_error is not None]),
        "abstention_correct": all(r.passed for r in abstentions) if abstentions else None,
        "citation_validity_rate": _mean([float(r.citations_valid) for r in results if r.citations_valid is not None]),
        "mean_latency_ms": _mean(latencies),
        "p95_latency_ms": percentile(latencies, 95),
        "cases_passed": sum(r.passed for r in results),
        "cases_total": len(results),
    }
