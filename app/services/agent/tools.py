"""The agent's tools: flat strict Responses schemas plus their implementations.

* ``search_budgets`` wraps the injected retriever (``SemanticRetriever.search``: vector + cross-encoder rerank, config C
  of the RAG generator); it does not re-implement retrieval.
* ``calculate_estimate`` and ``validate_estimate`` are pure, deterministic arithmetic (no LLM).

The hours-recovery loop (session 12 live) has its own set (``HOURS_TOOL_SCHEMAS`` / ``TaskHoursTools``):
``search_historical_tasks`` over the injected task search, ``derive_task_hours`` (the SAME distance-weighted consensus as
the deterministic per-task path, injected) and ``validate_estimate``. The agent decides the search; the numbers stay
deterministic.

The Responses API schema is flat (``{"type": "function", "name": ...}``), and ``strict: true`` requires every property
in ``required`` (optionality is a nullable type) and ``additionalProperties: false`` at every object level. The
descriptions are all the model reads to decide when to use a tool.
"""

import statistics
from collections.abc import Callable
from typing import Any, Protocol

import structlog
from pydantic import ValidationError

from app.embedding_pipeline.schemas import SearchHit, SearchResponse
from app.services.agent.schemas import (
    CalculateEstimateArgs,
    DeriveTaskHoursArgs,
    SearchBudgetsArgs,
    ValidateEstimateArgs,
)

log = structlog.get_logger()

# Flat buffer added to every component's median reference: transparent, auditable.
CONTINGENCY_FACTOR = 0.15
_PREVIEW_CHARS = 200
_MAX_PLAUSIBLE_TOTAL_HOURS = 20_000


class BudgetRetriever(Protocol):
    async def search(self, *, query: str, k: int, mode: str | None = None, rerank: bool | None = None) -> SearchResponse: ...


class TaskSearch(Protocol):
    """Closest historical tasks for a free-text query (vector k-NN under the distance threshold, hours required)."""

    async def search(self, query: str) -> list[SearchHit]: ...


# ``[(hours, distance), ...] -> (hours, reliability, dispersion)``: the per-task path's consensus, injected by DI.
ConsensusFn = Callable[[list[tuple[int, float]]], tuple[int, float, float]]


SEARCH_BUDGETS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "search_budgets",
    "description": (
        "Search historical project budgets for work analogous to ONE component or requirement and return the closest "
        "items with their recorded effort in engineer-hours. Call it once per component you need to cost (for example "
        "once for the business backend, once for the mobile app); a focused, component-specific query works far better "
        "than the whole project. Each item has chunk_id, budget_id, sector, estimated_hours (may be null) and a text "
        "preview; use the estimated_hours values as reference_amounts for calculate_estimate and cite chunk_id."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Description of the single component, e.g. 'OAuth2 authentication backend with JWT'.",
            },
            "filters": {
                "type": ["object", "null"],
                "description": "Optional filters; pass null to search everything.",
                "properties": {
                    "sectors": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Keep only these client sectors, e.g. ['finance']. Prefer null: the corpus is small.",
                    },
                    "component_type": {
                        "type": ["string", "null"],
                        "description": "Hint about the kind of component, e.g. 'mobile app' (appended to the query).",
                    },
                },
                "required": ["sectors", "component_type"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "filters"],
        "additionalProperties": False,
    },
    "strict": True,
}

CALCULATE_ESTIMATE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "calculate_estimate",
    "description": (
        "Deterministically compute an effort estimate in engineer-hours from components and their historical reference "
        "amounts: per component the median of reference_amounts plus a fixed 15% contingency, then the sum as the "
        "total. Call it once you have reference amounts (from search_budgets) for every component. A component with an "
        "empty reference_amounts list is costed at 0 and flagged unbudgeted: search again for it. Pure arithmetic, no "
        "model involved, so the result is reproducible."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "components": {
                "type": "array",
                "description": "The components to cost.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Component name."},
                        "reference_amounts": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Historical engineer-hours of analogous work, from search_budgets.",
                        },
                    },
                    "required": ["name", "reference_amounts"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["components"],
        "additionalProperties": False,
    },
    "strict": True,
}

VALIDATE_ESTIMATE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "validate_estimate",
    "description": (
        "Sanity-check a finished estimate before answering. Flags components without a historical reference, "
        "components far outside the range of their references, a total that differs from the sum of the components, and "
        "non-positive or implausibly large totals. Call it as the LAST tool step and fix whatever it reports. "
        "Returns {ok, issues}."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "components": {
                "type": "array",
                "description": "The estimate's components with their final hours and references.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "estimated_hours": {"type": "number"},
                        "reference_amounts": {"type": "array", "items": {"type": "number"}},
                    },
                    "required": ["name", "estimated_hours", "reference_amounts"],
                    "additionalProperties": False,
                },
            },
            "total_hours": {"type": "number", "description": "The grand total in engineer-hours."},
        },
        "required": ["components", "total_hours"],
        "additionalProperties": False,
    },
    "strict": True,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [SEARCH_BUDGETS_TOOL, CALCULATE_ESTIMATE_TOOL, VALIDATE_ESTIMATE_TOOL]

SEARCH_TASKS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "search_historical_tasks",
    "description": (
        "Search the historical TASKS of past projects for work analogous to ONE task you are trying to cost, and return "
        "the matching tasks with their recorded effort in engineer-hours. Call it once per task you need to ground, with "
        "a focused, task-specific query; reformulate (different wording, synonyms, the underlying capability instead of "
        "the product name) when the first search finds nothing. Each item has chunk_id, budget_id, sector, "
        "estimated_hours, distance and a text preview; pass the estimated_hours and distance of the items you keep as "
        "the neighbors of derive_task_hours."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Description of the single task, e.g. 'OAuth2 authentication backend with JWT'.",
            },
            "filters": {
                "type": ["object", "null"],
                "description": "Optional filters; pass null to search everything.",
                "properties": {
                    "sectors": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Keep only these client sectors, e.g. ['finance']. Prefer null: the corpus is small.",
                    },
                },
                "required": ["sectors"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "filters"],
        "additionalProperties": False,
    },
    "strict": True,
}

DERIVE_TASK_HOURS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "derive_task_hours",
    "description": (
        "Deterministically derive the engineer-hours of ONE task from the historical analogs you found with "
        "search_historical_tasks: a distance-weighted consensus of the neighbors' hours (closer analogs count more) plus "
        "a 0..1 reliability score, the SAME arithmetic the standard pipeline uses. Pass the neighbors exactly as the "
        "search returned them (estimated_hours AND distance). Pure arithmetic, no model involved. If you found no usable "
        "analog, do NOT call it with an empty list: leave the task unresolved."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "module": {"type": "string", "description": "Module the task belongs to."},
            "task": {"type": "string", "description": "Task name, as given."},
            "neighbors": {
                "type": "array",
                "description": "Historical analogs from search_historical_tasks that anchor this task.",
                "items": {
                    "type": "object",
                    "properties": {
                        "estimated_hours": {"type": "integer", "description": "Recorded engineer-hours of the analog."},
                        "distance": {"type": "number", "description": "Cosine distance from the search (lower = closer)."},
                        "source_id": {"type": ["integer", "null"], "description": "chunk_id of the analog."},
                        "budget_id": {"type": ["string", "null"], "description": "Parent budget id, if any."},
                    },
                    "required": ["estimated_hours", "distance", "source_id", "budget_id"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["module", "task", "neighbors"],
        "additionalProperties": False,
    },
    "strict": True,
}

# The recovery loop's set; phase 1 (structure) uses no tools.
HOURS_TOOL_SCHEMAS: list[dict[str, Any]] = [SEARCH_TASKS_TOOL, DERIVE_TASK_HOURS_TOOL, VALIDATE_ESTIMATE_TOOL]


def calculate_estimate(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Cost each component (median reference + contingency) and total them. No reference = 0h, flagged."""
    args = CalculateEstimateArgs.model_validate(raw_args)
    breakdown: list[dict[str, Any]] = []
    total = 0.0
    for component in args.components:
        refs = component.reference_amounts
        hours = round(statistics.median(refs) * (1 + CONTINGENCY_FACTOR), 1) if refs else 0.0
        total += hours
        breakdown.append(
            {
                "name": component.name,
                "reference_count": len(refs),
                "estimated_hours": hours,
                "unbudgeted": not refs,
            }
        )
    total = round(total, 1)
    return {
        "components": breakdown,
        "total_hours": total,
        "contingency_factor": CONTINGENCY_FACTOR,
        "summary": f"total={total}h across {len(breakdown)} components "
        + "; ".join(f"{c['name']}={c['estimated_hours']}h" + (" (unbudgeted)" if c["unbudgeted"] else "") for c in breakdown),
    }


def derive_task_hours(raw_args: dict[str, Any], *, consensus_fn: ConsensusFn) -> dict[str, Any]:
    """Distance-weighted consensus over the analogs the agent gathered. No LLM; an empty list is a no-match, never 0h."""
    args = DeriveTaskHoursArgs.model_validate(raw_args)
    if not args.neighbors:
        return {
            "module": args.module,
            "task": args.task,
            "has_match": False,
            "summary": f"no neighbors supplied for {args.task!r}; task left unresolved",
        }
    hours, reliability, dispersion = consensus_fn([(n.estimated_hours, n.distance) for n in args.neighbors])
    return {
        "module": args.module,
        "task": args.task,
        "estimated_hours": hours,
        "reliability": reliability,
        "dispersion": dispersion,
        "has_match": True,
        "summary": f"{args.task!r}: {hours}h (reliability {reliability}) from {len(args.neighbors)} analogs",
    }


def validate_estimate(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Guardrails over a finished estimate. No LLM."""
    args = ValidateEstimateArgs.model_validate(raw_args)
    issues: list[str] = []
    component_sum = 0.0
    for component in args.components:
        component_sum += component.estimated_hours
        if not component.reference_amounts:
            issues.append(f"{component.name!r} has no historical reference (unbudgeted).")
            continue
        low, high = min(component.reference_amounts) * 0.5, max(component.reference_amounts) * 2.0
        if not low <= component.estimated_hours <= high:
            issues.append(
                f"{component.name!r} estimate {component.estimated_hours}h is outside the plausible range "
                f"[{round(low, 1)}, {round(high, 1)}]h implied by its references."
            )
    if args.total_hours <= 0:
        issues.append("Total hours is non-positive.")
    if abs(component_sum - args.total_hours) > 0.5:
        issues.append(f"Total {args.total_hours}h does not match the sum of components ({round(component_sum, 1)}h).")
    if args.total_hours > _MAX_PLAUSIBLE_TOTAL_HOURS:
        issues.append(f"Total {args.total_hours}h is implausibly large for one project.")
    return {
        "ok": not issues,
        "issues": issues,
        "summary": "estimate passed all guardrails" if not issues else f"{len(issues)} issue(s): " + " | ".join(issues),
    }


def _item(hit: SearchHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "budget_id": hit.metadata.get("budget_id"),
        "sector": hit.metadata.get("client_sector"),
        "estimated_hours": hit.metadata.get("estimated_hours"),
        "distance": None if hit.distance is None else round(hit.distance, 4),
        "preview": " ".join(hit.content.split())[:_PREVIEW_CHARS],
    }


class AgentTools:
    """Dispatches tool calls; owns the retriever the search tool wraps (injected, vector + rerank)."""

    def __init__(self, retriever: BudgetRetriever, *, search_k: int = 5) -> None:
        self._retriever = retriever
        self._search_k = search_k

    async def search_budgets(self, raw_args: dict[str, Any]) -> dict[str, Any]:
        args = SearchBudgetsArgs.model_validate(raw_args)
        filters = args.filters
        query = f"{args.query} ({filters.component_type})" if filters and filters.component_type else args.query
        response = await self._retriever.search(query=query, k=self._search_k, mode="vector", rerank=True)
        unfiltered = [_item(hit) for hit in response.results[: self._search_k]]
        items = unfiltered
        if filters and filters.sectors:
            wanted = {sector.lower() for sector in filters.sectors}
            items = [item for item in unfiltered if str(item["sector"] or "").lower() in wanted]
        hours = [item["estimated_hours"] for item in items if item["estimated_hours"] is not None]
        log.info("agent_tool_search_budgets", results=len(items))
        if items:
            summary = f"{len(items)} historical items for {args.query!r}; hours={hours}"
        elif unfiltered:
            # Tell the model why it is empty, so it drops the filter on the next call instead of rephrasing blindly.
            found = sorted({str(item["sector"]) for item in unfiltered if item["sector"]})
            summary = (
                f"no historical items in sectors {filters.sectors} for {args.query!r}; "  # type: ignore[union-attr]
                f"{len(unfiltered)} matches exist in sectors: {', '.join(found)}. "
                "Retry without the sector filter and use them as cross-sector references."
            )
        else:
            summary = f"no historical items for {args.query!r}"
        return {"items": items, "count": len(items), "summary": summary}

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Runs a tool. Never raises: unknown tools, bad arguments and tool failures come back as ``{"error": ...}``."""
        try:
            if name == "search_budgets":
                return await self.search_budgets(raw_args)
            if name == "calculate_estimate":
                return calculate_estimate(raw_args)
            if name == "validate_estimate":
                return validate_estimate(raw_args)
            return {"error": f"Unknown tool {name!r}. Available: search_budgets, calculate_estimate, validate_estimate."}
        except ValidationError as exc:
            return {"error": f"Invalid arguments for {name}: {exc.error_count()} problem(s): {exc.errors()[0]['msg']}"}
        except Exception as exc:  # noqa: BLE001 — a failing tool is an observation for the model, not a crash.
            log.warning("agent_tool_failed", tool=name, error_type=type(exc).__name__, error=str(exc)[:200])
            return {"error": f"{name} failed ({type(exc).__name__}). Try a different query or continue without it."}


class TaskHoursTools:
    """Dispatches the recovery loop's tool calls; owns the task search and the consensus function (both injected)."""

    def __init__(self, search: TaskSearch, consensus_fn: ConsensusFn) -> None:
        self._search = search
        self._consensus_fn = consensus_fn

    async def search_historical_tasks(self, raw_args: dict[str, Any]) -> dict[str, Any]:
        args = SearchBudgetsArgs.model_validate(raw_args)
        unfiltered = [_item(hit) for hit in await self._search.search(args.query)]
        sectors = args.filters.sectors if args.filters else None
        items = unfiltered
        if sectors:
            wanted = {sector.lower() for sector in sectors}
            items = [item for item in unfiltered if str(item["sector"] or "").lower() in wanted]
        hours = [item["estimated_hours"] for item in items]
        log.info("agent_tool_search_historical_tasks", results=len(items))
        if items:
            summary = f"{len(items)} historical tasks for {args.query!r}; hours={hours}"
        elif unfiltered:
            # Same steering as search_budgets: say why it is empty so the model drops the filter instead of rephrasing.
            found = sorted({str(item["sector"]) for item in unfiltered if item["sector"]})
            summary = (
                f"no historical tasks in sectors {sectors} for {args.query!r}; {len(unfiltered)} matches exist in "
                f"sectors: {', '.join(found)}. Retry without the sector filter and use them as cross-sector references."
            )
        else:
            summary = f"no historical tasks for {args.query!r}"
        return {"items": items, "count": len(items), "summary": summary}

    async def dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Never raises: unknown tools, bad arguments and tool failures come back as ``{"error": ...}``."""
        try:
            if name == "search_historical_tasks":
                return await self.search_historical_tasks(raw_args)
            if name == "derive_task_hours":
                return derive_task_hours(raw_args, consensus_fn=self._consensus_fn)
            if name == "validate_estimate":
                return validate_estimate(raw_args)
            return {"error": f"Unknown tool {name!r}. Available: search_historical_tasks, derive_task_hours, validate_estimate."}
        except ValidationError as exc:
            return {"error": f"Invalid arguments for {name}: {exc.error_count()} problem(s): {exc.errors()[0]['msg']}"}
        except Exception as exc:  # noqa: BLE001 — a failing tool is an observation for the model, not a crash.
            log.warning("agent_tool_failed", tool=name, error_type=type(exc).__name__, error=str(exc)[:200])
            return {"error": f"{name} failed ({type(exc).__name__}). Try a different query or continue without it."}
