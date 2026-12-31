"""Pure helpers of the graph's estimate (no I/O, no LLM): structure -> modules, rows -> estimate, human overrides.

Hours are engineer-HOURS everywhere; the headline is also expressed in engineer-DAYS (one working day = 8 hours). A task
is *grounded* when its ``estimated_hours`` is not ``None``: a human who fills a previously unmatched task at gate 2
grounds it. The totals live in ``recompute_estimate_totals`` only, so ``build_estimate`` and the override path agree.

The estimate shape::

    {"modules": [{"name", "tasks": [{"name", "description", "estimated_hours", "reliability", "has_match", "hours_range"}]}],
     "total_engineer_hours", "total_engineer_days", "grounded_task_ratio", "confidence"}
"""

import math
from typing import Any

HOURS_PER_DAY = 8.0


def modules_from_structure(structure: dict[str, Any] | None) -> list[dict[str, Any]]:
    """``AgentStructure`` dump -> ``[{"name", "tasks": [{"name", "description"}]}]`` (tasks without a name are dropped)."""
    modules: list[dict[str, Any]] = []
    for module in (structure or {}).get("modules") or []:
        modules.append(
            {
                "name": module.get("name"),
                "tasks": [
                    {"name": task.get("name"), "description": task.get("description")}
                    for task in module.get("tasks") or []
                    if task.get("name")
                ],
            }
        )
    return modules


def with_unique_task_names(modules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Hours are matched by ``(module, task)``: a repeated name gets a number so it keeps its own hours."""
    taken = {(module.get("name"), task.get("name")) for module in modules for task in module.get("tasks") or []}
    used: set[tuple[Any, Any]] = set()
    out: list[dict[str, Any]] = []
    for module in modules:
        tasks = []
        for task in module.get("tasks") or []:
            name, number = task.get("name"), 1
            while (module.get("name"), name) in used or (number > 1 and (module.get("name"), name) in taken):
                number += 1
                name = f"{task.get('name')} ({number})"
            used.add((module.get("name"), name))
            tasks.append(task if number == 1 else {**task, "name": name})
        out.append({**module, "tasks": tasks})
    return out


def recompute_estimate_totals(modules: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The four headline numbers derived from a module -> task tree's ``estimated_hours``."""
    total_hours = 0.0
    grounded = 0
    total_tasks = 0
    for module in modules or []:
        for task in module.get("tasks") or []:
            total_tasks += 1
            hours = task.get("estimated_hours")
            if hours is not None:
                total_hours += hours
                grounded += 1
    if total_tasks and grounded == total_tasks:
        confidence = "high"
    elif grounded == 0:
        confidence = "low"
    else:
        confidence = "medium"
    return {
        "total_engineer_hours": round(total_hours, 1),
        "total_engineer_days": max(1, math.floor(total_hours / HOURS_PER_DAY + 0.5)) if total_hours else 0,
        "grounded_task_ratio": round(grounded / total_tasks, 3) if total_tasks else 0.0,
        "confidence": confidence,
    }


def build_estimate(approved_modules: list[dict[str, Any]], task_hours: list[dict[str, Any]]) -> dict[str, Any]:
    """Graft each task's hours (matched by ``(module, task)``) onto the human-approved tree and sum the totals.

    A task with no row or no match keeps ``estimated_hours=None``: it is never given an invented number.
    """
    by_key = {(row.get("module"), row.get("task")): row for row in task_hours}
    modules: list[dict[str, Any]] = []
    for module in approved_modules:
        tasks: list[dict[str, Any]] = []
        for task in module.get("tasks") or []:
            row = by_key.get((module.get("name"), task.get("name")))
            tasks.append(
                {
                    "name": task.get("name"),
                    "description": task.get("description"),
                    "estimated_hours": row.get("estimated_hours") if row else None,
                    "reliability": row.get("reliability") if row else None,
                    "has_match": bool(row and row.get("has_match")),
                    "hours_range": row.get("hours_range") if row else None,
                }
            )
        modules.append({"name": module.get("name"), "tasks": tasks})
    return {"modules": modules, **recompute_estimate_totals(modules)}


def apply_overrides(estimate: dict[str, Any] | None, overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge the human's ``estimate_overrides`` over the estimate, then re-derive the totals from the tree.

    The merge is shallow, so an edited ``modules`` list replaces the whole tree; the totals (hours, days, ratio,
    confidence) are always recomputed from the resulting tree so they cannot disagree with the hours the human set.
    """
    merged = {**(estimate or {}), **(overrides or {})}
    if merged.get("modules"):
        merged = {**merged, **recompute_estimate_totals(merged["modules"])}
    return merged


def grounded_ratio(estimate: dict[str, Any] | None) -> float:
    """The deterministic grounded-task ratio of an estimate (the analysis report's headline number)."""
    return recompute_estimate_totals((estimate or {}).get("modules"))["grounded_task_ratio"]
