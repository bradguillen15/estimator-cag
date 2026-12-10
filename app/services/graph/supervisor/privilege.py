"""Least privilege over tools, plus the audit trail.

"Each agent only reaches its own tools" is a sentence until something enforces it. ``AGENT_PRIVILEGES`` is the declarative
allowlist and ``guarded_dispatch`` the only door to ``deps.tools``: it checks the table BEFORE executing and records every
attempt, allowed or denied, as a structlog event and as a contribution row.

* denied -> an error-level ``agent_privilege_denied`` log and a ``denied`` contribution; the tool is never executed. With
  ``SUPERVISOR_PRIVILEGE_STRICT`` it raises ``PrivilegeViolation`` instead of returning a ``privilege_denied`` envelope.
* allowed -> ``AgentTools.dispatch`` (which never raises), then an ``agent_action`` event with a sha256 args digest, a short
  args preview, the duration and the outcome (``ok``, or ``error`` when the tool answered ``{"error": ...}``).

Every ``agent_action`` carries the same key set, so a run replays from the log in order::

    jq -c 'select(.event == "agent_action" and .estimation_id == "<id>") | [.step, .agent, .tool, .outcome, .result_summary]'

The contribution is RETURNED, not written anywhere, so the agents stay pure ``state -> partial update`` functions and the
trail goes through the keyed reducer like any other channel.
"""

import hashlib
import json
from time import perf_counter
from typing import Any

import structlog

from app.services.graph.supervisor.deps import SupervisorDeps

log = structlog.get_logger()

AGENT_PRIVILEGES: dict[str, frozenset[str]] = {
    "supervisor": frozenset(),  # routes only: no tools keeps it a router rather than a fifth worker
    "requirements_extractor": frozenset(),  # pure reasoning over the transcript: no business tools by design
    "budget_searcher": frozenset({"search_budgets"}),
    "estimate_generator": frozenset({"calculate_estimate"}),
    "coherence_validator": frozenset({"validate_estimate"}),
}


class PrivilegeViolation(RuntimeError):
    """An agent attempted a tool outside its declared allowlist."""

    def __init__(self, agent: str, tool: str, allowed: frozenset[str]) -> None:
        self.agent, self.tool, self.allowed = agent, tool, allowed
        super().__init__(f"agent {agent!r} attempted tool {tool!r}; its declared privilege is {sorted(allowed) or 'NO tools'}")


def allowed_tools(agent: str) -> frozenset[str]:
    """The tools ``agent`` may call. An unknown agent has no privilege at all."""
    return AGENT_PRIVILEGES.get(agent, frozenset())


def args_sha256(args: dict[str, Any]) -> str:
    """Full sha256 of a tool call's canonical arguments (key order does not matter)."""
    return hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def args_digest(args: dict[str, Any]) -> str:
    """Short, stable fingerprint of a tool call's arguments (same arguments, same digest, whatever the key order)."""
    return args_sha256(args)[:12]


def _preview(args: dict[str, Any], limit: int) -> str:
    return json.dumps(args, sort_keys=True, default=str)[:limit]


def record_model_action(
    agent: str, action: str, *, step: int, summary: str, estimation_id: str | None = None, duration_ms: int | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Audit a MODEL-only action (no tool) and return its contribution row, so the tool-free agent is not invisible."""
    log.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        tool=None,
        action=action,
        outcome="ok",
        allowed=sorted(allowed_tools(agent)),
        model=model,
        result_summary=summary[:200],
        duration_ms=duration_ms,
    )
    return {
        "step": step,
        "agent": agent,
        "action": action,
        "tool": None,
        "outcome": "ok",
        "summary": summary[:200],
        "args_digest": None,
        "duration_ms": duration_ms,
    }


async def guarded_dispatch(
    deps: SupervisorDeps, agent: str, tool: str, args: dict[str, Any], *, step: int, estimation_id: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check privilege, execute, audit. Returns ``(result, contribution)``; never raises unless strict and denied."""
    started = perf_counter()
    digest = args_digest(args)
    allowed = allowed_tools(agent)
    action = f"tool:{tool}"

    if tool not in allowed:
        violation = PrivilegeViolation(agent, tool, allowed)
        log.error(
            "agent_privilege_denied",
            estimation_id=estimation_id,
            step=step,
            agent=agent,
            tool=tool,
            allowed=sorted(allowed),
            args_digest=digest,
            args_preview=_preview(args, deps.audit_args_preview_chars),
        )
        contribution = {
            "step": step,
            "agent": agent,
            "action": action,
            "tool": tool,
            "outcome": "denied",
            "summary": str(violation)[:200],
            "args_digest": digest,
            "duration_ms": int((perf_counter() - started) * 1000),
        }
        if deps.privilege_strict:
            raise violation
        return {"error": "privilege_denied", "summary": str(violation)}, contribution

    result = await deps.tools.dispatch(tool, args)
    outcome = "error" if result.get("error") else "ok"
    duration_ms = int((perf_counter() - started) * 1000)
    summary = str(result.get("summary") or result.get("error") or "")[:200]
    log.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        tool=tool,
        action=action,
        outcome=outcome,
        allowed=sorted(allowed),
        args_digest=digest,
        args_preview=_preview(args, deps.audit_args_preview_chars),
        result_summary=summary,
        duration_ms=duration_ms,
    )
    return result, {
        "step": step,
        "agent": agent,
        "action": action,
        "tool": tool,
        "outcome": outcome,
        "summary": summary,
        "args_digest": digest,
        "duration_ms": duration_ms,
    }
