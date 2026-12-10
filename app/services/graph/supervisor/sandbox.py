"""Agent-level sandbox for WRITES (session 14 live): grants with a risk dimension, a pure guard, an audited execution.

``privilege.py`` already enforces least privilege over the READ tools. This module extends it to the one place it really
bites, an agent that can WRITE, with three deterministic layers in plain Python. There is no process isolation, OS sandbox or
secret management here (session 15): "sandboxing" at this level is privilege + argument validation + audit.

1. GRANTS with RISK. ``AGENT_TOOL_GRANTS`` = the read table plus the write-capable ``persistence_agent``; ``TOOL_RISK`` classes
   every tool READ / WRITE / IRREVERSIBLE. ``verify_tool_grants`` runs when the graph is built and raises
   ``GrantVerificationError`` if a grant names a tool with no declared risk or no implementation, so a misconfiguration is a
   startup failure, never a runtime surprise.
2. VALIDATION before execution. ``guard_action`` is pure: allowlisted tool, allowlisted argument keys, the action's
   ``estimation_id`` (and the one inside the arguments) equal to the run in progress (one run can never write another run's
   estimate), and, for an IRREVERSIBLE tool, a recorded human approval. Without it the write is DEFERRED: the gate's pause is
   what authorizes it, a rejected estimate is never saved.
3. AUDIT of every intent, the denied and the deferred included: ``execute_guarded`` logs ``agent_privilege_denied`` /
   ``agent_action_deferred`` / ``agent_action`` with a redacted args preview and the full sha256 of the arguments, and RETURNS
   the contribution row (the agent stays a pure ``state -> partial update`` function).

The write target is the ``EstimateStore`` Protocol of ``store.py`` (injected through ``SupervisorDeps``).
"""

import enum
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import structlog

from app.services.graph.supervisor.privilege import AGENT_PRIVILEGES, args_digest, args_sha256
from app.services.graph.supervisor.store import EstimateStore

log = structlog.get_logger()

SAVE_ESTIMATE_TOOL = "save_estimate"
PERSISTENCE_AGENT = "persistence_agent"
_APPROVING_DECISIONS = frozenset({"approve", "adjust"})  # an adjust is the reviewer signing off an edited estimate


class ToolRisk(enum.StrEnum):
    """How much damage a tool can do when it is called wrongly."""

    READ = "read"  # no side effects
    WRITE = "write"  # mutates state that can be corrected
    IRREVERSIBLE = "irreversible"  # commits something with no cheap undo


# Every tool an agent may be granted, with its risk. ``verify_tool_grants`` rejects a grant missing from this table.
TOOL_RISK: dict[str, ToolRisk] = {
    "search_budgets": ToolRisk.READ,
    "calculate_estimate": ToolRisk.READ,
    "validate_estimate": ToolRisk.READ,
    SAVE_ESTIMATE_TOOL: ToolRisk.IRREVERSIBLE,
}

# The tools that have an implementation behind them (the session 12 ``AgentTools`` and the store-backed save).
IMPLEMENTED_TOOLS: frozenset[str] = frozenset({"search_budgets", "calculate_estimate", "validate_estimate", SAVE_ESTIMATE_TOOL})

# The write lives in its OWN agent: the four read agents cannot save even by accident, the capability is not in their row.
AGENT_TOOL_GRANTS: dict[str, frozenset[str]] = {**AGENT_PRIVILEGES, PERSISTENCE_AGENT: frozenset({SAVE_ESTIMATE_TOOL})}

# Argument keys each write tool accepts; anything else is refused before execution.
_ALLOWED_ARGS: dict[str, frozenset[str]] = {SAVE_ESTIMATE_TOOL: frozenset({"estimation_id", "estimate"})}

# Argument keys whose value is free text and must never be echoed into the audit preview.
_SENSITIVE_KEYS = frozenset({"transcript", "note", "content", "body", "reasoning"})


class GrantVerificationError(RuntimeError):
    """A tool grant names a tool with no declared risk or no implementation."""


def verify_tool_grants(
    grants: dict[str, frozenset[str]] | None = None, known_tools: frozenset[str] | set[str] | None = None
) -> None:
    """Fail fast when the grant table is inconsistent. Called by ``build_supervisor_graph``."""
    table = AGENT_TOOL_GRANTS if grants is None else grants
    known = IMPLEMENTED_TOOLS if known_tools is None else known_tools
    for agent, tools in table.items():
        for tool in sorted(tools):
            if tool not in TOOL_RISK:
                raise GrantVerificationError(f"agent {agent!r} is granted tool {tool!r}, which has no declared ToolRisk")
            if tool not in known:
                raise GrantVerificationError(f"agent {agent!r} is granted tool {tool!r}, which is not an implemented tool ({sorted(known)})")


@dataclass(frozen=True)
class ActionRequest:
    """A requested tool action, carrying the run it claims to belong to."""

    agent: str
    tool: str
    args: dict[str, Any]
    estimation_id: str | None
    step: int


@dataclass(frozen=True)
class GuardDecision:
    """The guard's verdict. ``requires_human_approval``: allowed in principle but not yet authorized by a person."""

    allowed: bool
    requires_human_approval: bool = False
    reason: str = ""
    risk: ToolRisk | None = None
    redacted_args: dict[str, Any] = field(default_factory=dict)


def redact_args(args: Any) -> dict[str, Any]:
    """Audit-safe view of the arguments: free text masked, long strings and nested payloads summarised, never raised on."""
    if not isinstance(args, dict):
        return {}
    redacted: dict[str, Any] = {}
    for key, value in args.items():
        if key in _SENSITIVE_KEYS:
            redacted[key] = "<redacted>"
        elif isinstance(value, dict):
            redacted[key] = f"<object: {len(value)} keys>"
        elif isinstance(value, list):
            redacted[key] = f"<list: {len(value)} items>"
        elif isinstance(value, str) and len(value) > 80:
            redacted[key] = value[:77] + "..."
        else:
            redacted[key] = value
    return redacted


def human_approved(state: dict[str, Any]) -> bool:
    """Whether a person signed this run off at the gate (approve, or adjust: an edited estimate the reviewer accepted)."""
    return (state.get("human_decision") or {}).get("decision") in _APPROVING_DECISIONS


def guard_action(req: ActionRequest, state: dict[str, Any], *, grants: dict[str, frozenset[str]] | None = None) -> GuardDecision:
    """Decide whether ``req`` may execute. Pure: privilege, arguments, tenancy, then irreversibility, in that order."""
    table = AGENT_TOOL_GRANTS if grants is None else grants
    risk = TOOL_RISK.get(req.tool)
    redacted = redact_args(req.args)

    def deny(reason: str) -> GuardDecision:
        return GuardDecision(allowed=False, reason=reason, risk=risk, redacted_args=redacted)

    granted = table.get(req.agent, frozenset())
    if req.tool not in granted:
        return deny(f"agent {req.agent!r} is not granted tool {req.tool!r} (granted: {sorted(granted) or 'none'})")
    if not isinstance(req.args, dict):
        return deny("arguments must be an object")
    extra = sorted(set(req.args) - _ALLOWED_ARGS.get(req.tool, frozenset()))
    if extra:
        return deny(f"unexpected argument(s) {extra} for {req.tool!r}")

    run_id = state.get("estimation_id")
    if req.estimation_id != run_id:
        return deny(f"action estimation_id {req.estimation_id!r} does not match the current run {run_id!r}")
    if req.args.get("estimation_id") != run_id:
        return deny(f"argument estimation_id {req.args.get('estimation_id')!r} does not match the current run {run_id!r}")

    if req.tool == SAVE_ESTIMATE_TOOL:
        estimate = req.args.get("estimate")
        if not isinstance(estimate, dict) or not estimate.get("components"):
            return deny("save_estimate requires an 'estimate' object with components")

    if risk is ToolRisk.IRREVERSIBLE and not human_approved(state):
        return GuardDecision(
            allowed=True,
            requires_human_approval=True,
            reason="irreversible action needs a recorded human approval; deferred",
            risk=risk,
            redacted_args=redacted,
        )
    return GuardDecision(allowed=True, reason="ok", risk=risk, redacted_args=redacted)


async def execute_guarded(
    req: ActionRequest, state: dict[str, Any], store: EstimateStore, *, preview_chars: int = 200
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Guard, execute when cleared, audit. Returns ``(envelope, contribution)`` and never raises.

    Every intent leaves a log event (denied, deferred or executed), so a run's writes can be rebuilt from the log alone.
    """
    started = perf_counter()
    raw_args = req.args if isinstance(req.args, dict) else {}
    digest, full_digest = args_digest(raw_args), args_sha256(raw_args)
    decision = guard_action(req, state)
    preview = str(decision.redacted_args)[:preview_chars]
    action = f"tool:{req.tool}"

    def contribution(outcome: str, summary: str) -> dict[str, Any]:
        return {
            "step": req.step,
            "agent": req.agent,
            "action": action,
            "tool": req.tool,
            "outcome": outcome,
            "summary": summary[:200],
            "args_digest": digest,
            "duration_ms": int((perf_counter() - started) * 1000),
        }

    common = {
        "estimation_id": req.estimation_id,
        "step": req.step,
        "agent": req.agent,
        "tool": req.tool,
        "risk": str(decision.risk) if decision.risk else None,
        "args_sha256": full_digest,
        "args_preview": preview,
    }
    if not decision.allowed:
        log.error("agent_privilege_denied", reason=decision.reason, **common)
        return {"ok": False, "error": "denied", "summary": decision.reason}, contribution("denied", decision.reason)
    if decision.requires_human_approval:
        log.warning("agent_action_deferred", reason=decision.reason, **common)
        return {"ok": False, "error": "awaiting_human_approval", "summary": decision.reason}, contribution("deferred", decision.reason)

    try:
        result = await store.save(str(req.args["estimation_id"]), req.args["estimate"])
    except Exception as exc:  # noqa: BLE001 - a failed write must not kill the run; it is audited as an error.
        result = {"ok": False, "error": type(exc).__name__, "summary": "the store failed to save the estimate"}
    outcome = "ok" if result.get("ok") else "error"
    summary = str(result.get("summary") or result.get("error") or "")
    log.info("agent_action", action=action, outcome=outcome, result_summary=summary[:200], **common)
    return result, contribution(outcome, summary)
