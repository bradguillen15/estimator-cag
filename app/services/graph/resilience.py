"""Retry, timeout and fallback of the graph's LLM / retrieval nodes (session 13 robustness; own design).

Mechanism, all native LangGraph (>= 1.2) per node, wired in ``build.py``:

1. ``timeout``: every attempt of a node is capped by ``GRAPH_NODE_TIMEOUT_SECONDS`` (a ``NodeTimeoutError`` raised by the
   runtime). It applies to async nodes, which all of ours are; the sync SDK calls run in ``asyncio.to_thread``, so a
   timed-out call stops being awaited but its worker thread finishes in the background (threads cannot be killed).
2. ``retry_policy``: exponential backoff (``GRAPH_RETRY_*``) that retries ONLY transient failures: ``LLMProviderError``,
   ``RetrievalError``, ``TimeoutError`` and ``NodeTimeoutError``. Anything else (a bug, a validation error) is not retried.
3. ``error_handler``: runs once, AFTER the retries are exhausted (or at once for a non-retryable error) and turns the final
   failure into a ``Command`` instead of an exception, so the request never crashes:

   * ``fallback_handler`` -> ``Command(goto="fallback", update={"errors": [...]})``; the ``fallback`` node ends the run with
     ``status = "needs_review"``.
   * ``degrade_task_handler`` (the per-task hours branch) -> the task becomes an UNMATCHED row plus an error, and the
     branch's normal edge continues to the join: one bad task neither aborts its siblings nor invents hours; the join
     flags it for recovery and the human sees the error at gate 2.
   * ``needs_review_handler`` (the session 14 supervisor agents) -> an error plus ``status = "needs_review"`` and a ``goto`` back to
     the supervisor, which finishes the run through the review gate.
   * ``keep_status_handler`` (the optional proposal) -> only an error is recorded: the human already validated the
     estimate, so a failed proposal must not downgrade its status.

Gate nodes use none of this: ``interrupt()`` is control flow, not a failure.
"""

from typing import Any, Protocol

import structlog
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.types import Command, RetryPolicy

from app.embedding_pipeline.schemas import TaskHoursEstimate
from app.exceptions import EstimationError, LLMProviderError, RetrievalError

log = structlog.get_logger()

TRANSIENT_ERRORS = (LLMProviderError, RetrievalError, TimeoutError, NodeTimeoutError)
FALLBACK_NODE = "fallback"
SUPERVISOR_NODE = "supervisor"


class RetryKnobs(Protocol):
    """The robustness fields ``retry_policy`` reads; ``GraphDeps`` and the supervisor's ``SupervisorDeps`` both carry them."""

    retry_max_attempts: int
    retry_initial_interval: float
    retry_jitter: bool


def retry_policy(deps: RetryKnobs) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=deps.retry_max_attempts,
        initial_interval=deps.retry_initial_interval,
        backoff_factor=2.0,
        max_interval=30.0,
        jitter=deps.retry_jitter,
        retry_on=TRANSIENT_ERRORS,
    )


def describe_error(error: NodeError) -> str:
    """The error line stored in the state: domain errors carry their (user-safe) message, others only their type."""
    exc = error.error
    detail = str(exc)[:200] if isinstance(exc, EstimationError | NodeTimeoutError) else ""
    return f"{error.node} failed: {type(exc).__name__}" + (f": {detail}" if detail else "")


def fallback_handler(state: Any, error: NodeError) -> Command[Any]:  # noqa: ARG001 - signature fixed by LangGraph
    log.error("graph_node_failed", node=error.node, error_type=type(error.error).__name__, error=str(error.error)[:200])
    return Command(goto=FALLBACK_NODE, update={"errors": [describe_error(error)]})


def keep_status_handler(state: Any, error: NodeError) -> Command[Any]:  # noqa: ARG001
    log.error("graph_node_failed", node=error.node, error_type=type(error.error).__name__, error=str(error.error)[:200])
    return Command(update={"errors": [describe_error(error)]})


def degrade_task_handler(state: dict[str, Any], error: NodeError) -> Command[Any]:
    """The hours branch's input is the ``Send`` argument: ``{"module", "task", "description"}``."""
    log.error("graph_node_failed", node=error.node, error_type=type(error.error).__name__, error=str(error.error)[:200])
    row = TaskHoursEstimate(module=state["module"], task=state["task"], has_match=False)
    message = f"{describe_error(error)} (task {state['module']} / {state['task']} left unmatched)"
    return Command(update={"task_hours": [row.model_dump()], "errors": [message]})


def needs_review_handler(state: Any, error: NodeError) -> Command[Any]:  # noqa: ARG001
    """Supervisor agents: record the error, mark the run ``needs_review`` and hand control back to the supervisor.

    The failed node wrote nothing, so its static return edge never fired: the ``goto`` is explicit. The router then finishes
    through the review gate once nothing legal is left (a failed agent is already in ``routing_history``, so it is never
    re-dispatched). The run therefore completes with its partial artifacts instead of crashing.
    """
    log.error("graph_node_failed", node=error.node, error_type=type(error.error).__name__, error=str(error.error)[:200])
    return Command(goto=SUPERVISOR_NODE, update={"errors": [describe_error(error)], "status": "needs_review"})


async def fallback(state: Any) -> dict[str, Any]:  # noqa: ARG001
    """End of the failure path: the run needs a human, and the error is already in ``errors``."""
    return {"status": "needs_review"}
