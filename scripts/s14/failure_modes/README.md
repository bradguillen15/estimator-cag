# Session 14 failure modes

The three mistakes that show up most when a supervisor with a human gate is first wired. Each script is a minimal,
self-contained reproduction (no LLM, no database, no network): it shows the symptom by default and the one-line fix next to
it. They are teaching artifacts, not application code; `tests/test_supervisor_failure_modes.py` pins both the broken and the
fixed behaviour.

| # | Script | Symptom | Fix |
|---|--------|---------|-----|
| 1 | `routing_no_converge.py` | The router ping-pongs between two agents; only the step budget stops it and `routing_history` ends with a `limit` row. | Keep the legality guard: refuse an agent that already ran (`guard=True`; in the app, `supervisor.is_legal`). |
| 2 | `state_clobber.py` | Two parallel writes to one channel: LangGraph refuses (`InvalidUpdateError`), or, re-entered sequentially, one row is silently replaced. | Give the channel a reducer: `Annotated[list[dict], operator.add]` (in the app, the keyed reducers of `state.py`). |
| 3 | `interrupt_no_resume.py` | `interrupt()` pauses, the resume "succeeds" but the paused run stays paused: the resume went to another `thread_id`. | Derive the thread id the same way on start and resume: `f"s14:{estimation_id}"` (see `routers/supervisor_estimations.py`). |

Run one (prints the broken and the fixed behaviour):

```bash
PYTHONPATH=. uv run python scripts/s14/failure_modes/routing_no_converge.py
PYTHONPATH=. uv run python scripts/s14/failure_modes/state_clobber.py
PYTHONPATH=. uv run python scripts/s14/failure_modes/interrupt_no_resume.py
```
