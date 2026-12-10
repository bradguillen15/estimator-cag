"""Failure mode 1: a supervisor that never converges (routing loop).

SYMPTOM: the run bounces requirements_extractor -> budget_searcher -> requirements_extractor -> ... and only stops when the step
budget forces a finish; ``routing_history`` shows the ping-pong and ends with a ``source == "limit"`` row.

CAUSE: the agents have static return edges to the supervisor (the graph is cyclic) and the router may re-choose an agent that
already acted. The legality guard is what forbids a revisit; without it any router, scripted or LLM, can oscillate.

FIX: ``guard=True`` adds the clause ``... and not already_ran(target, history)``, the same rule as ``supervisor.is_legal`` in the
app. "Already ran" is read from the routing history, never from whether an output channel is populated.

A standalone boil-down of the brakes in ``app/services/graph/supervisor/supervisor.py`` (budget, legality guard, fallback ladder).
"""

MAX_STEPS = 8  # SUPERVISOR_MAX_STEPS
ORDER = ["requirements_extractor", "budget_searcher"]  # two agents are enough to loop


def already_ran(agent: str, history: list[dict[str, str]]) -> bool:
    return any(row["next_agent"] == agent for row in history)


def inputs_ready(agent: str, history: list[dict[str, str]]) -> bool:
    return agent == "requirements_extractor" or (agent == "budget_searcher" and already_ran("requirements_extractor", history))


def is_legal(target: str, history: list[dict[str, str]], *, guard: bool) -> bool:
    if target == "finish":
        return True
    if target not in ORDER:
        return False
    if guard:
        return inputs_ready(target, history) and not already_ran(target, history)  # FIXED: no revisit
    return inputs_ready(target, history)  # BROKEN: the inputs exist, so a second visit looks legal


def fallback_next(history: list[dict[str, str]], *, guard: bool) -> str:
    return next((agent for agent in ORDER if is_legal(agent, history, guard=guard)), "finish")


def run_router(route_script: list[str], *, guard: bool, max_steps: int = MAX_STEPS) -> list[dict[str, str]]:
    """Drive a scripted router (it repeats ``route_script``) through the brakes and return its ``routing_history``."""
    history: list[dict[str, str]] = []
    for step in range(max_steps + 1):
        if step >= max_steps:  # brake 1: the step budget
            history.append({"step": str(step), "next_agent": "finish", "source": "limit"})
            break
        proposed = route_script[step % len(route_script)] if route_script else "finish"
        if is_legal(proposed, history, guard=guard):  # brake 2: the legality guard
            target, source = proposed, "llm"
        else:
            target, source = fallback_next(history, guard=guard), "fallback"
        history.append({"step": str(step), "next_agent": target, "source": source})
        if target == "finish":
            break
    return history


def main() -> None:
    pingpong = ["requirements_extractor", "budget_searcher"]
    for guard in (False, True):
        history = run_router(pingpong, guard=guard)
        print(f"guard={guard}: " + " -> ".join(f"{row['next_agent']}[{row['source']}]" for row in history))


if __name__ == "__main__":
    main()
