"""Loads and renders the versioned Jinja2 estimation prompts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from app.exceptions import PromptTemplateError
from app.schemas.critic import CriticIssue
from app.schemas.estimations import Audience, EstimationRequest
from app.schemas.sessions import HistoryMemory, ProjectMetadata, TurnPair

_PROMPTS_ROOT = Path(__file__).resolve().parent

# Active prompt version: the folder under estimation/ that requests are rendered with.
PROMPT_VERSION = "v3"


@lru_cache
def available_prompt_versions() -> tuple[str, ...]:
    """Versions discovered from the folders under ``estimation/`` (computed once)."""
    return tuple(sorted(p.name for p in (_PROMPTS_ROOT / "estimation").iterdir() if p.is_dir()))


def _build_environment(version_dir: Path) -> Environment:
    return Environment(
        loader=FileSystemLoader(version_dir),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


@lru_cache
def _environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "estimation" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown prompt version: {version!r}")
    return _build_environment(version_dir)


def _render(version: str, template: str, **context: object) -> str:
    try:
        return _environment(version).get_template(template).render(**context).strip()
    except TemplateNotFound as exc:
        raise PromptTemplateError(
            f"Missing template {exc.name!r} in estimation/{version}/"
        ) from exc


@lru_cache
def _system_prompt(
    version: str, detail_level: str, output_format: str, language: str, audience: str = ""
) -> str:
    # Never includes the description, so there are only a few variants per version. Rules and
    # examples come first and are identical for every request (the provider caches that prefix);
    # only the short trailing blocks (request.j2, language.j2, audience.j2) depend on these arguments.
    # ``audience`` is "" for the default tier: the variable is then not passed at all.
    return _render(
        version,
        "system.j2",
        detail_level=detail_level,
        output_format=output_format,
        language=language,
        **({"audience": audience} if audience else {}),
    )


def render_estimation_examples(version: str = PROMPT_VERSION) -> str:
    """Return the few-shot examples block exactly as it is injected into the system prompt."""
    return _render(version, "examples.j2")


def _system_prompt_with_metadata(
    version: str,
    detail_level: str,
    output_format: str,
    language: str,
    metadata: ProjectMetadata,
    history_memory: HistoryMemory | None = None,
    audience: str = "",
    critic_feedback: Sequence[CriticIssue] | None = None,
) -> str:
    # Not cached: the metadata changes on every session turn. The trailing blocks come last, so the
    # provider still caches the same static prefix as ``_system_prompt``. An empty memory is not
    # passed at all, which keeps the output identical to a prompt that never heard of it.
    context: dict[str, object] = {}
    if history_memory is not None and not history_memory.is_empty():
        context["history_memory"] = _neutralize(history_memory)
    if audience:
        context["audience"] = audience
    if critic_feedback:
        context["critic_feedback"] = _clean_feedback(critic_feedback)
    return _render(
        version,
        "system.j2",
        detail_level=detail_level,
        output_format=output_format,
        language=language,
        project_metadata=metadata,
        **context,
    )


_MEMORY_TAG_RE = re.compile(r"<(/?)\s*(conversation_summary|conversation_commitments|commitment|user|assistant)\b", re.IGNORECASE)


def _neutralize(memory: HistoryMemory) -> HistoryMemory:
    """Defuses text that would close the memory tags early (the content comes from user text)."""

    def clean(text: str) -> str:
        return _MEMORY_TAG_RE.sub(r"<\1 \2", text)

    return HistoryMemory(
        summary=clean(memory.summary),
        anchors=[TurnPair(user=clean(a.user), assistant=clean(a.assistant)) for a in memory.anchors],
    )


_CRITIC_TAG_RE = re.compile(r"<(/?)\s*(project_description|estimate_under_review)\b", re.IGNORECASE)
_FEEDBACK_TAG_RE = re.compile(r"<(/?)\s*(critic_feedback|issue)\b", re.IGNORECASE)


def _clean_feedback(issues: Sequence[CriticIssue]) -> list[CriticIssue]:
    # Messages come from an LLM that read user text, so tags that would close the block are defused.
    return [issue.model_copy(update={"message": _FEEDBACK_TAG_RE.sub(r"<\1 \2", issue.message)}) for issue in issues]


def _system_prompt_with_feedback(
    version: str,
    detail_level: str,
    output_format: str,
    language: str,
    issues: Sequence[CriticIssue],
    audience: str = "",
) -> str:
    # Not cached: the issues differ on every re-attempt. The block is trailing (prefix unchanged).
    cleaned = _clean_feedback(issues)
    return _render(
        version,
        "system.j2",
        detail_level=detail_level,
        output_format=output_format,
        language=language,
        critic_feedback=cleaned,
        **({"audience": audience} if audience else {}),
    )


def render_estimation_prompt(
    request: EstimationRequest,
    version: str = PROMPT_VERSION,
    project_metadata: ProjectMetadata | None = None,
    history_memory: HistoryMemory | None = None,
    critic_feedback: Sequence[CriticIssue] | None = None,
) -> tuple[str, str]:
    """Return ``(system, user)`` prompts ready for the LLM.

    Templates live under ``app/prompts/estimation/<version>/``. The system prompt ends with the
    instructions for the requested detail level and output format, and with an instruction to
    answer entirely in ``request.language``. Session requests pass ``project_metadata``: the
    system prompt then closes with a ``<project_metadata>`` block (empty tags on the first turn).
    ``history_memory`` (summary + anchors of the turns that left the window) adds one more trailing
    block, only when non-empty and only together with ``project_metadata``. ``critic_feedback``
    (the Critic's issues, critic-review re-attempts, stateless or session) adds a last trailing
    block, only when non-empty. ``request.audience`` (the resolved tier;
    see ``services/audience.py``) adds an ``audience`` block after the language one, unless it is
    ``default`` or unset. Versions whose ``system.j2`` predates a
    block ignore it.
    """
    user = _render(
        version,
        "user.j2",
        description=request.description.strip(),
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
    )
    parameters = (version, request.detail_level.value, request.output_format.value, request.language.value)
    # The default tier adds no block, so its prompt stays identical to one that never heard of tiers.
    audience = request.audience.value if request.audience not in (None, Audience.DEFAULT) else ""
    if project_metadata is None:
        if critic_feedback:
            return _system_prompt_with_feedback(*parameters, critic_feedback, audience), user
        return _system_prompt(*parameters, audience), user
    return (
        _system_prompt_with_metadata(*parameters, project_metadata, history_memory, audience, critic_feedback),
        user,
    )


# Version of the project-metadata extraction prompt (app/prompts/metadata/<version>/).
METADATA_PROMPT_VERSION = "v2"  # v2: facts written in the response language


@lru_cache
def _metadata_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "metadata" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown metadata prompt version: {version!r}")
    return _build_environment(version_dir)


def render_metadata_prompt(
    known: ProjectMetadata,
    description: str,
    estimate: str,
    language: str = "es",
    version: str = METADATA_PROMPT_VERSION,
) -> tuple[str, str]:
    """Return ``(system, user)`` prompts for the LLM that extracts ``ProjectMetadata`` as JSON.

    ``language`` is the conversation's response language: the free-text facts are written in it,
    so the project memory reads in the same language as the estimates.
    """
    environment = _metadata_environment(version)
    system = environment.get_template("system.j2").render(language=language).strip()
    user = (
        environment.get_template("user.j2")
        .render(known_facts=known.model_dump_json(), description=description.strip(), estimate=estimate.strip())
        .strip()
    )
    return system, user


# Version of the history-summary prompt (app/prompts/summary/<version>/).
SUMMARY_PROMPT_VERSION = "v1"
_MAX_SUMMARY_TURN_CHARS = 4_000  # per message handed to the summarizer


@lru_cache
def _summary_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "summary" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown summary prompt version: {version!r}")
    return _build_environment(version_dir)


def render_summary_prompt(
    previous_summary: str,
    turns: Sequence[TurnPair],
    language: str = "es",
    max_chars: int = 2_000,
    version: str = SUMMARY_PROMPT_VERSION,
) -> tuple[str, str]:
    """Return ``(system, user)`` prompts for the LLM that folds evicted turns into the running summary."""
    environment = _summary_environment(version)
    system = environment.get_template("system.j2").render(language=language, max_chars=max_chars).strip()
    clipped = [
        TurnPair(user=t.user[:_MAX_SUMMARY_TURN_CHARS], assistant=t.assistant[:_MAX_SUMMARY_TURN_CHARS])
        for t in turns
    ]
    user = environment.get_template("user.j2").render(previous_summary=previous_summary, turns=clipped).strip()
    return system, user


# Version of the Critic prompt (app/prompts/critic/<version>/).
CRITIC_PROMPT_VERSION = "v1"


@lru_cache
def _critic_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "critic" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown critic prompt version: {version!r}")
    return _build_environment(version_dir)


def render_critic_prompt(
    description: str, estimate: str, version: str = CRITIC_PROMPT_VERSION
) -> tuple[str, str]:
    """Return ``(system, user)`` prompts for the LLM that audits an estimate and answers with JSON."""
    environment = _critic_environment(version)
    system = environment.get_template("system.j2").render().strip()
    # Both texts come from users / an LLM: defuse tags that would close the template's blocks early.
    user = (
        environment.get_template("user.j2")
        .render(
            description=_CRITIC_TAG_RE.sub(r"<\1 \2", description.strip()),
            estimate=_CRITIC_TAG_RE.sub(r"<\1 \2", estimate.strip()),
        )
        .strip()
    )
    return system, user


# Default version of the RAG estimate prompt (app/prompts/rag/<version>/); the effective one is ``RAG_PROMPT_VERSION``.
RAG_PROMPT_VERSION = "v2"

_RAG_TAG_RE = re.compile(r"<(/?)\s*(project_description|sources)\b", re.IGNORECASE)


@lru_cache
def _rag_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "rag" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown RAG prompt version: {version!r}")
    return _build_environment(version_dir)


def render_rag_prompt(description: str, context_block: str, version: str = RAG_PROMPT_VERSION) -> tuple[str, str]:
    """Return ``(system, user)`` prompts for the structured RAG estimate.

    ``context_block`` is the already assembled ``<source>`` block. The description is user text: tags that would close
    the template's blocks early are defused.
    """
    environment = _rag_environment(version)
    system = environment.get_template("system.j2").render().strip()
    user = (
        environment.get_template("user.j2")
        .render(
            description=_RAG_TAG_RE.sub(r"<\1 \2", description.strip()),
            context_block=context_block,
        )
        .strip()
    )
    return system, user


# Version of the estimation agent prompts (app/prompts/agent/<version>/).
AGENT_PROMPT_VERSION = "v1"

_AGENT_TAG_RE = re.compile(r"<(/?)\s*transcript\b", re.IGNORECASE)


@lru_cache
def _agent_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "agent" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown agent prompt version: {version!r}")
    return _build_environment(version_dir)


def render_agent_prompt(transcript: str, version: str = AGENT_PROMPT_VERSION) -> tuple[str, str]:
    """Return ``(system, user)`` for the agent's first turn. Transcript tags that would close the block early are defused."""
    environment = _agent_environment(version)
    system = environment.get_template("system.j2").render().strip()
    user = environment.get_template("user.j2").render(transcript=_AGENT_TAG_RE.sub(r"<\1 transcript", transcript.strip())).strip()
    return system, user


def render_agent_final_instruction(version: str = AGENT_PROMPT_VERSION) -> str:
    """The user turn that asks the agent for its final structured estimate."""
    return _agent_environment(version).get_template("final.j2").render().strip()


_AGENT_TASKS_TAG_RE = re.compile(r"<(/?)\s*tasks\b", re.IGNORECASE)


def _with_persona(system: str, persona: str | None) -> str:
    """Operator instructions go after the fixed rules, under their own heading."""
    return f"{system}\n\n# Additional operator instructions\n{persona.strip()}" if persona and persona.strip() else system


def render_agent_structure_prompt(
    brief: str, persona: str | None = None, version: str = AGENT_PROMPT_VERSION
) -> tuple[str, str]:
    """``(system, user)`` of the structure phase (no tools). Brief tags that would close the block early are defused."""
    environment = _agent_environment(version)
    system = _with_persona(environment.get_template("structure_system.j2").render().strip(), persona)
    user = environment.get_template("structure_user.j2").render(brief=_AGENT_TAG_RE.sub(r"<\1 transcript", brief.strip()))
    return system, user.strip()


def render_agent_hours_prompt(
    tasks: list[dict[str, str | None]], persona: str | None = None, version: str = AGENT_PROMPT_VERSION
) -> tuple[str, str]:
    """``(system, user)`` of the hours recovery loop. Each task is one JSON line, so its text cannot break the block."""
    environment = _agent_environment(version)
    system = _with_persona(environment.get_template("hours_system.j2").render().strip(), persona)
    lines = [_AGENT_TASKS_TAG_RE.sub(r"<\1 tasks", json.dumps(task, ensure_ascii=False)) for task in tasks]
    return system, environment.get_template("hours_user.j2").render(tasks=lines).strip()


# Version of the estimation graph prompts (app/prompts/graph/<version>/): classifier, analysis and proposal agents.
GRAPH_PROMPT_VERSION = "v1"

_GRAPH_TAG_RE = re.compile(r"<(/?)\s*(transcript|estimate)\b", re.IGNORECASE)


@lru_cache
def _graph_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "graph" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown graph prompt version: {version!r}")
    return _build_environment(version_dir)


def _line(value: object) -> str:
    """One single-line, tag-defused string (model- or human-supplied text must not close the ``<estimate>`` block)."""
    return _GRAPH_TAG_RE.sub(r"<\1 \2", " ".join(str(value).split()))


def render_graph_classifier_prompt(transcript: str, version: str = GRAPH_PROMPT_VERSION) -> tuple[str, str]:
    """``(system, user)`` of the classifier agent. Transcript tags that would close the block early are defused."""
    environment = _graph_environment(version)
    system = environment.get_template("classifier_system.j2").render().strip()
    user = environment.get_template("classifier_user.j2").render(transcript=_GRAPH_TAG_RE.sub(r"<\1 \2", transcript.strip()))
    return system, user.strip()


def render_graph_analysis_prompt(estimate: Mapping[str, Any], version: str = GRAPH_PROMPT_VERSION) -> tuple[str, str]:
    """``(system, user)`` of the analysis agent: a compact digest of the estimate tree plus the deterministic ratio."""
    environment = _graph_environment(version)
    tasks = [
        {
            "module": _line(module.get("name")),
            "name": _line(task.get("name")),
            "hours": f"{task['estimated_hours']}h" if task.get("estimated_hours") is not None else "NO MATCH",
            "reliability": task.get("reliability"),
            "has_match": bool(task.get("has_match")),
            "range": _line(task["hours_range"]) if task.get("hours_range") else None,
        }
        for module in estimate.get("modules") or []
        for task in module.get("tasks") or []
    ]
    system = environment.get_template("analysis_system.j2").render().strip()
    user = environment.get_template("analysis_user.j2").render(
        total_hours=estimate.get("total_engineer_hours"),
        total_days=estimate.get("total_engineer_days"),
        ratio=estimate.get("grounded_task_ratio"),
        tasks=tasks,
    )
    return system, user.strip()


def render_graph_proposal_prompt(
    estimate: Mapping[str, Any], analysis_report: Mapping[str, Any] | None, version: str = GRAPH_PROMPT_VERSION
) -> tuple[str, str]:
    """``(system, user)`` of the proposal agent: per-module totals of the validated estimate and the report summary."""
    environment = _graph_environment(version)
    modules = [
        {
            "name": _line(module.get("name")),
            "tasks": len(module.get("tasks") or []),
            "hours": sum(t.get("estimated_hours") or 0 for t in module.get("tasks") or []),
        }
        for module in estimate.get("modules") or []
    ]
    system = environment.get_template("proposal_system.j2").render().strip()
    user = environment.get_template("proposal_user.j2").render(
        total_days=estimate.get("total_engineer_days"),
        total_hours=estimate.get("total_engineer_hours"),
        confidence=estimate.get("confidence"),
        summary=_line((analysis_report or {}).get("summary", "")),
        modules=modules,
    )
    return system, user.strip()


# Version of the session 14 supervisor prompts (app/prompts/supervisor/<version>/): router, extraction, classification.
SUPERVISOR_PROMPT_VERSION = "v1"

_SUPERVISOR_TAG_RE = re.compile(r"<(/?)\s*(transcript|requirements|facts)\b", re.IGNORECASE)


@lru_cache
def _supervisor_environment(version: str) -> Environment:
    version_dir = _PROMPTS_ROOT / "supervisor" / version
    if not version_dir.is_dir():
        raise PromptTemplateError(f"Unknown supervisor prompt version: {version!r}")
    return _build_environment(version_dir)


def _supervisor_line(value: object) -> str:
    """One single-line, tag-defused string: model-supplied text must not break out of its block."""
    return _SUPERVISOR_TAG_RE.sub(r"<\1 \2", " ".join(str(value).split()))


def render_supervisor_router_prompt(
    *,
    transcript_chars: int,
    requirements: int,
    component_names: Sequence[str],
    components: int,
    matches: int,
    covered: int,
    estimate_produced: bool,
    validation_run: bool,
    dispatched: Sequence[str],
    version: str = SUPERVISOR_PROMPT_VERSION,
) -> tuple[str, str]:
    """``(system, user)`` of the supervisor: a compact, factual digest of the state (never the transcript itself)."""
    environment = _supervisor_environment(version)
    system = environment.get_template("router_system.j2").render().strip()
    user = environment.get_template("router_user.j2").render(
        transcript_chars=transcript_chars,
        requirements=requirements,
        components=components,
        component_names=", ".join(_supervisor_line(name)[:60] for name in component_names[:6]) or "none",
        matches=matches,
        covered=covered,
        estimate_produced=estimate_produced,
        validation_run=validation_run,
        dispatched=", ".join(dispatched) or "none",
    )
    return system, user.strip()


def render_supervisor_extraction_prompt(transcript: str, version: str = SUPERVISOR_PROMPT_VERSION) -> tuple[str, str]:
    """``(system, user)`` of the requirements extraction call. Transcript tags that would close the block are defused."""
    environment = _supervisor_environment(version)
    system = environment.get_template("extract_system.j2").render().strip()
    user = environment.get_template("extract_user.j2").render(transcript=_SUPERVISOR_TAG_RE.sub(r"<\1 \2", transcript.strip()))
    return system, user.strip()


def render_supervisor_classification_prompt(requirements: Sequence[str], version: str = SUPERVISOR_PROMPT_VERSION) -> tuple[str, str]:
    """``(system, user)`` of the component classification call. Each requirement is one single-line, tag-defused bullet."""
    environment = _supervisor_environment(version)
    system = environment.get_template("classify_system.j2").render().strip()
    user = environment.get_template("classify_user.j2").render(requirements=[_supervisor_line(r) for r in requirements])
    return system, user.strip()


def render_supervisor_synthesis_prompt(
    *,
    low: float,
    high: float,
    spread: float,
    ratio: float,
    level: str,
    proposals: Sequence[Mapping[str, Any]],
    components: Sequence[Mapping[str, Any]],
    version: str = SUPERVISOR_PROMPT_VERSION,
) -> tuple[str, str]:
    """``(system, user)`` of the competition synthesizer: only numbers the arithmetic already produced plus component names."""
    environment = _supervisor_environment(version)
    system = environment.get_template("synthesize_system.j2").render().strip()
    user = environment.get_template("synthesize_user.j2").render(
        low=low,
        high=high,
        spread=spread,
        ratio=ratio,
        level=level,
        proposals=[{"stance": str(p.get("stance")), "total_hours": p.get("total_hours")} for p in proposals],
        components=[{**row, "name": _supervisor_line(row.get("name", "?"))[:80]} for row in components],
    )
    return system, user.strip()
