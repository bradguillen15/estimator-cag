"""Estimation use case.

Pipeline (input guardrails run earlier, in ``prepare``): exact cache -> semantic cache -> LLM ->
output check -> store. Only answers that completed and passed the output check are cached.

Session turns (``prepare_session_turn`` + ``generate_for_session``) skip both caches: their
prompt also carries the session's history and project metadata, which the cache key does not
cover, so a hit could replay an answer built on another conversation. After the answer, the turn
is added to the history window, turns that overflow it are compressed (anchors kept verbatim,
the rest folded into a summary) and the metadata is updated for the next turn.

Every path resolves the audience tier first (``services/audience.py``) and carries it on the
request, so the prompt block and both cache keys see the same tier. A non-default tier changes the
exact key and the semantic bucket, so two tiers never share an answer.

``generate_with_critic`` (critic review loop) also skips both caches and delegates the loop to ``ReviewLoop``.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter

import structlog

from app.prompts.loader import PROMPT_VERSION, render_estimation_examples, render_estimation_prompt
from app.schemas.estimations import EstimationRequest
from app.schemas.sessions import TurnObservation
from app.services.audience import AudienceResolution, resolve_audience
from app.services.review_loop import ReviewLoop, ReviewLoopResult
from app.services.cache.base import CachedAnswer, NoOpCache, ResponseCache, make_cache_key
from app.services.cache.semantic import NoOpSemanticCache, SemanticCache, SemanticLookup
from app.services.attachments import Attachment, build_description, display_name
from app.schemas.critic import CriticFeedback, CriticIssue, CriticVerdict
from app.services.critic import Critic
from app.services.guardrails.input import InputGuardrails, redact_pii
from app.services.guardrails.output import check_estimation_output
from app.services.llm.base import (
    EstimationLLMProvider,
    GenerationMetrics,
    UsageTotals,
    complete_messages_tracked,
)
from app.services.history_compression import HistoryCompressor
from app.services.metadata_extractor import MetadataExtractor
from app.services.sessions import Session, TurnRecord
from app.services.summarizer import ConversationSummarizer

__all__ = ["PROMPT_VERSION", "EstimationService", "SessionTurn"]

logger = structlog.get_logger()


@dataclass(frozen=True)
class SessionTurn:
    """A prepared session request.

    ``request.description`` is what the LLM sees this turn (transcript + attachment text, after the
    guardrails). ``history_description`` is what the history keeps: the transcript plus a reference
    to the attachments, not their text, so the replayed window stays cheap. Facts taken from the
    attachments survive through ``project_metadata``.
    """

    request: EstimationRequest
    history_description: str
    display_description: str  # the transcript as typed (redacted), without attachment text
    attachment_names: tuple[str, ...] = ()
    attachments_chars: int = 0  # raw extracted attachment text, before the guardrails


class EstimationService:
    def __init__(
        self,
        provider: EstimationLLMProvider,
        guardrails: InputGuardrails | None = None,
        cache: ResponseCache | None = None,
        cache_models: Sequence[str] | None = None,
        semantic_cache: SemanticCache | None = None,
        metadata_extractor: MetadataExtractor | None = None,
        history_compressor: HistoryCompressor | None = None,
        critic: Critic | None = None,
        review_loop: ReviewLoop | None = None,
    ) -> None:
        self._provider = provider
        self._critic = critic or Critic(provider)
        self._review_loop = review_loop or ReviewLoop()
        self._history_compressor = history_compressor or HistoryCompressor(ConversationSummarizer(provider))
        self._metadata_extractor = metadata_extractor or MetadataExtractor(provider)
        self._guardrails = guardrails or InputGuardrails()
        self._cache = cache if cache is not None else NoOpCache()
        self._semantic = semantic_cache if semantic_cache is not None else NoOpSemanticCache()
        # Part of the cache key: changing the configured model list must not serve old answers.
        self._cache_models = tuple(cache_models) if cache_models else (provider.model,)

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def model(self) -> str:
        return self._provider.model

    def context_examples(self, prompt_version: str = PROMPT_VERSION) -> str:
        """CAG examples the model receives in the system prompt (Markdown)."""
        return render_estimation_examples(prompt_version)

    @staticmethod
    def resolve_audience(request: EstimationRequest, session: Session | None = None) -> AudienceResolution:
        """Tier and rule for a prepared request (pure regexes, so cheap to call more than once)."""
        return resolve_audience(request.description, request.audience, session.metadata if session else None)

    @classmethod
    def _with_audience(cls, request: EstimationRequest, session: Session | None = None) -> EstimationRequest:
        """The request carrying the *resolved* tier: prompts and both cache keys read it from there."""
        return request.model_copy(update={"audience": cls.resolve_audience(request, session).audience})

    def prepare(self, request: EstimationRequest) -> EstimationRequest:
        """Runs the input guardrails; returns the request with the sanitized description.

        Raises ``InputRejectedError``. Call it before ``generate``/``generate_stream``, which expect
        an already prepared request.
        """
        safe_description = self._guardrails.check(request.description)
        return request.model_copy(update={"description": safe_description})

    def prepare_session_turn(self, request: EstimationRequest, attachments: Sequence[Attachment]) -> SessionTurn:
        """Appends the attachment text to the transcript and runs the guardrails on the whole of it.

        Raises ``AttachmentError`` or ``InputRejectedError``. An instruction hidden in an attachment
        is rejected like one in the transcript.
        """
        description, attachments_chars = build_description(request.description, attachments)
        safe_description = self._guardrails.check(description)
        history_description = display_description = safe_description
        names = tuple(redact_pii(display_name(attachment.filename))[0] for attachment in attachments)
        if attachments:
            # The transcript was already checked as part of the whole; only redact it again.
            display_description = redact_pii(request.description)[0]
            history_description = f"{display_description}\n\n[attachments: {', '.join(names)}]"
        return SessionTurn(
            request=request.model_copy(update={"description": safe_description}),
            history_description=history_description,
            display_description=display_description,
            attachment_names=names,
            attachments_chars=attachments_chars,
        )

    def generate(
        self,
        request: EstimationRequest,
        prompt_version: str = PROMPT_VERSION,
        metrics: GenerationMetrics | None = None,
    ) -> str:
        """Returns the estimate; ``metrics.cache_hit`` is set when it came from a cache."""
        request = self._with_audience(request)
        key = make_cache_key(request, prompt_version, self._cache_models)
        cached = self._cache.get(key)
        if cached is not None:
            if metrics is not None:
                metrics.cache_hit = True
            return cached.text

        semantic = self._semantic.lookup(request, prompt_version)
        if semantic.answer is not None:
            if metrics is not None:
                metrics.cache_hit = True
            return semantic.answer.text

        system, user = render_estimation_prompt(request, prompt_version)
        text = self._provider.complete(system, user)
        if self._passes_output_check(request, text, prompt_version):
            self._store(key, semantic, CachedAnswer(text=text))
        return text

    def generate_with_critic(self, request: EstimationRequest, prompt_version: str = PROMPT_VERSION) -> ReviewLoopResult:
        """Critic review loop: the estimate is audited and regenerated until accepted or out of budget.

        Expects a prepared request. Both caches are bypassed: the result depends on the Critic's
        judgement of each attempt, and a cache hit would skip the very loop the caller asked for. The
        output check runs on the final answer only (logged, as on ``generate``).
        """

        request = self._with_audience(request)

        def actor(feedback: CriticFeedback | None) -> str:
            issues = feedback.issues if feedback else None
            system, user = render_estimation_prompt(request, prompt_version, critic_feedback=issues)
            return self._provider.complete(system, user)

        result = self._review_loop.run(actor, lambda estimate: self._critic.review(request.description, estimate))
        self._passes_output_check(request, result.estimate, prompt_version)
        return result

    def generate_for_session(
        self,
        turn: SessionTurn,
        session: Session,
        prompt_version: str = PROMPT_VERSION,
    ) -> str:
        """One session turn: the history window + the new message, then update history and metadata.

        The system prompt is rebuilt every turn from the current ``project_metadata`` and the memory
        of the turns that left the window. No caching (see the module docstring). A failed metadata
        extraction or summary keeps the old facts / summary.
        """
        started_at = perf_counter()
        usage = UsageTotals()
        request = self._begin_session_turn(turn, session)
        messages = self._session_messages(request, session, prompt_version)
        text = complete_messages_tracked(self._provider, messages, usage)
        self._record_session_turn(turn, request, session, text, prompt_version, usage=usage, started_at=started_at)
        return text

    def generate_for_session_with_critic(
        self,
        turn: SessionTurn,
        session: Session,
        prompt_version: str = PROMPT_VERSION,
    ) -> ReviewLoopResult:
        """Critic review loop on a session turn; only the final estimate is recorded, as a normal turn.

        The actor sends what ``generate_for_session`` would (current memory, history window and
        message), plus the ``critic_feedback`` block on retries. The session is not touched until the
        loop ends, so every attempt sees the same history. Caches are bypassed, as for a session turn.
        """
        started_at = perf_counter()
        usage = UsageTotals()
        request = self._begin_session_turn(turn, session)

        def actor(feedback: CriticFeedback | None) -> str:
            issues = feedback.issues if feedback else None
            messages = self._session_messages(request, session, prompt_version, issues)
            return complete_messages_tracked(self._provider, messages, usage)

        result = self._review_loop.run(
            actor, lambda estimate: self._critic.review(request.description, estimate, usage)
        )
        self._record_session_turn(
            turn,
            request,
            session,
            result.estimate,
            prompt_version,
            result.final_verdict,
            usage=usage,
            started_at=started_at,
        )
        return result

    def _begin_session_turn(self, turn: SessionTurn, session: Session) -> EstimationRequest:
        """The turn's request carrying the resolved tier, which is also stored on the session."""
        resolution = self.resolve_audience(turn.request, session)
        session.last_audience, session.last_audience_rule = resolution.audience, resolution.rule
        return turn.request.model_copy(update={"audience": resolution.audience})

    @staticmethod
    def _session_messages(
        request: EstimationRequest,
        session: Session,
        prompt_version: str,
        critic_feedback: Sequence[CriticIssue] | None = None,
    ) -> list[dict[str, str]]:
        system, user = render_estimation_prompt(
            request,
            prompt_version,
            project_metadata=session.metadata,
            history_memory=session.history.memory,
            critic_feedback=critic_feedback,
        )
        return [*session.history.to_messages_list(system), {"role": "user", "content": user}]

    def _record_session_turn(
        self,
        turn: SessionTurn,
        request: EstimationRequest,
        session: Session,
        text: str,
        prompt_version: str,
        final_verdict: CriticVerdict | None = None,
        *,
        usage: UsageTotals,
        started_at: float,
    ) -> None:
        self._passes_output_check(request, text, prompt_version)  # logged only: nothing to cache
        _, history_user = render_estimation_prompt(
            request.model_copy(update={"description": turn.history_description}), prompt_version
        )
        evicted = session.record_turn(
            history_user,
            text,
            TurnRecord(
                description=turn.display_description,
                attachment_names=turn.attachment_names,
                estimate=text,
                prompt_version=prompt_version,
                final_verdict=final_verdict,
            ),
        )
        with session.lock:
            self._history_compressor.compress(session.history, evicted, request.language.value, usage)
            session.metadata = self._metadata_extractor.update(
                session.metadata, request.description, text, request.language.value, usage
            )
        self._observe_session_turn(turn, request, session, usage, started_at)

    @staticmethod
    def _observe_session_turn(
        turn: SessionTurn, request: EstimationRequest, session: Session, usage: UsageTotals, started_at: float
    ) -> None:
        """Builds the turn's ``TurnObservation``, keeps it on the session and logs ``turn_observed``."""
        observation = TurnObservation(
            turn_index=session.turn_count,
            session_id=session.session_id,
            enriched_transcript_chars=len(request.description),
            attachments_total_chars=turn.attachments_chars,
            messages_in_window=len(session.history.messages),
            anchors_count=len(session.history.anchors),
            summary_chars=len(session.history.summary),
            tokens_in=usage.input_tokens,
            tokens_out=usage.output_tokens,
            cost_usd=round(usage.cost_usd, 6),
            latency_ms=round((perf_counter() - started_at) * 1000, 1),
            cache_hit_kind="none",  # session turns bypass both response caches
            last_resolved_tier=session.last_audience,
        )
        session.last_observation = observation
        logger.info("turn_observed", **observation.model_dump(mode="json"))

    def generate_stream(
        self,
        request: EstimationRequest,
        metrics: GenerationMetrics | None = None,
        prompt_version: str = PROMPT_VERSION,
    ) -> Iterator[str]:
        started_at = perf_counter()
        request = self._with_audience(request)
        key = make_cache_key(request, prompt_version, self._cache_models)
        cached = self._cache.get(key)
        semantic = SemanticLookup(bucket="")
        if cached is None:
            semantic = self._semantic.lookup(request, prompt_version)
            cached = semantic.answer
        if cached is not None:
            if metrics is not None:
                metrics.cache_hit = True
                metrics.model = cached.model or "cache"
                metrics.latency_seconds = round(perf_counter() - started_at, 4)
            # Replay line by line so the client sees the same token events as a live generation.
            yield from cached.text.splitlines(keepends=True)
            return

        system, user = render_estimation_prompt(request, prompt_version)
        chunks: list[str] = []
        for chunk in self._provider.stream(system, user, metrics=metrics):
            chunks.append(chunk)
            yield chunk
        # Reached only when the stream completed (an error or a client disconnect skips it), so a
        # broken stream is never checked nor cached.
        text = "".join(chunks)
        if self._passes_output_check(request, text, prompt_version):
            self._store(key, semantic, CachedAnswer(text=text, model=metrics.model if metrics else None))

    def _store(self, key: str, semantic: SemanticLookup, answer: CachedAnswer) -> None:
        self._cache.set(key, answer)
        self._semantic.store(semantic, answer)  # reuses the vector embedded by the lookup

    @staticmethod
    def _passes_output_check(request: EstimationRequest, text: str, prompt_version: str) -> bool:
        """Logs a structured warning when the answer breaks the format; such answers are not cacheable."""
        check = check_estimation_output(text, request.language)
        if not check.passed:
            logger.warning(
                "output_check_failed",
                reason=check.reason,
                language=request.language.value,
                prompt_version=prompt_version,
                output_chars=len(text),
            )
        return check.passed
