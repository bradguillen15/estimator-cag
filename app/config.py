from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider keys are optional: only the providers actually in use need one (checked by the factory).
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    # Shared secret between the gateway and this service. When set, every request except GET /health must carry it in
    # the X-Service-Token header (401 otherwise); unset = no check (local `pnpm dev`, tests).
    ai_service_token: str | None = None
    # Single source of truth for the model and the fallback order: ordered "<provider>/<model>" list (first = primary, the rest = fallbacks).
    # NoDecode lets LLM_MODELS be a plain comma-separated string instead of JSON.
    llm_models: Annotated[list[str], NoDecode] = [
        "anthropic/claude-sonnet-5-5",
        "openai/gpt-4o-mini",
    ]
    llm_timeout: float = 30
    llm_retries: int = 2
    llm_max_tokens: int = 16000
    # Input moderation (OpenAI moderation endpoint via LiteLLM). Needs OPENAI_API_KEY; fails open.
    moderation_enabled: bool = False
    # Exact response cache (Redis). Disabled by default; an unreachable Redis only logs a warning.
    cache_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl: int = 86400
    # Semantic cache (redisvl on Redis Stack + LiteLLM embeddings). LOG_ONLY logs would-be hits
    # without serving them, to calibrate THRESHOLD before turning it on.
    semantic_cache_enabled: bool = False
    semantic_cache_log_only: bool = True
    semantic_cache_threshold: float = 0.92
    semantic_cache_ttl: int = 86400
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_dims: int = 1536
    # Conversation sessions (process memory): turns of history replayed to the LLM per session.
    session_max_turns: int = Field(default=6, ge=1)
    # History compression: turns leaving the window are kept verbatim when they carry a commitment
    # (at most this many; the oldest is dropped beyond it) or folded into a bounded running summary.
    session_max_anchors: int = Field(default=5, ge=0)
    session_summary_max_chars: int = Field(default=2000, ge=200)
    # Critic review loop (POST /estimate/reviewed). CRITIC_MODEL is one "<provider>/<model>" entry for the
    # Critic (a cheaper model is fine); empty reuses the LLM_MODELS chain. REVIEW_MAX_ITERATIONS is the
    # maximum number of actor attempts (each costs one actor call plus one critic call).
    critic_model: str = ""
    review_max_iterations: int = Field(default=3, ge=1)
    # Ingestion (Session 6): Postgres for jobs and pseudonym mappings, catalog + seed data locations,
    # PII detection/pseudonymization knobs. PSEUDONYM_HASH_SALT must be overridden outside development.
    database_url: str = "postgresql+psycopg://estimator:estimator@localhost:5433/estimator"
    catalog_path: str = "data/catalog/catalog.yaml"
    ingestion_data_root: str = "data/seed"
    presidio_spacy_model: str = "es_core_news_md"
    pseudonym_faker_locale: str = "es_ES"
    pseudonym_hash_salt: str = "change-me-in-prod"
    # Search (session 10): "vector" = cosine k-NN only; "hybrid" = vector + Postgres full-text fused with RRF.
    # RERANK_* control the optional cross-encoder second stage: recall RERANK_RECALL_K candidates, keep RERANK_TOP_N.
    search_mode: Literal["vector", "hybrid"] = "vector"
    rerank_enabled: bool = False
    rerank_recall_k: int = Field(default=50, ge=1, le=200)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Advanced retrieval (session 10 live). The router picks the collections to search and the query transform
    # expands/decomposes the query; both call a small model ("<provider>/<model>") and degrade on failure.
    # Temporal decay down-weights old finalists after reranking (half-life in days).
    retrieval_routing_enabled: bool = True
    query_transform_enabled: bool = True
    temporal_decay_enabled: bool = False
    router_model: str = "openai/gpt-4o-mini"
    query_transform_model: str = "openai/gpt-4o-mini"
    temporal_decay_half_life_days: float = 900
    query_max_subqueries: int = Field(default=4, ge=1, le=4)
    router_max_targets: int = Field(default=3, ge=1)
    # Task-level hours (session 10 live): k-NN over the historical_task chunks; neighbours farther than the cosine
    # distance threshold are dropped, and a task left with none gets no hours.
    task_hours_top_k: int = Field(default=5, ge=1, le=50)
    task_hours_distance_threshold: float = Field(default=0.45, gt=0.0, le=2.0)
    # RAG estimate (session 11): prompt folder under app/prompts/rag/ and chunks put in the model's context
    # (retrieval is vector + cross-encoder rerank, so this is also the rerank cut).
    rag_prompt_version: str = "v2"
    rag_retrieval_k: int = Field(default=8, ge=1, le=20)
    # RAG quality (session 11 live). Augmentation shapes the retrieved chunks before assembly (extractive compression,
    # edge-loaded reorder). The hallucination gate checks each grounded line against the hours its cited chunks record
    # (numeric anchor, tolerance = allowed relative over-estimate) plus one batched judge call on HALLUCINATION_JUDGE_MODEL.
    # Synthesis turns task-hour neighbours that disagree (dispersion above the threshold) into an hours range.
    hallucination_gate_enabled: bool = True
    hallucination_judge_model: str = "openai/gpt-4o-mini"
    hallucination_numeric_tolerance: float = Field(default=0.5, gt=0.0)
    augmentation_enabled: bool = True
    augmentation_compress: bool = True
    augmentation_reorder: bool = True
    synthesis_enabled: bool = True
    synthesis_contradiction_threshold: float = Field(default=0.35, ge=0.0)
    # Estimation agent (session 12): a manual tool loop over the OpenAI Responses API (via LiteLLM). AGENT_MODEL is one
    # "<provider>/<model>" entry; AGENT_MAX_ITERATIONS caps the Responses round-trips of one run (the loop guard);
    # AGENT_SEARCH_K is how many budgets each search_budgets call returns.
    agent_model: str = "openai/gpt-6.2-sol"
    agent_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "medium"
    agent_max_iterations: int = Field(default=10, ge=1, le=50)
    agent_search_k: int = Field(default=5, ge=1, le=20)
    # Session 12 live: the agent drives the wizard phases. AGENT_SEARCH_DISTANCE_THRESHOLD is the cosine cutoff of its
    # task search (looser than TASK_HOURS_DISTANCE_THRESHOLD on purpose: it reformulates where the strict pass found
    # nothing); AGENT_RECOVERY_MIN_RELIABILITY is the reliability under which a grounded task is also sent to recovery.
    # AGENT_ENDPOINT_ENABLED gates POST /api/v1/estimate/agent/* (404 when off): a billed agent loop, no auth here.
    agent_search_distance_threshold: float = Field(default=0.6, ge=0.0, le=2.0)
    agent_recovery_min_reliability: float = Field(default=0.35, ge=0.0, le=1.0)
    agent_endpoint_enabled: bool = False
    # Session 13: the estimation flow as a multi-agent LangGraph (POST /api/v1/estimate/graph, 404 when off: billed LLM
    # calls, no auth here). Models are "<provider>/<model>". The classifier, analysis and proposal agents are single
    # structured calls; the structure and recovery agents reuse the session 12 AGENT_* settings, the structure agent with
    # a reasoning effort chosen by the classifier's complexity (GRAPH_STRUCTURE_EFFORT_BY_COMPLEXITY, JSON in the env).
    # GRAPH_PROPOSAL_ENABLED allows the optional commercial proposal (graph node and POST /graph/{id}/proposal).
    # Robustness: LLM / retrieval nodes retry transient failures (GRAPH_RETRY_MAX_ATTEMPTS attempts including the first,
    # exponential backoff from GRAPH_RETRY_INITIAL_INTERVAL seconds) and every attempt is capped by
    # GRAPH_NODE_TIMEOUT_SECONDS; when retries run out the run ends "needs_review" with an error instead of failing.
    # The Postgres checkpointer (and the graph) is only opened when the endpoint is enabled;
    # GRAPH_CHECKPOINTER_CONNECT_TIMEOUT (seconds) makes an unreachable Postgres fail fast at startup. Logfire exports
    # only when LOGFIRE_TOKEN is set (read by the logfire SDK itself, not declared here).
    graph_endpoint_enabled: bool = False
    graph_classifier_model: str = "openai/gpt-4o-mini"
    graph_analysis_model: str = "openai/gpt-4o"
    graph_proposal_model: str = "openai/gpt-4o"
    graph_proposal_enabled: bool = True
    graph_structure_effort_by_complexity: dict[str, Literal["minimal", "low", "medium", "high"]] = {
        "low": "low",
        "medium": "medium",
        "high": "high",
    }
    graph_retry_max_attempts: int = Field(default=3, ge=1, le=10)
    graph_retry_initial_interval: float = Field(default=0.5, ge=0.0, le=60.0)
    graph_node_timeout_seconds: float = Field(default=120.0, gt=0.0, le=900.0)
    graph_checkpointer_connect_timeout: int = Field(default=5, ge=1, le=60)
    # Session 14 pre-work: the hand-built supervisor flow (POST /api/v1/estimate/supervisor, 404 when off: billed LLM calls,
    # no auth here). The supervisor LLM picks the next agent (SUPERVISOR_ROUTER_MODEL) within a step budget
    # (SUPERVISOR_MAX_STEPS supervisor decisions, then it finishes); the requirements extractor uses
    # SUPERVISOR_EXTRACTION_MODEL. The review gate pauses the run when the deterministic confidence is below
    # SUPERVISOR_CONFIDENCE_THRESHOLD, an estimate is out of its historical range, or fewer than
    # SUPERVISOR_MIN_GROUNDED_RATIO of the components have a precedent. SUPERVISOR_PRIVILEGE_STRICT makes a tool call
    # outside an agent's allowlist raise instead of being denied and recorded. Retries, timeouts and the checkpointer
    # reuse the GRAPH_* settings; the checkpointer opens when either graph flag is on.
    supervisor_endpoint_enabled: bool = False
    supervisor_router_model: str = "openai/gpt-4o-mini"
    supervisor_extraction_model: str = "openai/gpt-4o-mini"
    supervisor_max_steps: int = Field(default=8, ge=1, le=30)
    supervisor_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    supervisor_min_grounded_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    supervisor_privilege_strict: bool = False
    supervisor_audit_args_preview_chars: int = Field(default=200, ge=0, le=2000)
    # Session 14 live. Competition: the estimate step also prices two deterministic stances (conservative / aggressive priors
    # over the same budget matches), a synthesizer writes the assumptions and open questions, and their divergence lowers the
    # deterministic confidence by SUPERVISOR_DIVERGENCE_PENALTY * ratio (so a wide spread can trip the review gate alone).
    # Persistence: after an APPROVING gate a sandboxed persistence_agent saves the estimate (irreversible, audited); with it on
    # the gate always pauses, because the pause is what authorizes the write. Both default off: the pre-work behaviour.
    supervisor_competition_enabled: bool = False
    supervisor_divergence_penalty: float = Field(default=0.4, ge=0.0, le=1.0)
    supervisor_persistence_enabled: bool = False
    logfire_service_name: str = "estimator-cag"
    app_env: str
    log_level: str

    @field_validator("llm_models", mode="before")
    @classmethod
    def _split_llm_models(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


settings = Settings()
