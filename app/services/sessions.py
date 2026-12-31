"""Conversation sessions: a sliding-window history plus the facts of the project being estimated.

History and memory are kept apart on purpose:

- ``ConversationHistory`` is *what was said*: the recent ``user``/``assistant`` messages replayed
  to the LLM on every call, trimmed to the last N turns so the token bill stays bounded.
- ``ProjectMetadata`` is *what we know*: the project facts that must survive even after the turn
  that mentioned them falls out of the window. It is rendered into the system prompt.

The system prompt itself is never stored here: it is rendered per request (a cacheable static
prefix plus trailing blocks such as the metadata), so the window can never trim it away.

Sessions live in a process-local dict. That volatility is accepted in this phase: the service
runs as a single process with no replicas, and a session is a short working conversation, so
losing it on a restart costs one re-sent description. Persistence (e.g. Redis) comes when there
is more than one worker or sessions must outlive a deploy.
"""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from app.schemas.critic import CriticVerdict
from app.exceptions import SessionNotFoundError
from app.schemas.estimations import Audience
from app.schemas.sessions import HistoryMemory, ProjectMetadata, TurnObservation, TurnPair

Role = Literal["user", "assistant"]
DEFAULT_MAX_TURNS = 6  # SESSION_MAX_TURNS overrides it
DEFAULT_MAX_ANCHORS = 5  # SESSION_MAX_ANCHORS overrides it


class ConversationHistory:
    """The last ``max_turns`` turns (one turn = a user message and the assistant reply).

    Older messages leave as a whole turn, so the window never starts with an orphan reply. The
    window itself is pure data: ``add_turn`` returns the turns that left it and the compressor
    decides what to keep (``anchors``, verbatim) or fold (``summary``).
    """

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS, max_anchors: int = DEFAULT_MAX_ANCHORS) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if max_anchors < 0:
            raise ValueError("max_anchors must not be negative")
        self.max_turns = max_turns
        self.max_anchors = max_anchors
        self.summary = ""
        self._anchors: list[TurnPair] = []
        self._messages: list[dict[str, str]] = []

    def add_turn(self, user_content: str, assistant_content: str) -> list[TurnPair]:
        """Adds a turn; returns the oldest turns that no longer fit the window (oldest first)."""
        self._messages.append({"role": "user", "content": user_content})
        self._messages.append({"role": "assistant", "content": assistant_content})
        overflow = len(self._messages) - 2 * self.max_turns
        if overflow <= 0:
            return []
        evicted = [
            TurnPair(user=self._messages[i]["content"], assistant=self._messages[i + 1]["content"])
            for i in range(0, overflow, 2)
        ]
        del self._messages[:overflow]
        return evicted

    def add_anchor(self, pair: TurnPair) -> None:
        """Keeps a turn verbatim; beyond ``max_anchors`` the oldest anchor is dropped."""
        if self.max_anchors == 0:
            return
        self._anchors.append(pair)
        del self._anchors[: -self.max_anchors]

    @property
    def anchors(self) -> list[TurnPair]:
        return list(self._anchors)

    @property
    def memory(self) -> HistoryMemory:
        """What the system prompt renders for the turns that left the window."""
        return HistoryMemory(summary=self.summary, anchors=self.anchors)

    def to_messages_list(self, system_prompt: str) -> list[dict[str, str]]:
        """The ``messages`` array for the LLM: the system prompt, then the kept turns.

        The system prompt is passed in on every call rather than stored, so it is always present
        (never trimmed) and always rebuilt from the current ``project_metadata``. The caller
        appends the new user message.
        """
        return [{"role": "system", "content": system_prompt}, *self.messages]

    @property
    def messages(self) -> list[dict[str, str]]:
        """A copy in chronological order, ready to go after the system message of an LLM call."""
        return [dict(message) for message in self._messages]

    def __len__(self) -> int:
        """The number of complete turns kept."""
        return len(self._messages) // 2


@dataclass(frozen=True)
class TurnRecord:
    """What the UI shows for one turn: the message as typed and the estimate it got.

    Display data only. The LLM never sees it: the replayed history lives in ``ConversationHistory``.
    ``description`` is the typed transcript (PII-redacted), never the extracted attachment text.
    """

    description: str
    attachment_names: tuple[str, ...]
    estimate: str
    prompt_version: str
    cache_hit: bool = False  # session turns skip the response caches
    final_verdict: CriticVerdict | None = None  # set only by critic-reviewed turns
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Session:
    session_id: str
    history: ConversationHistory
    metadata: ProjectMetadata = field(default_factory=ProjectMetadata)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    turns: list[TurnRecord] = field(default_factory=list)
    last_audience: Audience | None = None  # tier + rule of the latest turn
    last_audience_rule: str | None = None
    turn_count: int = 0  # turns recorded so far; unlike ``turns`` it is not capped by the window
    last_observation: TurnObservation | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)  # guards the metadata read-modify-write

    def record_turn(
        self, user_content: str, assistant_content: str, display: TurnRecord | None = None
    ) -> list[TurnPair]:
        """Add a turn to the history window and bump ``updated_at``; returns the turns that left it.

        ``display`` is kept in step with the history: same window, oldest dropped first.
        """
        evicted = self.history.add_turn(user_content, assistant_content)
        self.turn_count += 1
        if display is not None:
            self.turns.append(display)
            del self.turns[: -self.history.max_turns]
        self.updated_at = datetime.now(UTC)
        return evicted


class SessionStore:
    """Process-local registry of sessions by ``session_id`` (see the module docstring on volatility).

    Sync handlers run in FastAPI's threadpool, so access to the dict is guarded by a lock.
    """

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS, max_anchors: int = DEFAULT_MAX_ANCHORS) -> None:
        self._max_turns = max_turns
        self._max_anchors = max_anchors
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        session = Session(
            session_id=str(uuid.uuid4()),
            history=ConversationHistory(self._max_turns, self._max_anchors),
        )
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError("La sesión no existe o ha expirado. Crea una nueva.")
        return session

    def list(self) -> list[Session]:
        """Sessions with at least one turn, most recently updated first."""
        with self._lock:
            sessions = [s for s in self._sessions.values() if len(s.history) > 0]
        return sorted(sessions, key=lambda s: s.updated_at, reverse=True)
