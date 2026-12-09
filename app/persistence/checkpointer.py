"""Postgres checkpointer of the estimation graph (session 13).

LangGraph's ``AsyncPostgresSaver`` persists the graph state per ``thread_id`` in the project Postgres (it creates its own
``checkpoints*`` tables next to the pgvector ones; no new infrastructure). It is built on psycopg3 (async), so it wants a
plain libpq DSN derived from the single ``DATABASE_URL``. Like the rest of ``app/persistence/``, this is the only place
that imports the Postgres driver stack for it.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.persistence.database import libpq_database_url

log = structlog.get_logger()


def saver_conninfo(database_url: str, connect_timeout: int = 5) -> str:
    """The libpq DSN for the saver, with a short ``connect_timeout`` so an unreachable Postgres fails fast at startup."""
    dsn = libpq_database_url(database_url)
    if "connect_timeout=" in dsn:
        return dsn
    return f"{dsn}{'&' if urlsplit(dsn).query else '?'}connect_timeout={connect_timeout}"


@asynccontextmanager
async def open_checkpointer(database_url: str, connect_timeout: int = 5) -> AsyncIterator[AsyncPostgresSaver]:
    """Open an ``AsyncPostgresSaver`` and run its idempotent ``setup()`` (creates the tables on first use).

    Enter it into the app's ``AsyncExitStack`` so the connection closes on shutdown. Raises when Postgres is unreachable.
    """
    async with AsyncPostgresSaver.from_conn_string(saver_conninfo(database_url, connect_timeout)) as saver:
        await saver.setup()
        log.info("graph_checkpointer_ready")
        yield saver
