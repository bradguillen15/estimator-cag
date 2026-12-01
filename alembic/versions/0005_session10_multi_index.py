"""Session 10 live — multi-index: ``transcript_chunks`` and ``technical_doc_chunks``.

Revision ID: 0005_session10_multi_index
Revises: 0004_session10_chunks_tsvector
Create Date: 2026-12-01 00:00:00

One table per collection (own metadata schema, vector index and lifecycle) instead of one table where the dominant
document type floods the top-k. The existing ``chunks`` table stays the budget collection (no rename), so its HNSW
index (0003) and generated ``content_tsv`` column (0004) are untouched.

Each new table has the same columns as ``chunks`` (``content_tsv`` is ``GENERATED ALWAYS ... STORED`` with the
``english`` config, like 0004) plus the same indexes: GIN on ``metadata`` and ``content_tsv``, and an HNSW index on
the ``halfvec`` cast of ``embedding`` with the exact expression of 0003, so ``PostgresChunkStore.search`` (which
casts to ``HALFVEC(EMBEDDING_DIMENSIONS)``) can use it.
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from app.persistence.models import EMBEDDING_DIMENSIONS

revision: str = "0005_session10_multi_index"
down_revision: Union[str, None] = "0004_session10_chunks_tsvector"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

NEW_COLLECTIONS = ("transcript_chunks", "technical_doc_chunks")


def _create_chunk_table(table: str) -> None:
    op.create_table(
        table,
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column(
            "document_id",
            sa.BigInteger,
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_type", sa.String(length=50), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=True),
        sa.Column("metadata", postgresql.JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.execute(
        f"ALTER TABLE {table} ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.create_index(f"ix_{table}_document_id", table, ["document_id"])
    op.create_index(f"ix_{table}_chunk_type", table, ["chunk_type"])
    op.create_index(f"ix_{table}_metadata_gin", table, ["metadata"], postgresql_using="gin")
    op.create_index(f"{table}_content_tsv_idx", table, ["content_tsv"], postgresql_using="gin")
    # Same parameters and exact cast as 0003; a different expression would be silently ignored by the planner.
    op.execute(
        f"CREATE INDEX {table}_embedding_halfvec_idx ON {table} "
        f"USING hnsw ((embedding::halfvec({EMBEDDING_DIMENSIONS})) halfvec_cosine_ops) "
        "WITH (m = 16, ef_construction = 128)"
    )


def _drop_chunk_table(table: str) -> None:
    # Dropping the table drops its indexes; explicit for readability and symmetry with upgrade().
    op.execute(f"DROP INDEX IF EXISTS {table}_embedding_halfvec_idx")
    op.drop_index(f"{table}_content_tsv_idx", table_name=table)
    op.drop_index(f"ix_{table}_metadata_gin", table_name=table)
    op.drop_index(f"ix_{table}_chunk_type", table_name=table)
    op.drop_index(f"ix_{table}_document_id", table_name=table)
    op.drop_table(table)


def upgrade() -> None:
    for table in NEW_COLLECTIONS:
        _create_chunk_table(table)


def downgrade() -> None:
    for table in reversed(NEW_COLLECTIONS):
        _drop_chunk_table(table)
