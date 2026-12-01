"""The k-NN SQL is compiled (no database): per-collection table, halfvec cast, optional chunk_type filter."""

from sqlalchemy.dialects import postgresql

from app.embedding_pipeline.schemas import Collection
from app.persistence.repositories.chunks import _search_statement


def _sql(*args, **kwargs) -> str:
    return str(_search_statement(*args, **kwargs).compile(dialect=postgresql.dialect()))


def test_default_collection_is_budgets_with_the_halfvec_cast() -> None:
    sql = _sql([0.1, 0.2], 5)

    assert "FROM chunks" in sql
    assert "CAST(chunks.embedding AS HALFVEC(1536))" in sql and "<=>" in sql
    assert "chunk_type IN" not in sql


def test_each_collection_queries_its_own_table_with_the_same_cast() -> None:
    for collection, table in (
        (Collection.TRANSCRIPTS, "transcript_chunks"),
        (Collection.TECHNICAL_DOCS, "technical_doc_chunks"),
    ):
        sql = _sql([0.1], 5, collection)
        assert f"FROM {table}" in sql
        assert f"CAST({table}.embedding AS HALFVEC(1536))" in sql


def test_chunk_type_filter_applies_to_the_chosen_collection() -> None:
    sql = _sql([0.1], 5, Collection.TRANSCRIPTS, chunk_types=["a", "b"])

    assert "transcript_chunks.chunk_type IN" in sql
