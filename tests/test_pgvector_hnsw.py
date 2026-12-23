"""Unit tests for pgvector HNSW support in PostgresMemoryStore (#19).

No live Postgres: a fake connection records executed SQL and answers the
introspection queries (column type, existing index definition) from
configurable state, and a fake ``pgvector`` module stands in for the real
package. Live-server behaviour stays covered by test_postgres_store.py
(skipped without a server).
"""
from __future__ import annotations

import logging
import sys
import types

import pytest

try:
    import psycopg2  # noqa: F401

    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

pytestmark = pytest.mark.skipif(not PSYCOPG2_AVAILABLE, reason="psycopg2 not installed")

DIM = 4


def fake_embedder(texts: list[str]) -> list[list[float]]:
    return [[0.1] * DIM for _ in texts]


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self._conn = conn
        self.rowcount = 0
        self._last_sql = ""

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: object = None) -> None:
        self._last_sql = " ".join(sql.split())
        self._conn.executed.append((self._last_sql, params))

    def fetchone(self):
        sql = self._last_sql
        if "format_type" in sql:
            return (self._conn.column_type,) if self._conn.column_type else None
        if "pg_indexes" in sql:
            return (self._conn.indexdef,) if self._conn.indexdef else None
        if "COUNT(*)" in sql:
            return (0,)
        return None

    def fetchall(self):
        return list(self._conn.rows)


class FakeConnection:
    def __init__(self, column_type: str | None = None, indexdef: str | None = None) -> None:
        self.executed: list[tuple[str, object]] = []
        self.column_type = column_type
        self.indexdef = indexdef
        self.rows: list = []
        self.commits = 0

    def cursor(self, **kwargs: object) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def close(self) -> None:
        pass

    def sql_text(self) -> str:
        return "\n".join(sql for sql, _ in self.executed)


@pytest.fixture()
def fake_pgvector(monkeypatch):
    module = types.ModuleType("pgvector")
    submodule = types.ModuleType("pgvector.psycopg2")
    submodule.register_vector_globally = lambda: None  # type: ignore[attr-defined]
    module.psycopg2 = submodule  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pgvector", module)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg2", submodule)
    return module


def make_store(conn: FakeConnection, **kwargs):
    from agent_memory.postgres_store import PostgresMemoryStore

    kwargs.setdefault("embedder", fake_embedder)
    kwargs.setdefault("enable_embeddings", True)
    return PostgresMemoryStore(connection=conn, **kwargs)


def test_default_index_is_hnsw_with_parameters(fake_pgvector):
    conn = FakeConnection()
    store = make_store(conn, hnsw_m=24, hnsw_ef_construction=128)
    sql = conn.sql_text()
    assert store.semantic_search_enabled is True
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "m = 24" in sql
    assert "ef_construction = 128" in sql
    assert "ivfflat" not in sql


def test_ivfflat_still_available_as_opt_in(fake_pgvector):
    conn = FakeConnection()
    make_store(conn, vector_index="ivfflat", ivfflat_lists=25)
    sql = conn.sql_text()
    assert "USING ivfflat (embedding vector_cosine_ops)" in sql
    assert "lists = 25" in sql
    assert "USING hnsw" not in sql


def test_existing_ivfflat_index_is_migrated_to_hnsw(fake_pgvector):
    conn = FakeConnection(
        column_type=f"vector({DIM})",
        indexdef=(
            "CREATE INDEX idx_agent_memories_embedding ON public.agent_memories "
            "USING ivfflat (embedding vector_cosine_ops) WITH (lists='10')"
        ),
    )
    make_store(conn)
    sql = conn.sql_text()
    assert "DROP INDEX" in sql
    assert "USING hnsw" in sql


def test_existing_hnsw_index_is_kept(fake_pgvector):
    conn = FakeConnection(
        column_type=f"vector({DIM})",
        indexdef=(
            "CREATE INDEX idx_agent_memories_embedding ON public.agent_memories "
            "USING hnsw (embedding vector_cosine_ops) WITH (m='16', ef_construction='64')"
        ),
    )
    make_store(conn)
    sql = conn.sql_text()
    assert "DROP INDEX" not in sql
    assert not any(
        "CREATE INDEX" in stmt and "idx_agent_memories_embedding" in stmt
        for stmt, _ in conn.executed
    )


def test_dimension_mismatch_on_existing_column_fails_loudly(fake_pgvector):
    conn = FakeConnection(column_type="vector(384)")
    with pytest.raises(ValueError, match="dimension"):
        make_store(conn)


def test_ef_search_applied_to_vector_queries(fake_pgvector):
    conn = FakeConnection()
    store = make_store(conn, hnsw_ef_search=77)
    conn.executed.clear()
    store.search("anything", top_k=3)
    sql = conn.sql_text()
    assert "set_config('hnsw.ef_search'" in sql
    assert any(params == ("77",) for _, params in conn.executed)
    # ef_search must be set before the KNN query runs.
    assert sql.index("hnsw.ef_search") < sql.index("embedding <=>")


def test_invalid_index_parameters_fail_loudly(fake_pgvector):
    with pytest.raises(ValueError, match="vector_index"):
        make_store(FakeConnection(), vector_index="btree")
    with pytest.raises(ValueError, match="hnsw_m"):
        make_store(FakeConnection(), hnsw_m=1)
    with pytest.raises(ValueError, match="hnsw_ef_search"):
        make_store(FakeConnection(), hnsw_ef_search=0)


def test_auto_degrade_is_loud_not_silent(monkeypatch, caplog):
    # pgvector missing + enable_embeddings="auto": keyword-only, but warned.
    monkeypatch.setitem(sys.modules, "pgvector", None)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg2", None)
    from agent_memory.postgres_store import PostgresMemoryStore

    conn = FakeConnection()
    with caplog.at_level(logging.WARNING, logger="agent_memory.postgres_store"):
        store = PostgresMemoryStore(connection=conn, embedder=fake_embedder)
    assert store.semantic_search_enabled is False
    assert any("pgvector" in record.message for record in caplog.records)


def test_required_embeddings_without_pgvector_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "pgvector", None)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg2", None)
    from agent_memory.postgres_store import PostgresMemoryStore

    with pytest.raises(ImportError, match="pgvector"):
        PostgresMemoryStore(
            connection=FakeConnection(), embedder=fake_embedder, enable_embeddings=True
        )


def test_search_passes_include_superseded_to_vector_query(fake_pgvector):
    conn = FakeConnection()
    store = make_store(conn)
    conn.executed.clear()
    store.search("q", include_superseded=False)
    assert "valid_until" in conn.sql_text()
    conn.executed.clear()
    store.search("q", include_superseded=True)
    assert "valid_until" not in conn.sql_text()


def test_keyword_fallback_passes_include_superseded(fake_pgvector):
    conn = FakeConnection()
    store = make_store(conn, enable_embeddings=False)
    conn.executed.clear()
    store.search("hello world", include_superseded=True)
    sql = conn.sql_text()
    assert "plainto_tsquery" in sql
    assert "valid_until" not in sql
