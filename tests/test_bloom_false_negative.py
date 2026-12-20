"""Regression tests: Bloom NONE fast-path must never hide FTS5 matches.

Reported by Leo (khive AI), 2026-12-20: Bloom tokens came from the regex
``_tokenize`` (``max_retry_count`` stays one token, ``café`` keeps its
accent) while FTS5 unicode61 splits on underscores and folds diacritics,
so searching "retry" or "cafe" silently returned [].
"""

from pathlib import Path

import pytest

from agent_memory.models import MemoryEntry
from agent_memory.sqlite_store import SqliteMemoryStore


@pytest.fixture
def store(tmp_path: Path) -> SqliteMemoryStore:
    return SqliteMemoryStore(persist_dir=tmp_path / "mem", enable_embeddings=False)


def _add(store: SqliteMemoryStore, query: str, content: str) -> MemoryEntry:
    return store.store(MemoryEntry(query=query, response=content, content=content))


def test_underscore_subtoken_query_hits(store: SqliteMemoryStore) -> None:
    _add(store, "worker config", "Set max_retry_count to 5 for the worker")
    hits = store.keyword_search("retry")
    assert hits, "searching a sub-token of an identifier must not be Bloom-filtered away"


def test_unaccented_query_hits_accented_content(store: SqliteMemoryStore) -> None:
    _add(store, "meeting place", "Meet at Café Central for the naïve résumé review")
    assert store.keyword_search("cafe")
    assert store.keyword_search("naive")
    assert store.keyword_search("resume")


def test_accented_query_hits_unaccented_content(store: SqliteMemoryStore) -> None:
    _add(store, "meeting place", "Meet at Cafe Central")
    assert store.keyword_search("café")


def test_full_identifier_query_still_hits(store: SqliteMemoryStore) -> None:
    _add(store, "worker config", "Set max_retry_count to 5")
    assert store.keyword_search("max_retry_count")


def test_hyphen_part_query_hits(store: SqliteMemoryStore) -> None:
    _add(store, "design", "A well-known state-of-the-art approach")
    assert store.keyword_search("known")
    assert store.keyword_search("art")


def test_single_character_token_query_hits(store: SqliteMemoryStore) -> None:
    # Bloom fill used to drop len<=1 tokens while the query side kept them.
    _add(store, "limit", "Set max_retry_count to 5")
    assert store.keyword_search("5")


def test_truly_absent_token_still_returns_empty(store: SqliteMemoryStore) -> None:
    _add(store, "worker config", "Set max_retry_count to 5")
    assert store.keyword_search("kubernetes") == []
    assert store.keyword_search("retry kubernetes")  # one present token is enough


def test_warm_up_path_also_expands(tmp_path: Path) -> None:
    # Entries loaded from an existing DB go through _warm_indexes, a
    # separate Bloom fill site from store().
    first = SqliteMemoryStore(persist_dir=tmp_path / "mem", enable_embeddings=False)
    _add(first, "worker config", "Set max_retry_count to 5 at Café Central")
    first.close()

    reopened = SqliteMemoryStore(persist_dir=tmp_path / "mem", enable_embeddings=False)
    assert reopened.keyword_search("retry")
    assert reopened.keyword_search("cafe")
    assert reopened.keyword_search("5")
