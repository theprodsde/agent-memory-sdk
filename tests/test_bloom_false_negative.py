"""Regression tests: Bloom NONE fast-path must never hide FTS5 matches.

Reported by Leo (khive AI), 2026-12-20: Bloom tokens came from the regex
``_tokenize`` (``max_retry_count`` stays one token, ``café`` keeps its
accent) while FTS5 unicode61 splits on underscores and folds diacritics,
so searching "retry" or "cafe" silently returned [].

Follow-up from Leo, 2026-12-24: decomposed (NFD) text such as "résumé"
as ``e`` + U+0301 split at the combining mark in ``\\w+`` ("re", "sume")
while unicode61 keeps the mark inside the token and indexes "resume",
so the same false negative survived the first fix for NFD input.
"""

import unicodedata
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


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def test_nfd_stored_content_hits_plain_and_nfc_queries(
    store: SqliteMemoryStore,
) -> None:
    # Leo's exact shape: NFD "résumé" (e + U+0301) in stored text.
    _add(store, "candidate", _nfd("Send the résumé to Zoë"))
    assert store.keyword_search("resume")
    assert store.keyword_search("résumé")  # NFC query
    assert store.keyword_search(_nfd("résumé"))  # NFD query
    assert store.keyword_search("zoe")


def test_nfd_query_hits_plain_and_nfc_stored_content(
    store: SqliteMemoryStore,
) -> None:
    _add(store, "meeting place", "Meet at Café Central, bring the resume")
    assert store.keyword_search(_nfd("café"))
    assert store.keyword_search("cafe\u0301")  # explicit combining acute
    # Mid-word mark: fragments "re"/"sume" must not be the query tokens.
    assert store.keyword_search(_nfd("résumé"))


def test_combining_mark_without_composed_form_still_hits(
    store: SqliteMemoryStore,
) -> None:
    # q + U+0301 has no precomposed form, so NFC alone cannot join it;
    # unicode61 still indexes the joined, mark-stripped token "quick".
    _add(store, "note", "A q\u0301uick brown fox")
    assert store.keyword_search("quick")
    assert store.keyword_search("q\u0301uick")


def test_nfd_warm_up_path_also_expands(tmp_path: Path) -> None:
    first = SqliteMemoryStore(persist_dir=tmp_path / "mem", enable_embeddings=False)
    _add(first, "candidate", _nfd("Send the résumé to Zoë"))
    first.close()

    reopened = SqliteMemoryStore(persist_dir=tmp_path / "mem", enable_embeddings=False)
    assert reopened.keyword_search("resume")
    assert reopened.keyword_search(_nfd("résumé"))
