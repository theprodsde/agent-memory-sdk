"""Ingestion-time statement supersession for verbatim writes.

Attribute-fact extraction (``supersession.py``) only recognises explicit
assertion shapes, so conversational turns stored verbatim through
``remember()`` carry no supersession link: "I've tried three Korean
restaurants" (March) and "I've tried four Korean restaurants" (June)
compete at read time on lexical score alone, and the stale value can be
served alone or alongside its replacement (LongMemEval knowledge-update,
2026-12-28).

This module recognises the narrower, structural shape: a dated statement
that *restates* an older statement — same sentence, high content-token
overlap — with a declared value change. That pair is soft-linked at
write time (``restates``/``restated_by`` metadata); read-time pruning
retires the older entry only when its replacement is also retrieved.
Hard retirement (closing validity) on similarity was implemented first
and measured harmful on LongMemEval — current-value serving fell
88.9% → 59.7% as false links retired live facts and the lifecycle
guard abstained — so the link is deliberately soft.

Precision first, for the same reason as ``supersession.py``: a missed
link leaves a stale value competing (read-time pruning still applies),
but a false link silently retires a live fact. So linking requires all
of: opt-in (``Memory(auto_supersede=True)``), authoritative writes on
both sides, same scope and tenant identity, strictly different assertion
dates, and a sentence pair above the similarity bar whose difference is
a value change, not a verbatim repeat (corroboration). No word lists:
similarity is token overlap via the SDK's one tokeniser
(``store.content_tokens``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent_memory.models import MemoryEntry
from agent_memory.store import content_tokens
from agent_memory.supersession import TurnKind, classify_turn

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class IngestionConfig:
    """Thresholds for ingestion-time statement supersession.

    Injected via ``Memory(ingestion_config=...)``; every default states
    its rationale so a deployment with different memory shape overrides
    the value instead of forking the matcher.
    """

    # Sentence content-token Jaccard at/above which two statements are
    # restatements of one another. Value updates keep most of the
    # sentence ("tried three/four different Korean restaurants" scores
    # ~0.43); unrelated sentences sharing a topic sit well below.
    statement_jaccard: float = 0.4
    # Shared content tokens a restatement pair must have before overlap
    # means anything: short generic sentences ("thanks, that helps")
    # overlap by chance and assert no value.
    min_shared_tokens: int = 3
    # Candidate entries retrieved per write to look for restatements.
    # Bounds ingestion cost on large stores; a restatement is by
    # construction lexically close, so it ranks near the top.
    candidate_pool: int = 20
    # Most older entries one write may retire. A value restated across
    # many sessions has several stale copies; retiring an unbounded set
    # on one similarity judgement is exactly the false-supersession
    # blast radius precision-first design avoids.
    max_links: int = 3
    # Require the newer statement to declare change (mutation language
    # or a differing value-shaped token) before linking. Similarity
    # alone false-links templated neighbours; see declares_value_change.
    require_declared_change: bool = True


DEFAULT_INGESTION_CONFIG = IngestionConfig()


def sentences(text: str) -> list[set[str]]:
    """Content-token sets of the value-bearing sentences in *text*."""
    return [
        tokens
        for part in _SENTENCE_SPLIT.split(text or "")
        if len(tokens := content_tokens(part)) >= 3
    ]


def restatement_score(
    left: list[set[str]],
    right: list[set[str]],
    config: IngestionConfig = DEFAULT_INGESTION_CONFIG,
) -> float:
    """Best sentence-pair Jaccard if the pair restates with a new value.

    Returns 0.0 when no sentence pair clears the bar, when the best pair
    is a verbatim repeat (same tokens = corroboration, not mutation),
    or when the overlap is too small to mean anything.
    """
    best = 0.0
    for left_tokens in left:
        for right_tokens in right:
            shared = left_tokens & right_tokens
            if len(shared) < config.min_shared_tokens:
                continue
            if left_tokens == right_tokens:
                continue  # same value restated: corroboration
            score = len(shared) / len(left_tokens | right_tokens)
            if score >= config.statement_jaccard:
                best = max(best, score)
    return best


_RAW_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\\-]*")


def _value_tokens(text: str) -> set[str]:
    """Tokens that look like values: digits, or mid-sentence capitals.

    Structural, not a word list — "25:50", "Chicago", and "eu-central-1"
    carry their value-ness in their shape. Sentence-initial capitals are
    positional and excluded.
    """
    values: set[str] = set()
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        for index, token in enumerate(_RAW_TOKEN.findall(sentence)):
            if any(char.isdigit() for char in token):
                values.add(token.lower())
            elif index > 0 and token[:1].isupper():
                values.add(token.lower())
    return values


def declares_value_change(newer_text: str, older_text: str) -> bool:
    """True if the newer statement plausibly *declares* a changed value.

    Similarity alone false-links templated neighbours (measured on
    LongMemEval: linking every restatement at Jaccard 0.4 dropped
    current-value serving from 88.9% to 59.7%). A link additionally
    needs the newer side to declare change — mutation language via the
    existing turn classifier, or a value-shaped token that differs.
    """
    if classify_turn(newer_text) is TurnKind.MUTATION:
        return True
    return bool(_value_tokens(newer_text) ^ _value_tokens(older_text))


class StatementIndex:
    """Inverted token index over stored statements, for candidate lookup.

    Retrieval per write would rescore the whole store on every
    ``remember()``; a restatement shares most of its sentence tokens
    with its predecessor, so counting shared tokens through an inverted
    index finds the same candidates in time proportional to the new
    statement, not the store. Built once from the store, then updated
    on each write this process makes.
    """

    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        self._sentences: dict[str, list[set[str]]] = {}
        self._by_token: dict[str, set[str]] = {}

    def add(self, entry: MemoryEntry) -> None:
        self.remove(entry.id)
        entry_sentences = sentences(entry.query)
        if not entry_sentences:
            return
        self._entries[entry.id] = entry
        self._sentences[entry.id] = entry_sentences
        for token in set().union(*entry_sentences):
            self._by_token.setdefault(token, set()).add(entry.id)

    def remove(self, entry_id: str) -> None:
        entry_sentences = self._sentences.pop(entry_id, None)
        self._entries.pop(entry_id, None)
        if entry_sentences:
            for token in set().union(*entry_sentences):
                ids = self._by_token.get(token)
                if ids is not None:
                    ids.discard(entry_id)

    def candidates(
        self, entry_sentences: list[set[str]], limit: int
    ) -> list[tuple[MemoryEntry, list[set[str]]]]:
        """Entries sharing the most statement tokens, best first."""
        counts: dict[str, int] = {}
        for token in set().union(*entry_sentences) if entry_sentences else set():
            for entry_id in self._by_token.get(token, ()):
                counts[entry_id] = counts.get(entry_id, 0) + 1
        ranked = sorted(counts, key=lambda i: counts[i], reverse=True)[:limit]
        return [(self._entries[i], self._sentences[i]) for i in ranked]


def same_identity(left: MemoryEntry, right: MemoryEntry) -> bool:
    """Same scope and tenant identity; session is provenance, not identity.

    A value restated in a later session is the canonical update shape,
    so ``session_id`` deliberately does not partition linking — but one
    user's statement must never retire another user's fact.
    """
    if left.scope != right.scope:
        return False
    return all(
        (left.metadata or {}).get(key) == (right.metadata or {}).get(key)
        for key in ("user_id", "shared")
    )


def is_authoritative_entry(entry: MemoryEntry) -> bool:
    """Only declared, unquarantined entries take part in linking."""
    return (
        (entry.metadata or {}).get("authoritative") is not False
        and not entry.requires_verification
        and entry.superseded_by is None
        and not entry.archived
    )
