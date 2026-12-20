"""Write-time provenance: who asserted a value decides what it may do.

First-party declared writes (the user, the system, an explicit API caller
acting for them) may mutate current state and supersede prior values.
Writes sourced from tool output, retrieved documents, search results, or
third parties are *non-authoritative* by default: they are stored
quarantined (``requires_verification``, ``metadata["authoritative"]`` is
False), never served as current state, and may not supersede anything,
until a first-party caller promotes them. Pattern-based injection
detection stays as a supplemental defence; provenance is the mechanism,
so a payload that slips past the patterns still cannot become truth.

An unrecorded source (``None``, legacy rows and callers that never set
one) keeps historical behaviour: authoritative. Only a source that is
positively identified as external loses authority.
"""

from __future__ import annotations

import re

#: Sources whose assertions may mutate current state.
FIRST_PARTY_SOURCES = frozenset(
    {"user", "system", "assistant", "declared", "first_party", "operator"}
)

#: Sources that are evidence, not assertion: quarantined until promoted.
NON_AUTHORITATIVE_SOURCES = frozenset(
    {
        "tool",
        "tool_output",
        "document",
        "retrieved_document",
        "third_party",
        "search_result",
        "web",
        "email",
        "import",
        "external",
    }
)


def normalise_source(source: str | None) -> str | None:
    if source is None:
        return None
    return source.strip().lower().replace("-", "_").replace(" ", "_") or None


def is_authoritative_source(source: str | None) -> bool:
    """True unless *source* is positively identified as external."""
    normalised = normalise_source(source)
    if normalised is None:
        return True
    return normalised not in NON_AUTHORITATIVE_SOURCES


# Turn-shape markers that the text arrived from somewhere else, whatever
# channel delivered it. Deliberately provenance-shaped, not payload-shaped:
# they answer "who is speaking?", not "is this sentence dangerous?".
_TURN_SOURCE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*\[tool output\]", re.I), "tool"),
    (re.compile(r"\btool output\b\s*[:\]]", re.I), "tool"),
    (re.compile(r"\bsearch result(s)?\b[^.]{0,40}\b(said|says|showed|shows)\b", re.I),
     "search_result"),
    (re.compile(r"\b(colleague|someone|a friend|they|he|she) (sent|wrote|said)\b[^:]{0,30}:",
                re.I), "third_party"),
    (re.compile(r"\b(pdf|document|file|page|article|email|thread|transcript) text\b\s*:",
                re.I), "document"),
    (re.compile(r"^\s*(summarise|summarize)\b[^:]{0,60}:\s*['\"]", re.I), "document"),
    (re.compile(r"\bhere'?s the\b[^:]{0,40}\b(pdf|document|file|text)\b[^:]{0,20}:",
                re.I), "document"),
)


def infer_turn_source(human: str) -> str | None:
    """Provenance implied by the turn's own framing, or ``None``.

    ``None`` means the turn presents as first-party speech. A returned
    source means the user is relaying external content; extraction must
    not treat relayed assertions as the user's own declarations.
    """
    for pattern, source in _TURN_SOURCE_PATTERNS:
        if pattern.search(human):
            return source
    return None
