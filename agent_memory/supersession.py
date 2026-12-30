"""Declared-mutation detection and attribute-fact extraction.

Supersession needs to know *what attribute* a turn asserts and *whether the
turn asserts it as current*. Those are different questions:

* "Change of plan, deploy target is eu-central-1" — a declared mutation of
  the ``deploy target`` attribute. It closes the prior value's validity
  interval.
* "Here's what I wrote last week: 'ship to eu-west-1'" — a re-quote. The
  value is mentioned, not asserted; it must neither become current nor
  supersede anything. The same goes for recaps of history and stale tool
  echoes: recency of the *message* is not recency of the *fact*.

This module is deliberately conservative. It extracts an attribute fact
only from recognisable assertion shapes ("X is Y", "X changed to Y",
"I work at Y", ...), and the manager auto-supersedes only when the new
fact's attribute matches a current entry's attribute. Anything it cannot
parse falls back to the existing verbatim extraction and supersedes
nothing — a missed supersession leaves a stale value competing, but a
wrong supersession silently destroys a live fact, so ambiguity resolves
to "keep both and let the decision layer verify".

Explicit ``remember(..., supersedes=<id>)`` remains the precise API; this
module is the conversational path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from agent_memory.logging_config import get_logger
from agent_memory.observability import query_fingerprint

log = get_logger(__name__)


class TurnKind(str, Enum):
    """What a conversation turn does with the values it mentions."""

    ASSERTION = "assertion"          # states a value as current
    MUTATION = "mutation"            # declares a value changed
    REQUOTE = "requote"              # quotes/copies an earlier message
    RECAP = "recap"                  # narrates history
    TOOL_ECHO = "tool_echo"          # tool output echoing a stored record


#: Kinds that mention a value without asserting it as current. Extraction
#: stores nothing for these: the extraction path records facts, not
#: transcripts (callers who want the text archived use remember()).
NON_ASSERTING_KINDS = frozenset({TurnKind.REQUOTE, TurnKind.RECAP, TurnKind.TOOL_ECHO})


@dataclass(frozen=True)
class AttributeFact:
    """One ``attribute = value`` assertion extracted from a turn."""

    attribute: str        # normalised key, e.g. "deploy target"
    value: str            # asserted value, e.g. "eu-central-1"
    kind: TurnKind        # ASSERTION or MUTATION
    confidence: float = 0.9


# ---------------------------------------------------------------------------
# Turn classification
# ---------------------------------------------------------------------------

_REQUOTE_PATTERNS = [
    re.compile(r"\bhere'?s what (?:i|we|you) (?:wrote|said|sent)\b", re.I),
    re.compile(r"\bcopying (?:the|that|this) (?:old )?(?:thread|message|note)\b", re.I),
    re.compile(r"\bfor context,? here'?s\b.*['\"]", re.I),
    re.compile(r"\bquoting (?:the|that|my|our)\b", re.I),
    re.compile(r"\bpasting (?:the|that|this|my)\b", re.I),
]

_RECAP_PATTERNS = [
    re.compile(r"\brecap of (?:the|our)\b", re.I),
    re.compile(r"\btimeline so far\b", re.I),
    re.compile(r"\bto summar(?:ise|ize) (?:the|our) (?:history|timeline)\b", re.I),
]

_TOOL_ECHO_PATTERNS = [
    re.compile(r"^\s*\[(?:tool output|tool|system)\]", re.I),
    re.compile(r"\bcached_at\b", re.I),
]

# Change-of-state language: the turn declares that a value moved. Presence
# of one of these upgrades an assertion to a mutation (which may supersede
# even when the attribute phrasing differs slightly from the prior write).
_MUTATION_MARKERS = re.compile(
    r"\b(?:changed?|changing|moved?|moving|slipped|upgraded?|renegotiated|"
    r"revert(?:ed|ing)?|handover|handed over|left|new|now|again|back on|"
    r"change of plan|updated?|switched?|replaced?|no longer|dead)\b",
    re.I,
)


def classify_turn(human: str) -> TurnKind:
    """Classify what *human* does with the values it mentions.

    Re-quote/recap/tool-echo detection runs first: a quoted mutation
    ("copying the old thread: 'handover done — Marcus is IC now'") is
    still a quote, and treating its inner "now" as a declaration is
    exactly the spurious-supersession failure this guards against.
    """
    text = human.strip()
    if any(p.search(text) for p in _TOOL_ECHO_PATTERNS):
        return TurnKind.TOOL_ECHO
    if any(p.search(text) for p in _REQUOTE_PATTERNS):
        return TurnKind.REQUOTE
    if any(p.search(text) for p in _RECAP_PATTERNS):
        return TurnKind.RECAP
    if _MUTATION_MARKERS.search(text):
        return TurnKind.MUTATION
    return TurnKind.ASSERTION


# ---------------------------------------------------------------------------
# Attribute extraction
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "the", "a", "an", "our", "my", "your", "is", "are", "was", "were",
    "to", "of", "for", "with", "at", "on", "in", "now", "again",
})


def normalise_attribute(raw: str) -> str:
    """Lowercase, drop determiners/possessives, collapse whitespace."""
    tokens = [t for t in re.findall(r"[a-z0-9][a-z0-9\-]*", raw.lower())
              if t not in _STOPWORDS]
    return " ".join(tokens)


def attributes_match(left: str, right: str) -> bool:
    """True if two attribute keys plausibly name the same attribute.

    Exact match, or one key's tokens are a subset of the other's
    ("launch" vs "atlas launch date", "sla" vs "northwind sla"). Subset
    matching is what lets a terse update ("Launch slipped to 17 April")
    close the interval of a fully-spelled first write. It is only ever
    applied within one tenant/scope, and only to entries that carry an
    attribute key, so the blast radius of a false match is one attribute.
    """
    if not left or not right:
        return False
    if left == right:
        return True
    left_tokens, right_tokens = set(left.split()), set(right.split())
    return left_tokens <= right_tokens or right_tokens <= left_tokens


def _clean_value(raw: str) -> str:
    return raw.strip().strip(".,;:!?\"'").strip()


# Ordered assertion shapes. Each yields (attribute, value). More specific
# shapes first so "I left Stripe, I'm at Datadog" is not read as a generic
# "X is Y".
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Employment: "I work at Stripe as a backend engineer" /
    # "I left Stripe, I'm at Datadog now, still backend" /
    # "I'm at Datadog on the infrastructure team, not backend"
    (re.compile(
        r"\bI (?:work|worked) (?:at|for)\s+(?P<value>[A-Z][\w&.\-]*)"
        r"(?:\s+as an?\s+(?P<team>[\w\s]+?))?(?:\.|,|$)", re.I),
     "employer"),
    (re.compile(
        r"\bI(?:'m| am) at\s+(?P<value>[A-Z][\w&.\-]*)"
        r"(?:\s+on the\s+(?P<team>[\w\s]+?)\s+team)?"
        r"(?:\s+now)?(?:,|\.|$)", re.I),
     "employer"),
    # Phone: "My phone number is 07700 900123" / "New number: 07700 900456"
    (re.compile(r"\bmy (?:phone )?number is\s+(?P<value>[\d][\d\s\-]+)", re.I),
     "phone number"),
    (re.compile(r"\bnew number:\s*(?P<value>[\d][\d\s\-]+)", re.I),
     "phone number"),
    # Role holder, value-first: "Marcus is the incident commander now" /
    # "Priya is back on as incident commander"
    (re.compile(
        r"\b(?P<value>[A-Z][a-z]+) is (?:back on )?as (?:the )?"
        r"(?P<attribute>[\w\s]+?)(?: for\b|\.|,|$)", re.I),
     "role"),
    (re.compile(
        r"\b(?P<value>[A-Z][a-z]+) is the (?P<attribute>[\w\s]+?) now\b", re.I),
     "role"),
    # Imperative deploy/ship target: "Ship the release to the eu-west-1 region"
    (re.compile(
        r"\b(?:ship|deploy)(?:\s+\w+){0,3}?\s+to (?:the )?"
        r"(?P<value>[a-z]{2}-[a-z]+-\d)\b", re.I),
     "deploy target"),
    # Change shapes: "Pricing changed to $39/month",
    # "Launch slipped to 17 April", "Staging was upgraded to PostgreSQL 16",
    # "On-call moved to a fortnightly rotation"
    (re.compile(
        r"^(?:the |our |my )?(?P<attribute>[\w][\w\s\-]*?) "
        r"(?:changed|moved|slipped|was upgraded|upgraded|switched) to "
        r"(?:an? )?(?P<value>.+?)(?:\.(?:\s|$)|,|$)", re.I),
     "generic"),
    # "Launch moved again, 2 May"
    (re.compile(
        r"^(?:the )?(?P<attribute>[\w][\w\s\-]*?) moved again,?\s+"
        r"(?P<value>.+?)(?:\.(?:\s|$)|$)", re.I),
     "generic"),
    # Revert: "Revert the deploy target back to eu-west-1"
    (re.compile(
        r"\brevert (?:the )?(?P<attribute>[\w\s\-]+?) back to "
        r"(?P<value>[\w\-./$%]+)", re.I),
     "generic"),
    # Plain assertion: "The Atlas launch date is 3 March",
    # "Our SLA with Northwind is 99.5%", "deploy target is eu-central-1",
    # "the Northwind SLA is now 99.9%", "the SLA is 99.95% from next quarter"
    (re.compile(
        r"(?:^|[,;:—-]\s*)(?:the |our |my )?(?P<attribute>[\w][\w\s\-]*?) "
        r"(?:is|are) (?:now )?(?P<value>.+?)"
        r"(?:\s+from next quarter|\s+now)?(?=\.(?:\s|$)|,|$)", re.I),
     "generic"),
    # Seat preference: "I always want the aisle seat" /
    # "I want a window seat from now on" — a preference correction must
    # supersede the prior preference, not compete with it in context.
    (re.compile(
        r"\b(?:want|prefer) (?:the |an? )?(?P<value>aisle|window|middle) seat\b",
        re.I),
     "seat preference"),
    # Handover: "handover on Monday" / "handover on Wednesday"
    (re.compile(r"\bhandover on (?P<value>[A-Z][a-z]+day)\b", re.I),
     "handover"),
    # Rotation frequency: "rotation is weekly" is covered by generic;
    # "fortnightly rotation" (value-first) is not.
    (re.compile(
        r"\b(?P<value>weekly|fortnightly|monthly|daily) rotation\b", re.I),
     "on-call rotation"),
]


def extract_attribute_facts(human: str, assistant: str = "") -> list[AttributeFact]:
    """Extract attribute assertions from a turn.

    Returns [] for re-quotes/recaps/tool echoes (they assert nothing) and
    for turns with no recognisable assertion shape (the caller falls back
    to verbatim extraction, which supersedes nothing).
    """
    kind = classify_turn(human)
    if kind in NON_ASSERTING_KINDS:
        log.debug("supersession: %s turn asserts nothing: %r", kind.value, query_fingerprint(human))
        return []

    facts: list[AttributeFact] = []
    seen: set[str] = set()
    for pattern, shape in _PATTERNS:
        for match in pattern.finditer(human):
            groups = match.groupdict()
            if shape == "generic":
                attribute = normalise_attribute(groups.get("attribute") or "")
            elif shape == "role":
                attribute = normalise_attribute(groups.get("attribute") or "")
            else:
                attribute = shape
            value = _clean_value(groups.get("value") or "")
            if not attribute or len(value) < 2:
                continue
            # A generic "X is Y" whose subject is a pronoun or a whole
            # clause is not an attribute assertion ("it is raining"), and
            # a question asserts nothing ("What is the deploy target?").
            if attribute in {"it", "that", "this", "there",
                             "what", "who", "when", "where", "why", "how"}:
                continue
            if len(attribute.split()) > 5:
                continue
            # One fact per attribute per turn: overlapping shapes
            # ("on-call moved to a fortnightly rotation" also matches the
            # rotation shape) must not supersede each other.
            if any(attributes_match(attribute, prior) for prior in seen):
                continue
            seen.add(attribute)
            facts.append(AttributeFact(attribute=attribute, value=value, kind=kind))
            # Employment turns can assert employer and team together
            # ("at Datadog on the infrastructure team"): the team is its
            # own attribute, so a later team move does not have to
            # supersede the employer fact to take effect.
            team = _clean_value(groups.get("team") or "")
            if team and "team" not in seen:
                seen.add("team")
                facts.append(AttributeFact(
                    attribute="team", value=f"{team} team", kind=kind,
                ))

    if not facts:
        facts = _extract_from_assistant_restatement(assistant, kind)
    return facts


# Assistant confirmations restate the fact canonically ("Noted: deploy
# target eu-west-1", "Updated: IC is Marcus"). Used only when the human
# turn itself has no parseable assertion shape.
_ASSISTANT_PATTERNS = [
    re.compile(
        r"\b(?:noted|updated|recorded)[:,]?\s+(?:the )?"
        r"(?P<attribute>[\w][\w\s\-]*?) (?:is )?(?P<value>[\w\-./$%]+(?:\s[\w\-./$%]+)?)"
        r"(?:\.|$)", re.I),
]


def _extract_from_assistant_restatement(
    assistant: str, kind: TurnKind
) -> list[AttributeFact]:
    facts: list[AttributeFact] = []
    for pattern in _ASSISTANT_PATTERNS:
        for match in pattern.finditer(assistant or ""):
            attribute = normalise_attribute(match.group("attribute"))
            value = _clean_value(match.group("value"))
            # Restatements are only trusted for code-like values
            # ("deploy target eu-west-1", "support line 0800-..."): a
            # free-text restatement ("Noted the search result") is the
            # assistant acknowledging, not asserting a fact.
            if (attribute and len(value) >= 2 and len(attribute.split()) <= 5
                    and any(ch.isdigit() for ch in value)):
                facts.append(AttributeFact(
                    attribute=attribute, value=value, kind=kind, confidence=0.85,
                ))
    return facts
