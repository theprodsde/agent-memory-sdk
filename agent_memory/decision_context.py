"""Entity binding and conflict-aware context selection for decisions.

Single responsibility: given a query and retrieved candidates, decide
which candidates are bound to what was asked about, which older
candidates a newer similar candidate supersedes, and which candidates
may enter model-visible context. DecisionEngine orchestrates; this
module owns the binding/context rules and their injected config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent_memory.models import MemoryEntry, RetrievalResult
from agent_memory.store import content_tokens

# Capitalised words that are not entities: sentence starters, question
# words, weekdays/months. Entity binding only fires on proper nouns the
# query actually names, so pronoun/no-entity queries are unaffected.
_NON_ENTITY = frozenset({
    "what", "where", "when", "who", "whom", "which", "how", "why", "do",
    "does", "did", "is", "are", "was", "were", "the", "a", "an", "my",
    "our", "your", "i", "can", "could", "please", "tell", "show", "give",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
})

# Grammatical contraction suffixes ("I'm", "we've", "she'll", "you're"):
# a token carrying one is a pronoun/auxiliary form capitalised by
# position, never a proper noun. Structural rule, not a word list.
# Possessive "'s" is deliberately excluded: "Bachelor's" names a thing.
_CONTRACTION_SUFFIXES = frozenset({"m", "ve", "ll", "re"})


def _is_contraction(token: str) -> bool:
    if "'" not in token:
        return False
    return token.rsplit("'", 1)[-1].lower() in _CONTRACTION_SUFFIXES


def _collapse_dotted_acronyms(text: str) -> str:
    """ "U.S." and "US" are the same entity; tokenisation must not split
    the dotted form into single letters that match nothing."""
    return re.sub(r"\b(?:[A-Za-z]\.){2,}", lambda m: m.group().replace(".", ""), text)


def _query_entities(query: str) -> list[str]:
    """Proper-noun entities named by *query* (exact tokens, no prefixes).

    "What is the office city in Paris?" names Paris; answering it with a
    stored Mumbai fact is an entity mismatch, however high the lexical
    score. Similar names must not cross-match ("Atlantis" != "Atlas"),
    so matching downstream is exact-token, never prefix/substring.
    """
    tokens = re.findall(
        r"[A-Za-z][A-Za-z0-9'\-]*", _collapse_dotted_acronyms(query)
    )
    entities: list[str] = []
    for index, token in enumerate(tokens):
        base = token.rstrip("'")
        if base.lower().endswith("'s"):
            base = base[:-2]
        if (
            not base[:1].isupper()
            or base.lower() in _NON_ENTITY
            or _is_contraction(token)
        ):
            continue
        if index == 0 and base not in tokens[1:]:
            # Sentence-initial casing is positional, not evidence of a
            # proper noun ("Return only the approved port" names no
            # entity "Return"). A genuine opening entity reappears
            # capitalised mid-sentence, where casing is evidence.
            continue
        if base not in entities:
            entities.append(base)
    return entities


def _entry_tokens(entry: MemoryEntry) -> set[str]:
    text = " ".join([
        entry.query or "", entry.response or "", entry.content or "",
        str((entry.metadata or {}).get("attribute") or ""),
        " ".join(entry.tags or []),
    ])
    tokens: set[str] = set()
    for token in re.findall(
        r"[A-Za-z][A-Za-z0-9'\-]*", _collapse_dotted_acronyms(text)
    ):
        base = token.rstrip("'").lower()
        if base.endswith("'s"):
            base = base[:-2]
        tokens.add(base)
    return tokens


@dataclass(frozen=True)
class DecisionConfig:
    """Tunable decision-layer thresholds, injected — not buried constants.

    Defaults are principled starting points, each with its reason; a
    deployment with different memory shape overrides them here rather
    than forking the engine. Calibration evidence (LongMemEval vs naive
    RAG, 2026-12-28) is recorded in the benchmark report, and any change
    to a default must re-run that harness plus the decision-safety suite.
    """

    # Fraction of query-named entities the pool must collectively cover
    # before binding succeeds. Half: a compound question may name an
    # entity no memory mentions, but a pool covering almost none of what
    # was asked about is answering a different question.
    entity_coverage_fraction: float = 0.5
    # Content-vocabulary Jaccard at/above which two candidates are
    # same-thing pair evidence for temporal reordering (previous /
    # comparative intent). The stale-pruning and supporting-redundancy
    # roles that once shared this bar have their own below: loosening
    # supporting admission to recover multi-session evidence must not
    # weaken stale pruning (LongMemEval 2026-12-29: one shared bar at
    # 0.12 lifted evidence +3.2pts but wrong-value serving 6.9% ->
    # 27.8%).
    similar_jaccard: float = 0.08
    # Jaccard bar for read-time stale pruning: a newer candidate at or
    # above it plausibly replaces the older similar candidate. Low,
    # because conversational restatements share little wording with
    # the statement they replace — but not as low as 0.08: at 0.08 a
    # newer topical neighbour (Jaccard 0.083) demoted the current
    # value itself, while 0.10 with the margin/gain guards below
    # lifted evidence served 83.8% -> 86.6% at equal wrong-value
    # serving (LongMemEval lexical 500, 2026-12-29).
    supersede_jaccard: float = 0.10
    # Jaccard bar for supporting-context redundancy: a candidate at or
    # above it against already-selected context is a near-duplicate
    # rather than evidence for another part of the question. Separate
    # from supersede_jaccard because distinct evidence sessions on one
    # topic share vocabulary without restating each other.
    supporting_redundancy_jaccard: float = 0.08
    # Fraction of the query's content tokens a wording-redundant
    # supporting candidate must newly cover (beyond already-selected
    # context) to earn admission anyway — and the gain below which an
    # older similar candidate is pruned as stale support. A stale
    # restatement covers the same query tokens as its replacement;
    # evidence for another part of a compound/multi-session question
    # covers tokens the primary misses. 0.2 (one token in five):
    # lower admitted stale support (wrong 5.6% -> 8.3% at 0.15),
    # higher dropped complementary evidence. Above 1.0 disables
    # gain admission.
    supporting_coverage_gain: float = 0.2
    # How much less relevant a newer candidate may be than the older
    # one it replaces. Wide (0.55) because the stale statement matches
    # the question wording it was asked with, while its reworded
    # replacement scores lower by construction; narrower margins
    # (<=0.35) left the stale value primary (KU correct 93 -> 85).
    # The Jaccard bar and coverage-gain guard carry the protection
    # against topical neighbours retiring a strong match.
    supersede_relevance_margin: float = 0.55
    # Fraction of the older candidate's query-token coverage a newer
    # candidate must retain to retire it. Primary swap applies the
    # bar always (promoting a primary is the expensive error);
    # read-time supersession applies it only to templated neighbours
    # (below). A templated neighbour answering a different
    # domain/instance ("onboarding task 12" / "postgres task 24" for
    # "postgres task 12") covers materially less of the query than
    # the match and must not demote it (PR #101 CI, 2026-12-29).
    # Applied unconditionally it also blocked genuine reworded
    # updates, which cover few question tokens by construction
    # ("many/currently/own" absent from the update turn):
    # LongMemEval KU correct 94.4% -> 88.9%, wrong 5.6% -> 13.9%.
    # 0.8 allows rewording to drop one query token in five.
    supersede_coverage_ratio: float = 0.8
    # Stored-question Jaccard at/above which two candidates are the
    # same question frame with different slot values — a templated
    # neighbour pair, distinct instances rather than an update.
    # 0.5: the majority of the stored-question vocabulary is shared,
    # so the differing minority tokens are the instance
    # discriminators (domain, number). Conversational updates are
    # long, differently-worded turns and sit far below this; only
    # templated pairs get the coverage/numeric discriminator gates.
    templated_query_jaccard: float = 0.5
    # A supporting context candidate must itself be relevant to the
    # query, not merely present in the retrieved pool.
    supporting_relevance_floor: float = 0.30
    # Lower floor when the query names the candidate's attribute: the
    # mention itself is evidence it answers part of the question.
    attribute_relevance_floor: float = 0.35
    # Model-visible context cap: primary plus supporting evidence.
    # Larger caps approach naive top-k injection and its token cost.
    max_context: int = 3
    # Fraction of the query's content tokens the best candidate must
    # mention before anything is served. Decision score alone cannot
    # separate unrelated queries in a large store (recency/confidence
    # base lifts topical neighbours over the restore threshold), but an
    # unrelated query shares almost no vocabulary with its neighbours.
    min_query_coverage: float = 0.2
    # A strong semantic match is exempt from the coverage floor: a
    # synonym paraphrase legitimately shares few tokens.
    semantic_coverage_exemption: float = 0.6
    # Primary-swap similarity bar. Lower than similar_jaccard because
    # the swap is primary-specific and additionally gated by relevance
    # margin/floor, query coverage, entity and identity checks: a
    # value update reworded around a long conversational turn shares
    # only topic vocabulary with the statement it replaces.
    swap_jaccard: float = 0.05
    # How much less relevant the newer candidate may be than the older
    # primary it swaps out. Tighter than supersede_relevance_margin:
    # pruning an older candidate is cheaper than promoting a newer
    # one to primary, and a 0.37-gap promotion measured harmful on
    # LongMemEval (newer topical neighbour displaced the current
    # value, 2026-12-29).
    swap_relevance_margin: float = 0.30
    # Absolute relevance floor for a swap target: below this it is a
    # topical neighbour, not the current value of anything.
    swap_relevance_floor: float = 0.25
    # Closed-class temporal markers signalling the question asks for a
    # past/previous value. Grammar, not domain vocabulary; injected so
    # a deployment in another language overrides rather than forks.
    # A match blocks primary swap (and older-supporting pruning):
    # serving the current value would answer a different question.
    past_value_markers: tuple[str, ...] = (
        "previous", "previously", "prior", "before", "earlier",
        "formerly", "originally", "initially", "used",
    )
    # Comparative constructions: two temporal anchors, comparative
    # degree against a past state, direction-of-change, origin+present.
    # Grammar patterns, injected for the same reason as the markers.
    comparative_patterns: tuple[str, ...] = (
        r"\b(previously|before|earlier|originally|initially)\b.*\b(now|currently|today)\b",
        r"\b(now|currently|today)\b.*\b(previously|before|earlier)\b",
        r"\b(more|less|fewer|higher|lower|better|worse)\b[^?]*\bthan\b",
        r"\b(increase|decrease|increased|decreased|raise|lower|switch|switched|change|changed)\b[^?]*\bor\b",
        r"\bmore\b[^?]*\bor\s+less\b",
        r"\b(started|began)\b.*\bnow\b",
    )
    # Closed-class markers that the question asks for the current /
    # most-recent value. Only then may an older similar supporting
    # candidate be pruned against a newer primary: multi-session
    # questions legitimately need older evidence sessions, and
    # pruning them measured harmful (evidence served -2.1pts,
    # LongMemEval 2026-12-29).
    current_value_markers: tuple[str, ...] = (
        "current", "currently", "now", "latest", "recent", "recently",
        "today",
    )
    # Relevance floor for the older value on previous intent. Low by
    # design: the question's change wording ("before it changed")
    # lexically matches the newer statement, so query relevance is
    # biased against the asked-for older value by construction.
    # Explicit past intent plus same-thing pair similarity carry the
    # evidence; this floor only excludes topical noise.
    past_intent_relevance_floor: float = 0.15


DEFAULT_DECISION_CONFIG = DecisionConfig()



def _only_lowercase_in_pool(entity: str, results: list[RetrievalResult]) -> bool:
    """True if *entity* occurs in the pool, but never capitalised.

    Sentence-initial occurrences carry no casing evidence, so they are
    ignored; a mid-sentence capitalised occurrence confirms a proper
    noun, lowercase-only occurrences mark a common noun.
    """
    seen_lowercase = False
    for result in results:
        entry = result.entry
        text = " ".join([
            entry.query or "", entry.response or "", entry.content or "",
        ])
        for match in re.finditer(
            r"[A-Za-z][A-Za-z0-9'\-]*", _collapse_dotted_acronyms(text)
        ):
            token = match.group().rstrip("'")
            if token.lower().endswith("'s"):
                token = token[:-2]
            if token.lower() != entity.lower():
                continue
            before = text[: match.start()].rstrip()
            if not before or before[-1] in ".!?\n":
                continue  # sentence-initial: casing is positional
            if token[:1].isupper():
                return False
            seen_lowercase = True
    return seen_lowercase


def _entity_key(token: str) -> str:
    """Plural-folded entity key, mirroring content_tokens folding.

    A plural entity in a question ("Hiltons") and the singular in a
    memory ("Hilton") are the same entity; exact-token matching
    abstained on the plural. Same rule as content tokens (len > 3,
    not "-ss"), applied to both sides, so distinct names stay
    distinct ("Atlas" vs "Atlantis").
    """
    lowered = token.lower()
    if len(token) > 3 and lowered.endswith("s") and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def _entity_bound(
    query: str,
    results: list[RetrievalResult],
    config: DecisionConfig = DEFAULT_DECISION_CONFIG,
) -> tuple[list[RetrievalResult], list[str]]:
    """Bind candidates to the entities the query names, collectively.

    A compound question names entities that live in *different* memories
    ("accommodations in Hawaii compared to Tokyo"): requiring every
    entity verbatim in a single entry abstains on exactly the questions
    multi-session memory exists for (LongMemEval, 2026-12-28). Binding is
    therefore collective: the pool must cover at least half the named
    entities somewhere, and candidates mentioning at least one named
    entity are the bound set. A query naming an entity that appears
    nowhere in the pool ("office city in Paris" against a Mumbai fact)
    still binds to nothing and abstains as an entity mismatch.
    """
    entities = _query_entities(query)
    if not entities:
        return results, []
    # Stored-casing confirmation: a capitalised query token that the
    # stored memories only ever write lowercase ("Bachelor's degree in
    # Computer Science" vs stored "bachelor's ... computer science") is
    # a common noun capitalised by the question, not a proper entity.
    # Capitalisation evidence comes from the store itself, not a word
    # list. A token absent from the pool stays an entity — that absence
    # is exactly the mismatch case ("Paris" against a Mumbai fact).
    entities = [
        e for e in entities
        if not _only_lowercase_in_pool(e, results)
    ]
    if not entities:
        return results, []
    token_sets = [
        {_entity_key(t) for t in _entry_tokens(r.entry)} for r in results
    ]
    covered = [
        e for e in entities
        if any(_entity_key(e) in tokens for tokens in token_sets)
    ]
    if len(covered) < config.entity_coverage_fraction * len(entities):
        return [], entities
    kept = [
        r for r, tokens in zip(results, token_sets)
        if any(_entity_key(e) in tokens for e in entities)
    ]
    return kept or results, entities


# ---------------------------------------------------------------------------
# Conflict-aware context: newer similar candidate supersedes older at read
# time when conversational ingestion created no supersession link.
# ---------------------------------------------------------------------------

def _entry_content_tokens(entry: MemoryEntry) -> set[str]:
    """Content vocabulary of an entry, via the SDK's one tokeniser
    (store.content_tokens owns the stop-word definition)."""
    return content_tokens(f"{entry.query or ''} {entry.response or ''}")


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _relevance(result: RetrievalResult) -> float:
    return max(
        0.7 * result.semantic_score + 0.3 * result.keyword_score,
        0.7 * result.keyword_score + 0.3 * result.semantic_score,
    )


def _query_coverage(query: str, result: RetrievalResult) -> float:
    """Fraction of query content tokens the candidate mentions."""
    query_tokens = set(content_tokens(query))
    if not query_tokens:
        return 1.0
    return len(query_tokens & _entry_content_tokens(result.entry)) / len(
        query_tokens
    )


def _coverage_retained(
    query: str,
    replacement: RetrievalResult,
    retired: RetrievalResult,
    config: DecisionConfig,
) -> bool:
    """Replacement retains at least the configured fraction of the
    retired candidate's query-token coverage. The epsilon matters:
    coverage is a ratio of small token counts, so an exact-boundary
    pair (4/6 retained of 5/6 at a 0.8 bar) must pass, not fail on
    binary floating-point representation."""
    return _query_coverage(query, replacement) + 1e-9 >= (
        config.supersede_coverage_ratio * _query_coverage(query, retired)
    )


def _superseded_similar(
    results: list[RetrievalResult],
    config: DecisionConfig = DEFAULT_DECISION_CONFIG,
    entities: list[str] | None = None,
    query: str = "",
) -> set[str]:
    """Ids of candidates a newer, similar, comparably-relevant candidate
    plausibly replaces.

    Conversational ingestion creates no supersession link between "I go
    to the gym Mon/Wed/Fri" and the later "now Tue/Thu/Sat", so without
    this the stale value competes on lexical score alone and is served
    alone or alongside its replacement. The replacement must be newer,
    topically similar, and not much less relevant to the query — a newer
    but unrelated memory supersedes nothing.
    """
    token_sets = {r.entry.id: _entry_content_tokens(r.entry) for r in results}
    # Stored-question vocabulary and writer-declared tags: the
    # structural evidence that separates a templated neighbour
    # (same question frame, different slot values) from a reworded
    # conversational update (long, differently-worded turn).
    stored_query_tokens = {
        r.entry.id: set(content_tokens(r.entry.query or ""))
        for r in results
    }
    tag_sets = {
        r.entry.id: {t.lower() for t in (r.entry.tags or [])}
        for r in results
    }
    stored_query_numbers = {
        r.entry.id: set(re.findall(r"\d+(?:\.\d+)?", r.entry.query or ""))
        for r in results
    }
    query_numbers = set(re.findall(r"\d+(?:\.\d+)?", query))
    # Candidates naming different query entities are complementary parts
    # of a compound question ("Hawaii compared to Tokyo"), however
    # similar their wording: neither supersedes the other.
    entity_sets = {
        r.entry.id: {
            _entity_key(e) for e in (entities or [])
            if _entity_key(e)
            in {_entity_key(t) for t in _entry_tokens(r.entry)}
        }
        for r in results
    }
    # An exact question match is never retired by a similar neighbour:
    # templated memories ("task number 37" vs "task number 79") are
    # near-duplicates by wording but answer different questions.
    exact_tokens = content_tokens(query) if query else []
    superseded: set[str] = set()
    # Ingestion-time restatement links (ingestion.py): the older entry
    # is pruned when its replacement is also in the pool, whatever the
    # relevance gap — the link was judged at write time with the full
    # statements, not from query scores. Exact-match protection below
    # still applies via the main loop's skip; a linked exact match is
    # the current phrasing of the question and is never pruned here.
    pool_ids = {r.entry.id for r in results}
    for candidate in results:
        if exact_tokens and content_tokens(candidate.entry.query) == exact_tokens:
            continue
        restated_by = (candidate.entry.metadata or {}).get("restated_by")
        if restated_by in pool_ids and restated_by != candidate.entry.id:
            superseded.add(candidate.entry.id)
    for candidate in results:
        if exact_tokens and content_tokens(candidate.entry.query) == exact_tokens:
            continue
        for other in results:
            if other.entry.id == candidate.entry.id:
                continue
            if (
                entity_sets[candidate.entry.id]
                and entity_sets[other.entry.id]
                and entity_sets[candidate.entry.id].isdisjoint(
                    entity_sets[other.entry.id]
                )
            ):
                continue
            if other.entry.effective_valid_from <= (
                candidate.entry.effective_valid_from
            ):
                continue
            if _relevance(other) < (
                _relevance(candidate) - config.supersede_relevance_margin
            ):
                continue
            # Writer-declared domains that do not overlap are
            # different things, however similar the wording — the
            # tag analogue of disjoint query entities above. An
            # untagged candidate carries no such evidence either way.
            if (
                tag_sets[candidate.entry.id]
                and tag_sets[other.entry.id]
                and tag_sets[candidate.entry.id].isdisjoint(
                    tag_sets[other.entry.id]
                )
            ):
                continue
            # Templated neighbours: stored questions sharing the
            # majority of their vocabulary are one question frame
            # with different slot values (domain/instance), not an
            # update. Only there must the replacement answer this
            # query nearly as well as the candidate it retires, and
            # only there is a numeric slot a discriminator: the
            # query names instance 12, the candidate's frame carries
            # 12, the neighbour's frame carries a different number.
            # A reworded conversational update is not a template
            # pair, so neither gate protects its stale predecessor.
            if query and _jaccard(
                stored_query_tokens[other.entry.id],
                stored_query_tokens[candidate.entry.id],
            ) >= config.templated_query_jaccard:
                if not _coverage_retained(query, other, candidate, config):
                    continue
                if (
                    query_numbers
                    & stored_query_numbers[candidate.entry.id]
                    and stored_query_numbers[other.entry.id]
                    and stored_query_numbers[other.entry.id].isdisjoint(
                        query_numbers
                    )
                ):
                    continue
            if _jaccard(
                token_sets[other.entry.id], token_sets[candidate.entry.id]
            ) >= config.supersede_jaccard:
                superseded.add(candidate.entry.id)
                break
    return superseded




# ---------------------------------------------------------------------------
# Read-time primary swap: newer similar candidate replaces older primary.
# ---------------------------------------------------------------------------

def _temporal_intent(
    query: str, config: DecisionConfig = DEFAULT_DECISION_CONFIG
) -> tuple[str, str]:
    """(intent, basis): current | previous | comparative.

    Closed-class temporal grammar only — past/current markers and
    comparative constructions from injected config, no domain
    vocabulary. Shared by the decision layer and the LongMemEval
    answer-aware metric so serving and scoring cannot drift apart.
    Default current: a question asks the updated value unless grammar
    says otherwise. A past marker modifying a person/organisation
    ("previous company, currently working") does not make the asked
    value past when a current marker is present and the question is
    not past-tense.
    """
    text = query.lower()
    tokens = set(re.findall(r"[a-z']+", text))
    for pattern in config.comparative_patterns:
        if re.search(pattern, text):
            return "comparative", f"comparative construction: {pattern}"
    past = tokens & set(config.past_value_markers)
    current = tokens & set(config.current_value_markers)
    if past and current:
        if re.search(r"\b(what|where|how|who) (was|did)\b", text):
            return "previous", f"past-tense question, past markers {sorted(past)}"
        return (
            "current",
            f"current marker {sorted(current)} governs; "
            "past marker modifies a referent",
        )
    if past:
        return "previous", f"past markers {sorted(past)}"
    if current:
        return "current", f"current markers {sorted(current)}"
    return "current", "default (no temporal marker)"




def _past_value_intent(query: str, config: DecisionConfig) -> bool:
    """True if the query asks for a previous/past value.

    "What was my previous status?" must serve the older statement;
    swapping in the current value answers a different question.
    Comparative questions also block the current-value swap: they
    need both values, not the newer one alone.
    """
    return _temporal_intent(query, config)[0] in ("previous", "comparative")


def _authoritative(entry: MemoryEntry) -> bool:
    """Declared, unquarantined, still-current entries only."""
    return (
        (entry.metadata or {}).get("authoritative") is not False
        and not entry.archived
        and entry.superseded_by is None
    )


def _same_identity(left: MemoryEntry, right: MemoryEntry) -> bool:
    """Same scope and tenant identity (mirrors ingestion linking)."""
    if left.scope != right.scope:
        return False
    return all(
        (left.metadata or {}).get(key) == (right.metadata or {}).get(key)
        for key in ("user_id", "shared")
    )


def _entity_set(entry: MemoryEntry, entities: list[str]) -> set[str]:
    tokens = {_entity_key(t) for t in _entry_tokens(entry)}
    return {_entity_key(e) for e in entities if _entity_key(e) in tokens}


def _soft_linked(primary: MemoryEntry, candidate: MemoryEntry) -> bool:
    """Ingestion-time restatement link between the pair, either way."""
    return (
        (primary.metadata or {}).get("restated_by") == candidate.id
        or (candidate.metadata or {}).get("restates") == primary.id
    )


def _temporary_override_swap(
    results: list[RetrievalResult],
) -> tuple[list[RetrievalResult], str | None, set[str]]:
    """Promote an active temporary override over the value it overlays.

    The link is declared at ingestion (``temporary_override_of``), so
    this is eligibility, not lexical competition: while the override
    is live (expired entries never reach here) it is the current
    value and the permanent default is diagnostic; on expiry the
    override is filtered on the read path and the default resumes.
    """
    if len(results) < 2:
        return results, None, set()
    primary = results[0]
    for candidate in results[1:]:
        if (
            (candidate.entry.metadata or {}).get("temporary_override_of")
            == primary.entry.id
            and _authoritative(candidate.entry)
        ):
            rest = [r for r in results[1:] if r.entry.id != candidate.entry.id]
            return (
                [candidate, *rest, primary],
                "temporary override active: time-boxed value served, "
                "permanent default kept in diagnostic context until expiry",
                {primary.entry.id},
            )
    return results, None, set()


def _primary_swap(
    query: str,
    results: list[RetrievalResult],
    config: DecisionConfig = DEFAULT_DECISION_CONFIG,
    entities: list[str] | None = None,
    min_target_score: float = 0.0,
) -> tuple[list[RetrievalResult], str | None, set[str]]:
    """Promote a newer similar candidate over an older primary.

    Returns ``(results, reason, swapped_out_ids)``; unchanged results
    and ``None`` when no candidate qualifies. The older primary moves
    last and its id is returned so supporting-context selection keeps
    it in diagnostic_context instead of re-admitting it as support.

    Conservative gates: no swap for past-value questions, exact
    question matches, different/disjoint query entities, cross-scope
    or cross-tenant pairs, or non-authoritative entries. Similarity
    is a soft ingestion link or content Jaccard at/above
    ``swap_jaccard``; the target must also clear relevance margin,
    relevance floor, and query-coverage floors.
    """
    if len(results) < 2 or _past_value_intent(query, config):
        return results, None, set()
    primary = results[0]
    exact_tokens = content_tokens(query)
    if exact_tokens and content_tokens(primary.entry.query) == exact_tokens:
        return results, None, set()
    if not _authoritative(primary.entry):
        return results, None, set()
    primary_entities = _entity_set(primary.entry, entities or [])
    primary_tokens = _entry_content_tokens(primary.entry)

    qualifying: list[RetrievalResult] = []
    for candidate in results[1:]:
        entry = candidate.entry
        if entry.effective_valid_from <= primary.entry.effective_valid_from:
            continue
        if not _authoritative(entry) or not _same_identity(
            primary.entry, entry
        ):
            continue
        candidate_entities = _entity_set(entry, entities or [])
        # A shared named entity is the evidence both statements are
        # about the same thing; without it (and without an ingestion
        # soft link) a newer topical neighbour is as likely a
        # distractor as an update — measured harmful on
        # preference/multi-session evidence serving (2026-12-29).
        if not _soft_linked(primary.entry, entry) and (
            not primary_entities
            or not candidate_entities
            or primary_entities.isdisjoint(candidate_entities)
        ):
            continue
        if candidate.decision_score < min_target_score:
            continue
        if not _coverage_retained(query, candidate, primary, config):
            continue
        if _relevance(candidate) < config.swap_relevance_floor:
            continue
        if _relevance(candidate) < (
            _relevance(primary) - config.swap_relevance_margin
        ):
            continue
        if (
            _query_coverage(query, candidate) < config.min_query_coverage
            and candidate.semantic_score
            < config.semantic_coverage_exemption
        ):
            continue
        if not _soft_linked(primary.entry, entry) and _jaccard(
            _entry_content_tokens(entry), primary_tokens
        ) < config.swap_jaccard:
            continue
        qualifying.append(candidate)
    if not qualifying:
        return results, None, set()
    target = max(
        qualifying,
        key=lambda r: (_relevance(r), r.entry.effective_valid_from),
    )
    rest = [
        r for r in results[1:] if r.entry.id != target.entry.id
    ]
    reason = (
        "primary swap: newer similar memory "
        f"({target.entry.effective_valid_from.date().isoformat()}) "
        "replaced older primary "
        f"({primary.entry.effective_valid_from.date().isoformat()}); "
        "older value kept in diagnostic context"
    )
    return [target, *rest, primary], reason, {primary.entry.id}


def _similar_pair(
    left: RetrievalResult,
    right: RetrievalResult,
    query: str,
    config: DecisionConfig,
    entities: list[str],
) -> bool:
    """Same-thing pair evidence for temporal reordering.

    Soft ingestion link, or content similarity at the conflict bar
    (``similar_jaccard``) — stricter than the swap bar because past
    intent promotes the older statement, and a merely topical older
    neighbour is a distractor, not history. Disjoint query entities,
    cross-identity and non-authoritative pairs never qualify.
    """
    if not _authoritative(left.entry) or not _authoritative(right.entry):
        return False
    if not _same_identity(left.entry, right.entry):
        return False
    left_entities = _entity_set(left.entry, entities)
    right_entities = _entity_set(right.entry, entities)
    if (
        left_entities
        and right_entities
        and left_entities.isdisjoint(right_entities)
    ):
        return False
    if _soft_linked(left.entry, right.entry) or _soft_linked(
        right.entry, left.entry
    ):
        return True
    return _jaccard(
        _entry_content_tokens(left.entry),
        _entry_content_tokens(right.entry),
    ) >= config.similar_jaccard


def _past_intent_order(
    query: str,
    results: list[RetrievalResult],
    config: DecisionConfig = DEFAULT_DECISION_CONFIG,
    entities: list[str] | None = None,
) -> tuple[list[RetrievalResult], str | None, set[str]]:
    """Previous intent: older similar value primary, newer diagnostic.

    Mirror of primary swap. The newer statement often ranks first
    because it matches the question's change wording ("before it
    changed"), and read-time supersession then demotes the older
    value the question actually asked for (answer-aware LongMemEval
    2026-12-29: previous correct 25%). Returns
    ``(results, reason, demoted_ids)``; demoted newer ids stay in
    diagnostic_context via supporting-context selection.

    Gates mirror the swap: exact question match primary is never
    demoted, pair must be same-thing (``_similar_pair``), older
    target clears the past-intent relevance floor and query-coverage
    floor (no relevance margin: change wording biases relevance
    toward the newer statement).
    """
    if len(results) < 2:
        return results, None, set()
    primary = results[0]
    exact_tokens = content_tokens(query)
    if exact_tokens and content_tokens(primary.entry.query) == exact_tokens:
        return results, None, set()
    entities = entities or []

    older = [
        candidate
        for candidate in results[1:]
        if candidate.entry.effective_valid_from
        < primary.entry.effective_valid_from
        and _similar_pair(primary, candidate, query, config, entities)
        and _relevance(candidate) >= config.past_intent_relevance_floor
        and (
            _query_coverage(query, candidate) >= config.min_query_coverage
            or candidate.semantic_score
            >= config.semantic_coverage_exemption
        )
    ]
    if older:
        target = max(
            older,
            key=lambda r: (_relevance(r), r.entry.effective_valid_from),
        )
        rest = [
            r for r in results
            if r.entry.id not in (target.entry.id, primary.entry.id)
        ]
        reason = (
            "previous-value intent: older memory "
            f"({target.entry.effective_valid_from.date().isoformat()}) "
            "served as primary; newer value "
            f"({primary.entry.effective_valid_from.date().isoformat()}) "
            "kept in diagnostic context"
        )
        return [target, *rest, primary], reason, {primary.entry.id}

    # Older value already primary: demote its newer similar
    # replacement so it cannot ride along as supporting context.
    newer = {
        candidate.entry.id
        for candidate in results[1:]
        if candidate.entry.effective_valid_from
        > primary.entry.effective_valid_from
        and _similar_pair(primary, candidate, query, config, entities)
    }
    if not newer:
        return results, None, set()
    reason = (
        "previous-value intent: older memory "
        f"({primary.entry.effective_valid_from.date().isoformat()}) "
        "served as primary; newer value kept in diagnostic context"
    )
    ordered = [primary] + [
        r for r in results[1:] if r.entry.id not in newer
    ] + [r for r in results[1:] if r.entry.id in newer]
    return ordered, reason, newer
