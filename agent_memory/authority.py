"""Temporal authority: who may mutate a resource's state, as of now.

Provenance (``agent_memory.provenance``) answers "what kind of source
asserted this?" — tool output is evidence, a user declaration is state.
Authority answers a different question: "*which* authenticated actor may
change this resource's state at this moment?" Ownership moves; a former
owner making a genuinely new assertion after a transfer is not a
re-quote and not an injection, and recency alone cannot tell their
assertion from the current owner's. (Case proposed by henrygers on
mem0ai/mem0#7453.)

The rule is declared per resource, never assumed: a resource with no
binding behaves exactly as before. The one rule implemented is
``current_owner_only`` — only the resource's current owner may mutate
its state. A non-owner assertion is retained as quarantined evidence
(``requires_verification``, ``metadata["authoritative"]`` is False,
never served as current state, cannot supersede) so the attempt stays
auditable; an explicit non-owner supersede is refused before anything
is stored. A governed write with no actor is unauthorised: identity is
supplied by the calling system, and absence of identity is never
read as the owner.

Honest limits: the SDK does not authenticate actors — identity is
supplied by the calling system, and a caller that lets Mallory pass
``actor="alice"`` has an authentication bug this layer cannot see.
Only ``current_owner_only`` is implemented (no roles, delegation, or
expiring grants). Binding lookup scans the store (10k-row window, the
same bound attribute supersession uses), so a binding buried under
more than 10k newer rows in one tenant would be missed; a dedicated
table is the scale fix if that bound ever bites.

Bindings persist in the store as quarantined system entries tagged
``authority-binding`` (never served, deleted with their tenant scope),
so authority survives reopening the store on every backend without a
second storage engine. The binding records its transfer history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The declared authority rule: only the current owner may mutate.
CURRENT_OWNER_ONLY = "current_owner_only"
SUPPORTED_RULES = frozenset({CURRENT_OWNER_ONLY})

BINDING_TAG = "authority-binding"


@dataclass
class AuthorityBinding:
    """Who may mutate one resource, and how that came to be."""

    resource: str
    owner: str
    rule: str = CURRENT_OWNER_ONLY
    history: list[dict[str, Any]] = field(default_factory=list)

    def may_mutate(self, actor: str | None) -> bool:
        """True only for the current owner under the declared rule."""
        return actor is not None and actor == self.owner


def normalise_actor(actor: str | None) -> str | None:
    if actor is None:
        return None
    return actor.strip() or None
