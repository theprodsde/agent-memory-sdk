from __future__ import annotations

import asyncio
import builtins
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryDecision, MemoryEntry, MemoryScope
from agent_memory.streaming import ResolveStreamEvent, aiter_resolve_events

if TYPE_CHECKING:
    from agent_memory.manager import Memory

log = get_logger(__name__)


class IsolationMode(str, Enum):
    """Controls how memories are shared between agents on the same store.

    * ``SHARED``     — every agent can read and search all memories.
    * ``NAMESPACED`` — agents see their own memories plus any marked
                       ``global=True`` (or memories with no ``agent_id``).
    * ``ISOLATED``   — agents see only the memories they created.
    """

    SHARED = "shared"
    NAMESPACED = "namespaced"
    ISOLATED = "isolated"


@dataclass
class AgentInfo:
    agent_id: str
    name: str | None = None
    scope: MemoryScope = MemoryScope.USER


class MultiAgentMemory:
    """Agent-scoped view over a shared :class:`~agent_memory.manager.Memory` store.

    Each agent has an ``agent_id`` that is stamped into
    ``entry.metadata["agent_id"]`` when the agent calls :meth:`remember`.
    The :attr:`isolation` mode controls which stored entries the agent can
    read back via :meth:`list`.

    Usage::

        shared_mem = Memory(persist_dir=".agent_memory")

        agent_a = MultiAgentMemory(shared_mem, agent_id="agent-a")
        agent_b = MultiAgentMemory(shared_mem, agent_id="agent-b")

        agent_a.remember("What is 2+2?", "4")
        agent_a.broadcast("company name", "Acme Inc.", type="fact")

        # agent_b sees only its own + global memories (NAMESPACED default)
        entries = agent_b.list()
    """

    def __init__(
        self,
        memory: Memory,
        agent_id: str,
        *,
        isolation: IsolationMode = IsolationMode.NAMESPACED,
    ) -> None:
        self._memory: Memory = memory
        self.agent_id = agent_id
        self.isolation = isolation

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        agent_id: str,
        *,
        isolation: IsolationMode = IsolationMode.NAMESPACED,
        **memory_kwargs: Any,
    ) -> MultiAgentMemory:
        """Create a new :class:`~agent_memory.manager.Memory` and wrap it."""
        from agent_memory.manager import Memory

        return cls(Memory(**memory_kwargs), agent_id=agent_id, isolation=isolation)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def remember(
        self,
        query: str,
        response: str,
        *,
        global_memory: bool = False,
        **kwargs: Any,
    ) -> MemoryEntry:
        """Store a memory tagged with this agent's ID.

        Set ``global_memory=True`` to make the entry visible to all agents
        (regardless of isolation mode).
        """
        metadata: dict[str, Any] = dict(kwargs.pop("metadata", None) or {})
        metadata["agent_id"] = self.agent_id
        # Only the explicit flag may broadcast: caller metadata carrying
        # global=True must not widen visibility behind the caller's back.
        metadata.pop("global", None)
        if global_memory:
            metadata["global"] = True
        return self._memory.remember(query, response, metadata=metadata, **kwargs)

    async def aremember(
        self,
        query: str,
        response: str,
        *,
        global_memory: bool = False,
        **kwargs: Any,
    ) -> MemoryEntry:
        return await asyncio.to_thread(
            self.remember, query, response, global_memory=global_memory, **kwargs
        )

    def broadcast(
        self,
        query: str,
        response: str,
        **kwargs: Any,
    ) -> MemoryEntry:
        """Store a memory that is visible to ALL agents (shortcut for ``global_memory=True``)."""
        return self.remember(query, response, global_memory=True, **kwargs)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def resolve(self, query: str, **kwargs: Any) -> MemoryDecision:
        """Resolve *query* against only the memories this agent may see.

        The isolation filter is applied during retrieval, not after the
        decision: a decision computed over another agent's memories would leak
        it through ``decision.response`` even if the entry were stripped
        afterwards. A caller ``where`` is ANDed with the isolation filter —
        it can narrow the view, never widen it.
        """
        kwargs["where"] = self._where(kwargs.get("where"))
        return self._memory.resolve(query, **kwargs)

    async def aresolve(self, query: str, **kwargs: Any) -> MemoryDecision:
        return await asyncio.to_thread(self.resolve, query, **kwargs)

    def _where(
        self, extra: Callable[[MemoryEntry], bool] | None
    ) -> Callable[[MemoryEntry], bool]:
        if extra is None:
            return self.visible
        return lambda entry: self.visible(entry) and extra(entry)

    def stream_resolve(
        self, query: str, **kwargs: Any
    ) -> Iterator[ResolveStreamEvent]:
        """Streaming resolve against only what this agent may see (#27).

        The isolation filter is ANDed with any caller ``where`` — a
        caller filter can narrow the view, never widen it — and applied
        before scoring, so provisional candidates cannot leak another
        agent's memories.
        """
        kwargs["where"] = self._where(kwargs.get("where"))
        yield from self._memory.stream_resolve(query, **kwargs)

    def astream_resolve(
        self, query: str, **kwargs: Any
    ) -> AsyncIterator[ResolveStreamEvent]:
        """Async version of stream_resolve(); retrieval runs off-loop."""
        return aiter_resolve_events(lambda: self.stream_resolve(query, **kwargs))

    def visible(self, entry: MemoryEntry) -> bool:
        """True if *entry* is readable by this agent under the isolation mode."""
        if self.isolation == IsolationMode.SHARED:
            return True
        agent_id = entry.metadata.get("agent_id")
        if self.isolation == IsolationMode.ISOLATED:
            return agent_id == self.agent_id
        return agent_id == self.agent_id or bool(entry.metadata.get("global")) or agent_id is None

    def list(
        self,
        limit: int = 100,
        offset: int = 0,
        **kwargs: Any,
    ) -> builtins.list[MemoryEntry]:
        """List memories visible to this agent under the current isolation mode."""
        all_entries = self._memory.list(limit=10_000, **kwargs)
        visible = self._filter_by_isolation(all_entries)
        return visible[offset : offset + limit]

    def get(self, memory_id: str) -> MemoryEntry | None:
        entry = self._memory.get(memory_id)
        if entry is None:
            return None
        visible: builtins.list[MemoryEntry] = self._filter_by_isolation([entry])
        return visible[0] if visible else None

    def forget_all(self) -> int:
        """Delete every memory owned by this agent. Returns the count deleted.

        Other agents' memories are untouched, including ones this agent can
        read under :attr:`IsolationMode.NAMESPACED`.
        """
        deleted = self._memory.forget_where(
            where=lambda entry: entry.metadata.get("agent_id") == self.agent_id
        )
        log.debug("forget_all  agent=%s  deleted=%d", self.agent_id, deleted)
        return deleted

    async def aforget_all(self) -> int:
        """Async version of forget_all()."""
        return await asyncio.to_thread(self.forget_all)

    def forget(self, memory_id: str) -> bool:
        """Delete a memory if owned by this agent."""
        entry = self._memory.get(memory_id)
        if not entry:
            return False
        if (
            self.isolation != IsolationMode.SHARED
            and entry.metadata.get("agent_id") != self.agent_id
        ):
            return False
        return self._memory.forget(memory_id)

    # ------------------------------------------------------------------
    # Coordination helpers
    # ------------------------------------------------------------------

    def transfer_memory(
        self, memory_id: str, target_agent_id: str
    ) -> MemoryEntry | None:
        """Transfer ownership of a memory to *target_agent_id*.

        Only the owning agent can transfer.  Returns the updated entry or
        ``None`` if the memory does not exist or is not owned by this agent.
        """
        entry = self._memory.get(memory_id)
        if not entry:
            return None
        if entry.metadata.get("agent_id") != self.agent_id:
            return None
        entry.metadata["agent_id"] = target_agent_id
        entry.metadata["transferred_from"] = self.agent_id
        return self._memory.store.update(entry)

    def agents_with_memories(self) -> builtins.list[str]:
        """Return sorted list of agent IDs that have stored memories."""
        entries = self._memory.list(limit=10_000)
        return sorted(
            {
                str(e.metadata.get("agent_id"))
                for e in entries
                if e.metadata.get("agent_id")
            }
        )

    def stats(self) -> dict[str, Any]:
        """Store-level stats (backend-dependent aggregates)."""
        return self._memory.stats()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _filter_by_isolation(
        self, entries: builtins.list[MemoryEntry]
    ) -> builtins.list[MemoryEntry]:
        return [entry for entry in entries if self.visible(entry)]
