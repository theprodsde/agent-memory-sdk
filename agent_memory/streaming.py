"""Streaming resolve events (#27).

``Memory.stream_resolve()`` yields one provisional ``candidates`` event when
retrieval finishes, then one final ``decision`` event carrying exactly the
:class:`~agent_memory.models.MemoryDecision` that ``resolve()`` returns.

The provisional/final distinction is the safety contract: candidates have
passed every eligibility filter (validity, TTL, provenance quarantine,
caller visibility, entity binding) but the policy thresholds have not run,
so the final decision may still abstain. Provisional candidates must not be
injected into a prompt. See ``docs/streaming-resolve.md``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from enum import Enum

from pydantic import BaseModel, Field

from agent_memory.logging_config import get_logger
from agent_memory.models import MemoryDecision, RetrievalResult

log = get_logger(__name__)


class ResolveEventKind(str, Enum):
    """Stage a :class:`ResolveStreamEvent` reports."""

    CANDIDATES = "candidates"
    DECISION = "decision"


class ResolveStreamEvent(BaseModel):
    """One stage of a streaming resolve.

    ``candidates`` events are provisional (``decision is None``);
    the single trailing ``decision`` event is final and mirrors
    ``decision.context`` in ``candidates``.
    """

    kind: ResolveEventKind
    stage: str
    provisional: bool
    candidates: list[RetrievalResult] = Field(default_factory=list)
    decision: MemoryDecision | None = None

    @classmethod
    def candidates_event(
        cls, candidates: list[RetrievalResult]
    ) -> ResolveStreamEvent:
        return cls(
            kind=ResolveEventKind.CANDIDATES,
            stage=ResolveEventKind.CANDIDATES.value,
            provisional=True,
            candidates=list(candidates),
        )

    @classmethod
    def decision_event(cls, decision: MemoryDecision) -> ResolveStreamEvent:
        return cls(
            kind=ResolveEventKind.DECISION,
            stage=ResolveEventKind.DECISION.value,
            provisional=False,
            candidates=list(decision.context),
            decision=decision,
        )


async def aiter_resolve_events(
    stream_factory: Callable[[], Iterator[ResolveStreamEvent]],
) -> AsyncIterator[ResolveStreamEvent]:
    """Yield sync stream events without blocking the event loop.

    Retrieval is synchronous and can block on store I/O, so the producer
    runs on a worker thread and hands events over through a queue. If the
    consumer stops early, the producer is asked to stop before advancing
    the stream again, so the decision is normally never computed (the
    same side-effect-free early exit as the sync stream); a resolve
    already in flight on the producer thread runs to completion and its
    events are discarded.
    """
    import threading

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[ResolveStreamEvent | BaseException | None] = (
        asyncio.Queue()
    )
    stop = threading.Event()

    def produce() -> None:
        stream = iter(stream_factory())
        try:
            while not stop.is_set():
                try:
                    event = next(stream)
                except StopIteration:
                    break
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except BaseException as exc:  # propagate to the consumer, don't swallow
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
            loop.call_soon_threadsafe(queue.put_nowait, None)

    producer = asyncio.create_task(asyncio.to_thread(produce))
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        # Never leave the producer task un-awaited: its exception (if any)
        # was already delivered through the queue above.
        if not producer.done():
            producer.add_done_callback(lambda task: task.exception())
        else:
            producer.exception()
