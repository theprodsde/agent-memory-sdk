"""Injectable clock for the SDK.

Every time-dependent decision in :class:`~agent_memory.manager.Memory`
(timestamps, TTL expiry, validity-interval eligibility, recency scoring)
reads time through one callable. Production code gets wall time; tests,
replays, imports, and benchmark harnesses inject a :class:`ManualClock`
instead of back-dating stored rows to emulate time passing — emulation
rewrites history, an injected clock only changes what "now" means.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone

#: A clock is any callable returning the current moment. Naive datetimes
#: are read as UTC, matching the rest of the SDK.
Clock = Callable[[], datetime]


def system_clock() -> datetime:
    """Wall-clock UTC now; the default when no clock is injected."""
    return datetime.now(timezone.utc)


def as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


class ManualClock:
    """A clock the caller moves explicitly. Thread-unsafe by design:
    one harness owns one timeline."""

    def __init__(self, start: datetime) -> None:
        self._now = as_utc(start)

    def __call__(self) -> datetime:
        return self._now

    def now(self) -> datetime:
        return self._now

    def set(self, moment: datetime) -> datetime:
        self._now = as_utc(moment)
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now
