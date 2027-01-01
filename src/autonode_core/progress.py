"""Stops long work that will not finish in time, instead of paying for it until the time is up.

Whoever starts the work opens a Progress. The code that does it says how much there is to do and how
much is done. Without an open Progress, saying so does nothing.
"""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from autonode_core import live
from autonode_core.errors import AutoNodeError

# The first minutes of the real work are the trial. Nothing in them is thrown away.
TRIAL_SECONDS = 300.0
# The pace changes on the way, so an estimate slightly over the limit is no reason to stop.
SLACK = 1.2


class WillNotFinish(AutoNodeError):
    """At this pace the time is up long before the work is done."""


class Progress:
    def __init__(
        self,
        seconds: float,
        beat: Callable[[float], None] = lambda done: None,
        say: Callable[[float], None] = lambda total_seconds: None,
        trial_seconds: float = TRIAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """seconds is all the time there is, starting now. beat hears about every bit of progress,
        and say hears once how long everything will take."""
        self._clock, self._trial, self._beat, self._say = clock, trial_seconds, beat, say
        self._started = clock()
        self._ends = self._started + seconds
        self._lock = threading.Lock()
        self._said = False
        self._since: float | None = None
        self._done = self._planned = self._before = 0.0

    def expect(self, units: float, seconds: float | None = None) -> None:
        """There is this much more to do. seconds is a tighter limit for it."""
        with self._lock:
            self._planned += units
            if seconds is not None:
                self._ends = min(self._ends, self._clock() + seconds)

    def add(self, units: float) -> None:
        with self._lock:
            self._done += units
            self._beat(self._done)
            now = self._clock()
            if self._since is None:
                # Loading a model comes before this and says nothing about the pace.
                self._since, self._before = now, self._done
                return
            worked = now - self._since
            if worked < self._trial or self._done >= self._planned:
                return
            left = worked / (self._done - self._before) * (self._planned - self._done)
            total = now + left - self._started
            if not self._said:
                self._said = True
                self._say(total)
            allowed = self._ends - self._started
            if total > SLACK * allowed:
                raise WillNotFinish(
                    "will_not_finish",
                    f"this needs about {total / 60:.0f} minutes and may take {allowed / 60:.0f}",
                )


_open: Progress | None = None


@contextmanager
def watching(progress: Progress) -> Iterator[None]:
    """All work in this process counts, whichever thread does it."""
    global _open
    before, _open = _open, progress
    try:
        yield
    finally:
        _open = before


def expect(units: float, seconds: float | None = None) -> None:
    live.expect(units)
    if _open is not None:
        _open.expect(units, seconds)


def add(units: float = 1) -> None:
    live.add(units)
    if _open is not None:
        _open.add(units)
