"""Starts each outside job once, however often the process that wants its result dies."""

import sqlite3
import threading
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from autonode_core.errors import AutoNodeError

T = TypeVar("T")


class JobFailed(AutoNodeError):
    """The job itself went wrong or was stopped, so starting it again unchanged is no use."""

    def __init__(self, message: str) -> None:
        super().__init__("job_failed", message)

    def __reduce__(self) -> tuple[type, tuple[str]]:  # type: ignore[override]
        return type(self), (self.message,)


class Stopped(AutoNodeError):
    """Someone suspended or stopped automatic training while a step was under way."""

    def __init__(self, message: str) -> None:
        super().__init__("stopped", message)


class Permit(Protocol):
    """Asked by a step while it runs, because a step can take hours."""

    def require(self) -> None:
        """Raises Stopped unless another job may start."""
        ...

    def ended(self) -> bool:
        """Whether jobs that already run must be cancelled."""
        ...


class Always:
    """For work that no switch controls."""

    def require(self) -> None:
        pass

    def ended(self) -> bool:
        return False


class Call(Protocol):
    """A job running elsewhere, such as a modal.FunctionCall."""

    @property
    def object_id(self) -> str: ...


class Claims(Protocol):
    """A small store that every worker shares, such as a modal.Dict."""

    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool: ...

    def get(self, key: str) -> Any: ...

    def pop(self, key: str) -> Any: ...


class JobBook:
    """Remembers on disk which job was started for which step."""

    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA synchronous = FULL")
        # Two threads that want the same result share one job.
        self._turns: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, call TEXT)")

    def result(
        self,
        key: str,
        start: Callable[[], Call],
        attach: Callable[[str], Call],
        wait: Callable[[Call], Any],
    ) -> Any:
        """Wait for this step's job, and start it only if that was not done before.

        A job that failed is forgotten, so the next try starts a new one.
        """
        with self._lock:
            turn = self._turns[key]
        with turn:
            return self._result(key, start, attach, wait)

    def _result(
        self,
        key: str,
        start: Callable[[], Call],
        attach: Callable[[str], Call],
        wait: Callable[[Call], Any],
    ) -> Any:
        rows = self._do("SELECT call FROM calls WHERE key = ?", key)
        if not rows:
            call = start()
            # Dying right here leaves a job nobody remembers. run_once catches that case.
            self._do("INSERT INTO calls VALUES (?, ?)", key, call.object_id)
        else:
            call = attach(rows[0][0])
        try:
            return wait(call)
        except Exception:
            self._do("DELETE FROM calls WHERE key = ?", key)
            raise

    def _do(self, statement: str, *values: str) -> list[Any]:
        # One connection cannot serve two threads at once.
        with self._lock:
            return self._db.execute(statement, values).fetchall()

    def forget(self, lost: Callable[[str], bool]) -> list[str]:
        """Drop the jobs that ended with the run that started them, so they are started again."""
        gone = [
            key for key, call in self._db.execute("SELECT * FROM calls").fetchall() if lost(call)
        ]
        self._db.executemany("DELETE FROM calls WHERE key = ?", [(key,) for key in gone])
        return gone

    def close(self) -> None:
        self._db.close()


def run_once(
    claims: Claims, key: str, call_id: str, others_result: Callable[[str], T], work: Callable[[], T]
) -> T:
    """Runs on the worker. If another call already has this step, return that call's result."""
    if not claims.put(key, call_id, skip_if_exists=True):
        owner = claims.get(key)
        # The platform may restart a call on another machine under the same name.
        if owner is not None and owner != call_id:
            return others_result(owner)
    try:
        return work()
    except BaseException:
        claims.pop(key)
        raise
