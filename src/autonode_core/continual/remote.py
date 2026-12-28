"""Starts each outside job once, however often the process that wants its result dies."""

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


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
        row = self._db.execute("SELECT call FROM calls WHERE key = ?", (key,)).fetchone()
        if row is None:
            call = start()
            # Dying right here leaves a job nobody remembers. run_once catches that case.
            self._db.execute("INSERT INTO calls VALUES (?, ?)", (key, call.object_id))
        else:
            call = attach(row[0])
        try:
            return wait(call)
        except Exception:
            self._db.execute("DELETE FROM calls WHERE key = ?", (key,))
            raise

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
