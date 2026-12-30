"""What every cycle has done so far, on disk, so a restart carries on instead of starting over.

It also holds the stop switch, which works whether or not a cycle is running.
"""

import fcntl
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path

from pydantic import Field

from autonode_core.contracts.base import Contract, Digest, Identifier, Name
from autonode_core.errors import ConflictError, PolicyViolation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cycles (
    cycle_id TEXT PRIMARY KEY,
    workflow TEXT NOT NULL,
    frozen TEXT NOT NULL,
    outcomes INTEGER NOT NULL,
    started REAL NOT NULL,
    ending TEXT,
    reason TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_cycle ON cycles (workflow) WHERE ending IS NULL;
CREATE TABLE IF NOT EXISTS steps (
    cycle_id TEXT NOT NULL,
    step TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    result TEXT,
    PRIMARY KEY (cycle_id, step)
);
CREATE TABLE IF NOT EXISTS holdouts (
    holdout TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS controls (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow TEXT NOT NULL,
    state TEXT NOT NULL,
    changed_by TEXT NOT NULL,
    reason TEXT NOT NULL,
    changed REAL NOT NULL
);
"""


class Control(StrEnum):
    RUNNING = "running"
    # No new step starts. The cycle carries on after a resume.
    SUSPENDED = "suspended"
    # The open cycle ends, a rollout in progress is withdrawn, and no cycle starts.
    STOPPED = "stopped"


class Ending(StrEnum):
    PROMOTE = "promote"
    RETAIN = "retain"
    QUARANTINE = "quarantine"
    # A person has to look.
    PAUSE = "pause"
    ROLLBACK = "rollback"


class Frozen(Contract):
    """Everything a cycle depends on, fixed when it starts. The same content is the same cycle."""

    workflow: Name
    # The bundle in use, which the candidate would replace.
    parent: Digest
    # Last ledger position included, and how many known outcomes that covers.
    cutoff: int = Field(ge=0)
    outcomes: int = Field(ge=0)
    trigger: str = Field(min_length=1)
    # Digests of the access policy, pass marks, task definition and so on.
    policies: dict[Name, Digest] = Field(min_length=1)

    @property
    def cycle_id(self) -> str:
        return self.digest()


class Cycle(Contract):
    cycle_id: Identifier
    frozen: Frozen
    ending: Ending | None = None
    reason: str | None = None


class Pace(Contract):
    """How often cycles may start."""

    minimum_seconds_between: float = Field(ge=0)
    # Known outcomes since the previous cycle, whatever its ending. Repeating a cycle on the same
    # evidence only gives chance another try.
    minimum_new_outcomes: int = Field(ge=1)


class Journal:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self._path, self._clock = path, clock
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._lock = threading.RLock()
        self._db.executescript(_SCHEMA)
        # A result must survive a power cut before anything is built on it.
        self._db.execute("PRAGMA synchronous = FULL")

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _writing(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # The switch

    def control(self, workflow: str) -> Control:
        with self._lock:
            row = self._db.execute(
                "SELECT state FROM controls WHERE workflow = ? ORDER BY position DESC LIMIT 1",
                (workflow,),
            ).fetchone()
        return Control(row[0]) if row else Control.RUNNING

    def set_control(self, workflow: str, state: Control, changed_by: str, reason: str) -> None:
        with self._writing():
            self._db.execute(
                "INSERT INTO controls (workflow, state, changed_by, reason, changed)"
                " VALUES (?, ?, ?, ?, ?)",
                (workflow, state, changed_by, reason, self._clock()),
            )
            if state is Control.STOPPED:
                # Ended here, so a later resume cannot revive a cycle that was stopped.
                self._db.execute(
                    "UPDATE cycles SET ending = ?, reason = ?"
                    " WHERE workflow = ? AND ending IS NULL",
                    (Ending.PAUSE, f"stopped by {changed_by}: {reason}", workflow),
                )

    # Cycles

    @contextmanager
    def only_runner(self, workflow: str) -> Iterator[None]:
        """Held by one process at a time. The system releases it if that process dies."""
        with open(f"{self._path}.{workflow}.lock", "w") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ConflictError("already_running", f"another process runs {workflow}") from None
            yield

    def open(self, frozen: Frozen, pace: Pace) -> Cycle:
        """Start this cycle, or return it if it exists already."""
        with self._writing():
            known = self.find(frozen.cycle_id)
            if known is not None:
                return known
            state = self.control(frozen.workflow)
            if state is not Control.RUNNING:
                raise PolicyViolation("automation_off", f"{frozen.workflow} is {state}")
            last = self._db.execute(
                "SELECT cycle_id, started, outcomes, ending FROM cycles"
                " WHERE workflow = ? ORDER BY rowid DESC LIMIT 1",
                (frozen.workflow,),
            ).fetchone()
            if last is not None:
                if last[3] is None:
                    raise ConflictError("cycle_open", f"{last[0]} has not ended")
                if self._clock() - last[1] < pace.minimum_seconds_between:
                    raise PolicyViolation("too_soon", "the previous cycle started recently")
                if frozen.outcomes - last[2] < pace.minimum_new_outcomes:
                    raise PolicyViolation("nothing_new", "too few outcomes since the last cycle")
            self._db.execute(
                "INSERT INTO cycles (cycle_id, workflow, frozen, outcomes, started)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    frozen.cycle_id,
                    frozen.workflow,
                    frozen.model_dump_json(),
                    frozen.outcomes,
                    self._clock(),
                ),
            )
            return Cycle(cycle_id=frozen.cycle_id, frozen=frozen)

    def find(self, cycle_id: str) -> Cycle | None:
        cycles = self._cycles("cycle_id = ?", cycle_id)
        return cycles[0] if cycles else None

    def unfinished(self, workflow: str) -> Cycle | None:
        """The cycle to carry on with after a restart."""
        cycles = self._cycles("workflow = ? AND ending IS NULL", workflow)
        return cycles[0] if cycles else None

    def history(self, workflow: str) -> list[Cycle]:
        return self._cycles("workflow = ?", workflow)

    def _cycles(self, where: str, value: str) -> list[Cycle]:
        with self._lock:
            rows = self._db.execute(
                f"SELECT cycle_id, frozen, ending, reason FROM cycles WHERE {where} ORDER BY rowid",
                (value,),
            ).fetchall()
        return [
            Cycle(
                cycle_id=row[0],
                frozen=Frozen.model_validate_json(row[1]),
                ending=row[2],
                reason=row[3],
            )
            for row in rows
        ]

    def end(self, cycle_id: str, ending: Ending, reason: str) -> Cycle:
        """The first ending stands, so a stop is never overwritten."""
        with self._writing():
            self._db.execute(
                "UPDATE cycles SET ending = ?, reason = ? WHERE cycle_id = ? AND ending IS NULL",
                (ending, reason, cycle_id),
            )
            cycle = self.find(cycle_id)
        assert cycle is not None
        return cycle

    # Steps

    def result(self, cycle_id: str, step: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                "SELECT result FROM steps WHERE cycle_id = ? AND step = ?", (cycle_id, step)
            ).fetchone()
        return row[0] if row else None

    def attempt(self, cycle_id: str, step: str, limit: int) -> bool:
        """Count an attempt before it is made, so one that kills the process counts too."""
        with self._writing():
            row = self._db.execute(
                "INSERT INTO steps (cycle_id, step, attempts) VALUES (?, ?, 1)"
                " ON CONFLICT DO UPDATE SET attempts = attempts + 1 WHERE attempts < ?"
                " RETURNING attempts",
                (cycle_id, step, limit),
            ).fetchall()
        return bool(row)

    def give_back(self, cycle_id: str, step: str) -> None:
        """An attempt that was interrupted on purpose did not fail."""
        with self._writing():
            self._db.execute(
                "UPDATE steps SET attempts = attempts - 1 WHERE cycle_id = ? AND step = ?",
                (cycle_id, step),
            )

    def save(self, cycle_id: str, step: str, result: str) -> None:
        with self._writing():
            self._db.execute(
                "UPDATE steps SET result = ? WHERE cycle_id = ? AND step = ?",
                (result, cycle_id, step),
            )

    def used_holdouts(self) -> frozenset[str]:
        with self._lock:
            return frozenset(row[0] for row in self._db.execute("SELECT holdout FROM holdouts"))

    def take_holdout(self, cycle_id: str, prepared: tuple[str, ...]) -> str | None:
        """Sealed cases are used for one cycle only. None when all of them are used."""
        with self._writing():
            mine = self._db.execute(
                "SELECT holdout FROM holdouts WHERE cycle_id = ?", (cycle_id,)
            ).fetchone()
            if mine:
                return str(mine[0])
            used = {row[0] for row in self._db.execute("SELECT holdout FROM holdouts")}
            for holdout in prepared:
                if holdout not in used:
                    self._db.execute("INSERT INTO holdouts VALUES (?, ?)", (holdout, cycle_id))
                    return holdout
        return None
