"""Carries records from a live system to the ledger without ever making the live work wait.

offer() puts a record in memory and returns. One background thread writes it to a file on this
machine, then to the ledger. The file survives an outage of the ledger and a restart.
"""

import json
import queue
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from autonode_core.contracts.migrations import parse_record
from autonode_core.contracts.records import Record
from autonode_core.errors import AutoNodeError
from autonode_core.store.ledger import Session

_TABLE = """
CREATE TABLE IF NOT EXISTS waiting (
    number INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL, first_tried REAL
)
"""


class Collector:
    """open_session is called on the background thread, again after every failure."""

    def __init__(
        self,
        spool: Path,
        open_session: Callable[[], Session],
        in_memory: int = 10_000,
        on_disk: int = 1_000_000,
        patience_seconds: float = 3600,
        retry_seconds: float = 1.0,
    ) -> None:
        self._open_session = open_session
        self._on_disk = on_disk
        # How long a record may wait for one it refers to, which another process may still send.
        self._patience, self._retry = patience_seconds, retry_seconds
        self._memory: queue.Queue[Record] = queue.Queue(in_memory)
        self._spool = sqlite3.connect(spool, isolation_level=None, check_same_thread=False)
        self._spool.execute("PRAGMA journal_mode = WAL")
        self._spool.execute("PRAGMA synchronous = NORMAL")
        self._spool.execute(_TABLE)
        self._session: Session | None = None
        self._counts: Counter[str] = Counter()
        self._closing = threading.Event()
        # How many records are in memory or in the file.
        self._waiting: int = self._spool.execute("SELECT COUNT(*) FROM waiting").fetchone()[0]
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="autonode-capture", daemon=True)
        self._thread.start()

    def offer(self, record: Record) -> bool:
        """Never waits and never raises. False means that the record was dropped, and counted."""
        with self._changed:
            self._counts["offered"] += 1
            self._waiting += 1
        try:
            self._memory.put_nowait(record)
        except queue.Full:
            self._finish("dropped")
            return False
        return True

    def _finish(self, how: str, number: int = 1) -> None:
        with self._changed:
            self._counts[how] += number
            self._waiting -= number
            self._changed.notify_all()

    def count(self, what: str, number: int = 1) -> None:
        with self._changed:
            self._counts[what] += number

    @property
    def counts(self) -> dict[str, int]:
        """offered = dropped + stored + duplicates + refused:<code> + those still waiting."""
        with self._changed:
            return dict(self._counts)

    def settle(self, seconds: float) -> bool:
        """Wait until everything offered so far is stored or refused. For tests and shutdown."""
        with self._changed:
            return self._changed.wait_for(lambda: not self._waiting, seconds)

    def close(self, seconds: float = 5) -> None:
        """What is not delivered by then stays in the file for the next start."""
        self.settle(seconds)
        self._closing.set()
        self._thread.join(seconds)

    def _run(self) -> None:
        while not self._closing.is_set():
            try:
                self._keep()
                left = self._deliver()
            except Exception:
                # A full disk or a broken file must not end the capture for good.
                self.count("spool_failures")
                left = True
            self._closing.wait(self._retry if left else 0.01)
        try:
            self._keep()
        finally:
            self._spool.close()

    def _keep(self) -> None:
        """Move what is in memory to the file, in one write."""
        taken: list[Record] = []
        while len(taken) < 1000:
            try:
                taken.append(self._memory.get_nowait())
            except queue.Empty:
                break
        if not taken:
            return
        try:
            room = self._on_disk - self._spool.execute("SELECT COUNT(*) FROM waiting").fetchone()[0]
            kept = taken[: max(room, 0)]
            self._spool.execute("BEGIN")
            self._spool.executemany(
                "INSERT INTO waiting (body) VALUES (?)", [(r.model_dump_json(),) for r in kept]
            )
            self._spool.execute("COMMIT")
        except sqlite3.Error:
            if self._spool.in_transaction:
                self._spool.execute("ROLLBACK")
            self._finish("dropped", len(taken))
            raise
        if len(kept) < len(taken):
            self._finish("dropped", len(taken) - len(kept))

    def _deliver(self) -> bool:
        """Send everything in the file, oldest first. True if something still has to wait."""
        waiting, last = False, 0
        while rows := self._spool.execute(
            "SELECT number, body, first_tried FROM waiting WHERE number > ? ORDER BY number"
            " LIMIT 500",
            (last,),
        ).fetchall():
            for number, body, first_tried in rows:
                last = number
                try:
                    if self._session is None:
                        self._session = self._open_session()
                    stored = self._session.append(parse_record(json.loads(body)).record)
                    how = "duplicates" if stored.duplicate else "stored"
                except AutoNodeError as error:
                    if error.code == "missing_reference" and self._may_come(number, first_tried):
                        waiting = True
                        continue
                    # Trying again cannot help. The gap keeps the attempt out of training.
                    how = f"refused:{error.code}"
                except Exception:
                    self.count("store_failures")
                    self._session = None
                    return True
                self._spool.execute("DELETE FROM waiting WHERE number = ?", (number,))
                self._finish(how)
            # Live work goes on meanwhile, and memory must not fill up.
            self._keep()
        return waiting

    def _may_come(self, number: int, first_tried: float | None) -> bool:
        now = time.time()
        if first_tried is None:
            self._spool.execute(
                "UPDATE waiting SET first_tried = ? WHERE number = ?", (now, number)
            )
            return True
        return now - first_tried <= self._patience
