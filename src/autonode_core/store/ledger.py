"""An append-only store that applies the access policy on every read and write.

This SQLite version serves development and tests. The PostgreSQL version planned for shared
deployments must pass the same tests and add row-level security.
"""

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self, TypeVar

from autonode_core.contracts.migrations import parse_record
from autonode_core.contracts.records import (
    DatasetVersion,
    Evaluation,
    Event,
    Outcome,
    Provenance,
    Record,
    Snapshot,
)
from autonode_core.errors import ConflictError, ContractError, PolicyViolation
from autonode_core.policy.access import AccessPolicy, Identity

R = TypeVar("R", bound=Record)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    retry_key TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    task_id TEXT,
    supersedes TEXT,
    body TEXT NOT NULL,
    UNIQUE (scope_id, record_id),
    UNIQUE (scope_id, record_type, retry_key),
    UNIQUE (scope_id, supersedes)
);
CREATE INDEX IF NOT EXISTS records_by_task ON records (scope_id, record_type, task_id, position);
CREATE TRIGGER IF NOT EXISTS records_no_update BEFORE UPDATE ON records
BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS records_no_delete BEFORE DELETE ON records
BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
"""


@dataclass(frozen=True)
class Stored:
    record: Record
    position: int
    duplicate: bool = False


class Ledger:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        # The connection is shared, so only one thread may use it at a time.
        self._lock = threading.RLock()
        self._db.executescript(_SCHEMA)

    def session(self, policy: AccessPolicy, identity: Identity) -> "Session":
        policy.require_identity(identity)
        return Session(self._db, self._lock, policy, identity)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


class Session:
    """One identity working inside one customer scope."""

    def __init__(
        self,
        db: sqlite3.Connection,
        lock: threading.RLock,
        policy: AccessPolicy,
        identity: Identity,
    ) -> None:
        self._db, self._lock = db, lock
        self._policy = policy
        self._identity = identity
        self._scope = policy.scope_id

    def append(self, record: Record, *, dry_run: bool = False) -> Stored:
        """Store a record once. A retry returns the record already stored."""
        self._policy.require_write(self._identity, record)
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                stored = self._append(record)
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("ROLLBACK" if dry_run else "COMMIT")
            return stored

    def _append(self, record: Record) -> Stored:
        existing = self._db.execute(
            "SELECT position, content_digest, body FROM records"
            " WHERE scope_id = ? AND record_type = ? AND retry_key = ?",
            (self._scope, record.record_type, record.retry_key()),
        ).fetchone()
        if existing is not None:
            if existing[1] != record.content_digest():
                raise ConflictError(
                    "retry_conflict", f"this {record.record_type} was already stored differently"
                )
            return Stored(_load(existing[2]), existing[0], duplicate=True)

        for record_type, record_id in record.references():
            if self._find(record_id, record_type) is None:
                raise ContractError("missing_reference", f"{record_type} {record_id}")
        self._check_supersedes(record)
        if isinstance(record, Snapshot):
            self._check_snapshot(record)
        if isinstance(record, Evaluation):
            self._check_evaluation(record)

        try:
            cursor = self._db.execute(
                "INSERT INTO records (scope_id, record_type, record_id, retry_key,"
                " content_digest, task_id, supersedes, body) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self._scope,
                    record.record_type,
                    record.record_id,
                    record.retry_key(),
                    record.content_digest(),
                    getattr(record, "task_id", None),
                    record.supersedes,
                    record.model_dump_json(),
                ),
            )
        except sqlite3.IntegrityError:
            raise ConflictError("duplicate_record_id", record.record_id) from None
        assert cursor.lastrowid is not None
        return Stored(record, cursor.lastrowid)

    def _check_supersedes(self, record: Record) -> None:
        if record.supersedes is None:
            return
        found = self._find(record.supersedes, record.record_type)
        if found is None:
            raise ContractError("missing_reference", f"{record.record_type} {record.supersedes}")
        previous = found.record
        if record.revision != previous.revision + 1:
            raise ConflictError("wrong_revision", f"expected revision {previous.revision + 1}")
        if getattr(record, "task_id", None) != getattr(previous, "task_id", None):
            raise ConflictError("wrong_task", "a correction must be about the same task")
        already = self._db.execute(
            "SELECT 1 FROM records WHERE scope_id = ? AND supersedes = ?",
            (self._scope, record.supersedes),
        ).fetchone()
        if already is not None:
            raise ConflictError("already_superseded", record.supersedes)

    def _check_snapshot(self, snapshot: Snapshot) -> None:
        if snapshot.cutoff > self._last_position():
            raise ContractError("invalid_cutoff", "the cutoff is in the future")
        if snapshot.access_policy_digest != self._policy.digest():
            raise ContractError("policy_mismatch", "the snapshot names another access policy")
        for outcome_id in snapshot.outcome_ids:
            found = self._find(outcome_id, "outcome")
            assert found is not None and isinstance(found.record, Outcome)
            current = self._outcome_at(found.record.task_id, snapshot.cutoff)
            if current is None or current.record.record_id != outcome_id:
                raise ContractError("not_current_at_cutoff", f"outcome {outcome_id}")

    def _check_evaluation(self, evaluation: Evaluation) -> None:
        # A release result labelled as validation would become readable by the trainer.
        found = self._find(evaluation.dataset_id, "dataset_version")
        assert found is not None and isinstance(found.record, DatasetVersion)
        if found.record.split is not evaluation.split:
            raise ContractError("split_mismatch", f"the dataset is {found.record.split}")

    def get(self, record_id: str) -> Record:
        """Another customer's record is reported exactly like one that does not exist."""
        found = self._find(record_id)
        if found is None:
            raise ContractError("not_found", record_id)
        if not self._policy.can_read(self._identity, found.record):
            raise PolicyViolation("role_denied", f"{self._identity.role} cannot read this record")
        return found.record

    @property
    def policy(self) -> AccessPolicy:
        return self._policy

    @property
    def identity(self) -> Identity:
        return self._identity

    def all(self, cls: type[R], task_id: str | None = None) -> list[R]:
        """Records of one type that this identity may read, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM records WHERE scope_id = ? AND record_type = ?"
                " AND (? IS NULL OR task_id = ?) ORDER BY position",
                (self._scope, cls.model_fields["record_type"].default, task_id, task_id),
            ).fetchall()
        records = [_load(row[0]) for row in rows]
        return [
            r for r in records if isinstance(r, cls) and self._policy.can_read(self._identity, r)
        ]

    def events(self, task_id: str) -> list[Event]:
        return self.all(Event, task_id)

    def outcome(self, task_id: str, *, cutoff: int | None = None) -> Outcome | None:
        """The outcome that was current at the cutoff, or now."""
        found = self._outcome_at(task_id, self._last_position() if cutoff is None else cutoff)
        if found is None:
            return None
        if not self._policy.can_read(self._identity, found.record):
            raise PolicyViolation("role_denied", f"{self._identity.role} cannot read this record")
        assert isinstance(found.record, Outcome)
        return found.record

    def take_snapshot(self, task_ids: list[str], provenance: Provenance) -> Snapshot:
        """Pin the current outcome of each task. Tasks without an outcome are an error."""
        cutoff = self._last_position()
        outcome_ids = []
        for task_id in task_ids:
            found = self._outcome_at(task_id, cutoff)
            if found is None:
                raise ContractError("missing_outcome", f"task {task_id}")
            outcome_ids.append(found.record.record_id)
        snapshot = Snapshot(
            scope_id=self._scope,
            provenance=provenance,
            cutoff=cutoff,
            outcome_ids=tuple(outcome_ids),
            access_policy_digest=self._policy.digest(),
        )
        self.append(snapshot)
        return snapshot

    def _last_position(self) -> int:
        row = self._db.execute(
            "SELECT COALESCE(MAX(position), 0) FROM records WHERE scope_id = ?", (self._scope,)
        ).fetchone()
        return int(row[0])

    def _outcome_at(self, task_id: str, cutoff: int) -> Stored | None:
        # Ledger position, not created_at: a backdated correction must not enter an old cutoff.
        row = self._db.execute(
            "SELECT position, body FROM records WHERE scope_id = ? AND record_type = 'outcome'"
            " AND task_id = ? AND position <= ? ORDER BY position DESC LIMIT 1",
            (self._scope, task_id, cutoff),
        ).fetchone()
        return None if row is None else Stored(_load(row[1]), row[0])

    def _find(self, record_id: str, record_type: str | None = None) -> Stored | None:
        row = self._db.execute(
            "SELECT position, body, record_type FROM records WHERE scope_id = ? AND record_id = ?",
            (self._scope, record_id),
        ).fetchone()
        if row is None or (record_type is not None and row[2] != record_type):
            return None
        return Stored(_load(row[1]), row[0])


def _load(body: str) -> Record:
    return parse_record(json.loads(body)).record
