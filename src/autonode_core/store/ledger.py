"""An append-only store that applies the access policy on every read and write.

It lives in a SQLite file for one machine, or in PostgreSQL for a shared deployment. Both pass the
same tests. In PostgreSQL the server also checks which customer a login may see.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self, TypeVar

from autonode_core.contracts.expertise import Expertise, Made, Purpose, StatusChange
from autonode_core.contracts.migrations import parse_record
from autonode_core.contracts.records import (
    Correction,
    DatasetVersion,
    Evaluation,
    Event,
    Outcome,
    Provenance,
    Record,
    Revocation,
    Snapshot,
)
from autonode_core.errors import ConflictError, ContractError, PolicyViolation
from autonode_core.policy.access import AccessPolicy, Identity
from autonode_core.store.database import Database, open_database
from autonode_core.store.standing import Shelf, check_behind, check_change, shelf_of

R = TypeVar("R", bound=Record)


@dataclass(frozen=True)
class Stored:
    record: Record
    position: int
    duplicate: bool = False


class Ledger:
    def __init__(self, path: str | Path = ":memory:") -> None:
        """path is a file, or the postgresql:// address of a server set up by prepare_postgres."""
        self._db = open_database(path)

    def session(self, policy: AccessPolicy, identity: Identity) -> "Session":
        policy.require_identity(identity)
        return Session(self._db, policy, identity)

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
        db: Database,
        policy: AccessPolicy,
        identity: Identity,
    ) -> None:
        self._db = db
        self._policy = policy
        self._identity = identity
        self._scope = policy.scope_id

    def append(self, record: Record, *, dry_run: bool = False) -> Stored:
        """Store a record once. A retry returns the record already stored."""
        self._policy.require_write(self._identity, record)
        with self._db.writing(self._scope, keep=not dry_run):
            stored = self._append(record)
        return stored

    def _append(self, record: Record) -> Stored:
        existing = self._db.execute(
            "SELECT position, content_digest, body FROM records"
            " WHERE scope_id = ? AND record_type = ? AND retry_key = ?",
            (self._scope, record.record_type, record.retry_key()),
        )
        if existing:
            position, content_digest, body = existing[0]
            if content_digest != record.content_digest():
                raise ConflictError(
                    "retry_conflict", f"this {record.record_type} was already stored differently"
                )
            return Stored(_load(body), position, duplicate=True)

        for record_type, record_id in record.references():
            if self._find(record_id, record_type) is None:
                raise ContractError("missing_reference", f"{record_type} {record_id}")
        self._check_supersedes(record)
        if isinstance(record, Snapshot):
            self._check_snapshot(record)
        if isinstance(record, Evaluation):
            self._check_evaluation(record)
        if isinstance(record, Expertise):
            self._check_expertise(record)
        if isinstance(record, StatusChange):
            check_change(self._shelf(), record)
        if isinstance(record, Made) or (
            isinstance(record, DatasetVersion) and record.source_expertise_ids
        ):
            check_behind(self._shelf(), record)

        try:
            rows = self._db.execute(
                "INSERT INTO records (scope_id, record_type, record_id, retry_key,"
                " content_digest, task_id, supersedes, body) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " RETURNING position",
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
        except ConflictError:
            raise ConflictError("duplicate_record_id", record.record_id) from None
        return Stored(record, rows[0][0])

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
        )
        if already:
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

    def _check_expertise(self, item: Expertise) -> None:
        """Tests and practice never share an item, a source or a situation. Checked here, because
        whoever writes the one is not allowed to see the other."""
        for_test = Purpose.TEST in item.uses
        kin = {item.supersedes, *(one.record_id for one in item.sources)}
        about = self._requests_of(item)
        for other in self._every(Expertise):
            if (Purpose.TEST in other.uses) == for_test:
                continue
            if (
                other.record_id in kin
                or (item.situation is not None and item.situation == other.situation)
                or kin & {one.record_id for one in other.sources}
                or about & self._requests_of(other)
            ):
                raise PolicyViolation(
                    "test_and_practice", "this would be both in a test and in what is practised"
                )

    def _requests_of(self, item: Expertise) -> set[str]:
        """The requests that an item came from, also by way of a correction or an event."""
        found = set()
        for link in item.sources:
            source = self._find(link.record_id, link.record_type)
            if source is not None and link.record_type == "task":
                found.add(link.record_id)
            elif source is not None and link.record_type != "expertise":
                found.add(str(getattr(source.record, "task_id", "")))
        return found

    def _every(self, cls: type[R]) -> list[R]:
        """All records of a type, for checks only. What they say is never passed on."""
        rows = self._db.execute(
            "SELECT body FROM records WHERE scope_id = ? AND record_type = ? ORDER BY position",
            (self._scope, cls.model_fields["record_type"].default),
        )
        return [record for row in rows if isinstance(record := _load(row[0]), cls)]

    def _shelf(self) -> Shelf:
        gone = {one.task_id for one in self._every(Revocation)}
        if gone:
            about: list[Correction | Event] = [*self._every(Correction), *self._every(Event)]
            gone |= {one.record_id for one in about if one.task_id in gone}
        return shelf_of(self._every(Expertise), self._every(StatusChange), gone)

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

    def all(
        self,
        cls: type[R],
        task_id: str | None = None,
        *,
        cutoff: int | None = None,
        after: int = 0,
    ) -> list[R]:
        """Records of one type that this identity may read, oldest first.

        cutoff is the last ledger position included, and after the last one left out.
        """
        rows = self._db.execute(
            "SELECT body FROM records WHERE scope_id = ? AND record_type = ?"
            " AND (CAST(? AS TEXT) IS NULL OR task_id = ?)"
            " AND position <= ? AND position > ? ORDER BY position",
            (
                self._scope,
                cls.model_fields["record_type"].default,
                task_id,
                task_id,
                self._last_position() if cutoff is None else cutoff,
                after,
            ),
        )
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

    def position(self) -> int:
        """Of the newest record, to use as a cutoff."""
        return self._last_position()

    def _last_position(self) -> int:
        rows = self._db.execute(
            "SELECT COALESCE(MAX(position), 0) FROM records WHERE scope_id = ?", (self._scope,)
        )
        return int(rows[0][0])

    def _outcome_at(self, task_id: str, cutoff: int) -> Stored | None:
        # Ledger position, not created_at: a backdated correction must not enter an old cutoff.
        rows = self._db.execute(
            "SELECT position, body FROM records WHERE scope_id = ? AND record_type = 'outcome'"
            " AND task_id = ? AND position <= ? ORDER BY position DESC LIMIT 1",
            (self._scope, task_id, cutoff),
        )
        return Stored(_load(rows[0][1]), rows[0][0]) if rows else None

    def _find(self, record_id: str, record_type: str | None = None) -> Stored | None:
        rows = self._db.execute(
            "SELECT position, body, record_type FROM records WHERE scope_id = ? AND record_id = ?",
            (self._scope, record_id),
        )
        if not rows or (record_type is not None and rows[0][2] != record_type):
            return None
        return Stored(_load(rows[0][1]), rows[0][0])


def _load(body: str) -> Record:
    return parse_record(json.loads(body)).record
