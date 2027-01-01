"""Who may do what with which customer field. Anything not granted is denied."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from autonode_core.contracts.base import SORTED, Contract, Identifier
from autonode_core.contracts.expertise import (
    Expertise,
    Made,
    MadeKind,
    Purpose,
    Status,
    StatusChange,
)
from autonode_core.contracts.records import DatasetVersion, Evaluation, Record, Split
from autonode_core.errors import PolicyViolation

# For example input.subject, event.tool_call.tool_args, outcome.status, private.answer.
FieldPath = Annotated[
    str,
    StringConstraints(
        pattern=r"^(input|event\.[a-z_]+|outcome|correction|private|expertise|hindsight)\.[a-z][a-z0-9_]*$"
    ),
]


class Use(StrEnum):
    COLLECT = "collect"
    STORE = "store"
    TRAIN = "train"
    TEACHER = "teacher"
    EXPORT = "export"


class Role(StrEnum):
    READER = "reader"
    CURATOR = "curator"
    TRAINER = "trainer"
    EVALUATOR = "evaluator"
    RELEASER = "releaser"
    # A person who says which expertise holds. Each goes by their own name.
    APPROVER = "approver"


_WRITES: dict[Role, frozenset[str]] = {
    Role.READER: frozenset(
        {
            "task",
            "event",
            "outcome",
            "correction",
            "revocation",
            "expertise",
            "hindsight",
            "status_change",
        }
    ),
    Role.CURATOR: frozenset({"snapshot", "dataset_version", "made"}),
    Role.TRAINER: frozenset({"trial", "selection"}),
    Role.EVALUATOR: frozenset({"private_evidence", "evaluation", "made"}),
    Role.RELEASER: frozenset({"release"}),
    Role.APPROVER: frozenset({"status_change"}),
}

_SOURCE = frozenset({"task", "event", "outcome", "correction", "revocation"})
_LIBRARY = frozenset({"expertise", "status_change", "made"})
_EXPERIMENT = frozenset({"dataset_version", "trial", "selection", "evaluation"})
_READS: dict[Role, frozenset[str]] = {
    Role.READER: _SOURCE | _LIBRARY,
    Role.CURATOR: _SOURCE | _LIBRARY | {"snapshot", "dataset_version"},
    # The trainer works from prepared datasets. Reading tasks would show it the release cases.
    Role.TRAINER: _EXPERIMENT,
    Role.EVALUATOR: _SOURCE
    | _LIBRARY
    | _EXPERIMENT
    | {"private_evidence", "snapshot", "release", "hindsight"},
    Role.RELEASER: _EXPERIMENT | {"release"},
    Role.APPROVER: _SOURCE | _LIBRARY | {"hindsight"},
}

_USES: dict[Role, frozenset[Use]] = {
    Role.READER: frozenset({Use.COLLECT, Use.STORE}),
    Role.CURATOR: frozenset({Use.TRAIN, Use.TEACHER}),
    Role.TRAINER: frozenset(),
    Role.EVALUATOR: frozenset({Use.COLLECT, Use.STORE}),
    Role.RELEASER: frozenset({Use.EXPORT}),
    Role.APPROVER: frozenset(),
}


# Release and retention cases, and their results, must not steer training.
TRAINER_SPLITS = frozenset({Split.TRAIN, Split.VALIDATION})


class Identity(Contract):
    name: Identifier
    role: Role


class AccessPolicy(Contract):
    scope_id: Identifier
    version: int = Field(ge=1)
    identities: tuple[Identity, ...] = Field(min_length=1)
    grants: dict[FieldPath, Annotated[frozenset[Use], SORTED]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_role_per_identity(self) -> Self:
        names = [identity.name for identity in self.identities]
        if len(names) != len(set(names)):
            raise ValueError("an identity may hold only one role")
        return self

    @model_validator(mode="after")
    def _private_fields_stay_private(self) -> Self:
        for path, uses in self.grants.items():
            if path.startswith(("private.", "hindsight.")) and uses & {Use.TRAIN, Use.TEACHER}:
                raise ValueError(f"{path} cannot be granted for training or a teacher")
        return self

    def require_identity(self, identity: Identity) -> None:
        if identity not in self.identities:
            raise PolicyViolation("unknown_identity", identity.name)

    def require_scope(self, scope_id: str) -> None:
        if scope_id != self.scope_id:
            raise PolicyViolation("cross_scope", "the record belongs to another customer")

    def allows(self, path: str, use: Use) -> bool:
        return use in self.grants.get(path, frozenset())

    def require_fields(self, record: Record, *uses: Use) -> None:
        """Name every field without permission, but never its value."""
        denied = [
            f"{path} ({use})"
            for path in record.policy_fields()
            for use in uses
            if not self.allows(path, use)
        ]
        if denied:
            raise PolicyViolation("missing_permission", ", ".join(denied))

    def require_write(self, identity: Identity, record: Record) -> None:
        self.require_identity(identity)
        self.require_scope(record.scope_id)
        if record.record_type not in _WRITES[identity.role]:
            raise PolicyViolation("role_denied", f"{identity.role} cannot write this record type")
        if isinstance(record, StatusChange):
            self._require_say(identity, record)
        self.require_fields(record, Use.COLLECT, Use.STORE)

    def _require_say(self, identity: Identity, change: StatusChange) -> None:
        """Anyone who records may doubt an item or take it back. Only an approver, under their own
        name, may say that it holds."""
        if identity.role is not Role.APPROVER:
            if change.status in (Status.VERIFIED, Status.APPROVED):
                raise PolicyViolation("role_denied", f"{identity.role} cannot approve anything")
        elif change.by != identity.name:
            raise PolicyViolation("wrong_name", f"{identity.name} cannot speak for {change.by}")

    def can_read(self, identity: Identity, record: Record) -> bool:
        if record.record_type not in _READS[identity.role]:
            return False
        if identity.role is Role.TRAINER and isinstance(record, DatasetVersion | Evaluation):
            return record.split in TRAINER_SPLITS
        # What tests are made of must not reach practice, look-up, a teacher or an interview.
        if identity.role in (Role.READER, Role.CURATOR) and (
            (isinstance(record, Expertise) and Purpose.TEST in record.uses)
            or (isinstance(record, Made) and record.kind is MadeKind.TEST)
            or (isinstance(record, StatusChange) and record.about_test)
        ):
            return False
        return True

    def fields_for(self, identity: Identity, record: Record, use: Use) -> dict[str, JsonValue]:
        """The record's customer fields that this identity may put to this use."""
        self.require_identity(identity)
        self.require_scope(record.scope_id)
        if use not in _USES[identity.role] or not self.can_read(identity, record):
            raise PolicyViolation("role_denied", f"{identity.role} cannot use this for {use}")
        return {p: v for p, v in record.policy_fields().items() if self.allows(p, use)}
