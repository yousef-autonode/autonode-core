"""The stable records every other package reads and writes.

Records are never edited. A correction is a new record with the next revision that names the
one it supersedes, so anything built on the earlier record still resolves to what it used.
"""

from enum import StrEnum
from typing import ClassVar, Literal, Self
from uuid import uuid4

from pydantic import Field, JsonValue, model_validator

from autonode_core.contracts.base import (
    Contract,
    Digest,
    Identifier,
    Name,
    Timestamp,
    digest_of,
    utc_now,
)
from autonode_core.contracts.rubric import Rubric

Fields = dict[Name, JsonValue]


class Provenance(Contract):
    source: Identifier
    producer: Identifier


class Record(Contract):
    """The envelope shared by all records."""

    current_version: ClassVar[int] = 1

    record_type: str
    schema_version: int
    record_id: Identifier = Field(default_factory=lambda: uuid4().hex)
    scope_id: Identifier
    revision: int = Field(default=1, ge=1)
    supersedes: Identifier | None = None
    created_at: Timestamp = Field(default_factory=utc_now)
    provenance: Provenance

    @model_validator(mode="after")
    def _revision_matches_supersedes(self) -> Self:
        if (self.revision == 1) != (self.supersedes is None):
            raise ValueError("revision 1 supersedes nothing; every later revision must name one")
        return self

    def retry_key(self) -> str:
        """Identifies the same write sent twice. Same key with other content is a conflict."""
        return self.record_id

    def content_digest(self) -> str:
        """Digest without the parts a retry regenerates."""
        return digest_of(self.model_dump(mode="json", exclude={"record_id", "created_at"}))

    def references(self) -> list[tuple[str, str]]:
        """(record_type, record_id) pairs that must already exist in the same scope."""
        return []

    def policy_fields(self) -> dict[str, JsonValue]:
        """Customer data in this record, by the name an AccessPolicy grants."""
        return {}


class Task(Record):
    """One unit of work. Holds only what may be observed when the decision is made."""

    record_type: Literal["task"] = "task"
    schema_version: Literal[1] = 1
    task_family: Name
    spec_version: int = Field(ge=1)
    source_ref: Identifier
    inputs: Fields
    decision_at: Timestamp
    outcome_due_at: Timestamp

    @model_validator(mode="after")
    def _due_after_decision(self) -> Self:
        if self.outcome_due_at <= self.decision_at:
            raise ValueError("outcome_due_at must be after decision_at")
        return self

    def retry_key(self) -> str:
        return digest_of([self.task_family, self.source_ref, self.revision])

    def policy_fields(self) -> dict[str, JsonValue]:
        return {f"input.{name}": value for name, value in self.inputs.items()}


class EventKind(StrEnum):
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    HANDOFF = "handoff"
    ATTEMPT_END = "attempt_end"


class Event(Record):
    """Something that happened during an attempt. Events are history, so never corrected."""

    current_version: ClassVar[int] = 2

    record_type: Literal["event"] = "event"
    schema_version: Literal[2] = 2
    task_id: Identifier
    attempt_id: Identifier
    sequence: int = Field(ge=0)
    kind: EventKind
    occurred_at: Timestamp
    parent_event_id: Identifier | None = None
    payload: Fields
    # None means the source did not say. It must not be read as complete.
    complete: bool | None = None

    @model_validator(mode="after")
    def _never_corrected(self) -> Self:
        if self.revision != 1:
            raise ValueError("events cannot be superseded")
        return self

    def retry_key(self) -> str:
        return digest_of([self.task_id, self.attempt_id, self.sequence])

    def references(self) -> list[tuple[str, str]]:
        refs = [("task", self.task_id)]
        if self.parent_event_id is not None:
            refs.append(("event", self.parent_event_id))
        return refs

    def policy_fields(self) -> dict[str, JsonValue]:
        return {f"event.{self.kind}.{name}": value for name, value in self.payload.items()}


class Outcome(Record):
    """What the source system says happened. A correction supersedes the earlier outcome."""

    record_type: Literal["outcome"] = "outcome"
    schema_version: Literal[1] = 1
    task_id: Identifier
    success: bool
    details: Fields = Field(default_factory=dict)
    observed_at: Timestamp

    def is_late(self, task: Task) -> bool:
        return self.observed_at > task.outcome_due_at

    def retry_key(self) -> str:
        return digest_of([self.task_id, self.revision])

    def references(self) -> list[tuple[str, str]]:
        return [("task", self.task_id)]

    def policy_fields(self) -> dict[str, JsonValue]:
        return {f"outcome.{name}": value for name, value in self.details.items()}


class CorrectedStep(Contract):
    """One tool call as it should have been made."""

    tool: Name
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    text: str = ""
    # The tool gave no answer in time when the expert did this.
    timed_out: bool = False


class Correction(Record):
    """How an expert says one task should have been handled, or why nobody could have."""

    record_type: Literal["correction"] = "correction"
    schema_version: Literal[1] = 1
    task_id: Identifier
    author: Identifier
    steps: tuple[CorrectedStep, ...] = ()
    # Other ways that the expert would accept just as well, each from the start.
    alternatives: tuple[tuple[CorrectedStep, ...], ...] = ()
    # The final reply to whoever asked.
    message: str = ""
    # What went wrong and what to look at, in the expert's words.
    note: str = ""
    # Set when the fault lies outside the model, such as tool_failure or policy_conflict.
    cause: Name | None = None
    # The expert confirms that nothing in the systems should have been changed. Without it, a
    # correction whose steps change nothing counts as not yet complete.
    no_change: bool = False
    # What a good answer contains, for work that is judged by what it says. message is the answer.
    rubric: Rubric | None = None

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        if self.cause is None and not self.message.strip():
            raise ValueError("a correction needs a final message, or a cause outside the model")
        return self

    def retry_key(self) -> str:
        return digest_of([self.task_id, self.author, self.revision])

    def references(self) -> list[tuple[str, str]]:
        return [("task", self.task_id)]

    def policy_fields(self) -> dict[str, JsonValue]:
        ways: list[JsonValue] = [
            [step.model_dump(mode="json") for step in way] for way in self.alternatives
        ]
        fields: dict[str, JsonValue] = {
            "correction.steps": [
                *(step.model_dump(mode="json") for step in self.steps),
                *ways,
            ],
            "correction.message": self.message,
            "correction.note": self.note,
            "correction.rubric": self.rubric.model_dump(mode="json") if self.rubric else None,
        }
        return {name: value for name, value in fields.items() if value}


class PrivateEvidence(Record):
    """Answers and grader inputs. Kept apart from Task so a task can never carry them."""

    record_type: Literal["private_evidence"] = "private_evidence"
    schema_version: Literal[1] = 1
    task_id: Identifier
    values: Fields

    def retry_key(self) -> str:
        return digest_of([self.task_id, self.revision])

    def references(self) -> list[tuple[str, str]]:
        return [("task", self.task_id)]

    def policy_fields(self) -> dict[str, JsonValue]:
        return {f"private.{name}": value for name, value in self.values.items()}


class Revocation(Record):
    """Permission to use a task was withdrawn. The task stays recorded but must not be used."""

    record_type: Literal["revocation"] = "revocation"
    schema_version: Literal[1] = 1
    task_id: Identifier
    reason: str = Field(min_length=1)

    def retry_key(self) -> str:
        return self.task_id

    def references(self) -> list[tuple[str, str]]:
        return [("task", self.task_id)]


class Snapshot(Record):
    """A fixed view of outcomes. It pins outcome ids, so later corrections do not change it."""

    record_type: Literal["snapshot"] = "snapshot"
    schema_version: Literal[1] = 1
    cutoff: int = Field(ge=0, description="Last ledger position included")
    outcome_ids: tuple[Identifier, ...]
    access_policy_digest: Digest

    def references(self) -> list[tuple[str, str]]:
        return [("outcome", outcome_id) for outcome_id in self.outcome_ids]


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    RELEASE = "release"
    RETENTION = "retention"


class DatasetVersion(Record):
    record_type: Literal["dataset_version"] = "dataset_version"
    schema_version: Literal[1] = 1
    snapshot_id: Identifier
    split: Split
    content: Digest
    row_count: int = Field(ge=0)
    source_task_ids: tuple[Identifier, ...] = ()
    excluded_count: int = Field(default=0, ge=0)
    # Everything that ties later tasks to these: the people they are about and what they ask. As
    # digests, so that the record holds no names.
    links: tuple[Digest, ...] = ()

    def references(self) -> list[tuple[str, str]]:
        return [("snapshot", self.snapshot_id)]


class Method(StrEnum):
    BASELINE = "baseline"
    SFT = "sft"
    DISTILLATION = "distillation"
    SELF_DISTILLATION = "self_distillation"
    REINFORCEMENT = "reinforcement"


class TrialStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Trial(Record):
    """One finished run, including failed ones."""

    record_type: Literal["trial"] = "trial"
    schema_version: Literal[1] = 1
    method: Method
    parent_model: Identifier
    dataset_id: Identifier | None = None
    recipe: Fields = Field(default_factory=dict)
    seed: int
    status: TrialStatus
    candidate_model: Identifier | None = None

    @model_validator(mode="after")
    def _training_needs_data_and_a_candidate(self) -> Self:
        if self.method is Method.BASELINE:
            return self
        if self.dataset_id is None:
            raise ValueError("a training trial must name its dataset")
        if self.status is TrialStatus.COMPLETED and self.candidate_model is None:
            raise ValueError("a completed training trial must name its candidate model")
        return self

    def references(self) -> list[tuple[str, str]]:
        return [] if self.dataset_id is None else [("dataset_version", self.dataset_id)]


class Selection(Record):
    """Which candidate goes to the release test. No candidate means the incumbent stays."""

    record_type: Literal["selection"] = "selection"
    schema_version: Literal[1] = 1
    incumbent: Identifier
    candidate_model: Identifier | None = None
    trial_ids: tuple[Identifier, ...] = ()
    # Covers the full reasoning, which is kept beside the ledger.
    decision: Digest
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _a_candidate_needs_trials(self) -> Self:
        if self.candidate_model is not None and not self.trial_ids:
            raise ValueError("a chosen candidate must name the trials behind it")
        return self

    def retry_key(self) -> str:
        return self.decision

    def references(self) -> list[tuple[str, str]]:
        return [("trial", trial_id) for trial_id in self.trial_ids]


class Evaluation(Record):
    record_type: Literal["evaluation"] = "evaluation"
    schema_version: Literal[1] = 1
    model: Identifier
    trial_id: Identifier | None = None
    dataset_id: Identifier
    split: Split
    grader_version: Identifier
    case_count: int = Field(ge=1)
    metrics: dict[Name, float]
    acceptance_policy_digest: Digest
    # Everything the model was tested with: its instructions, settings and software. A release needs
    # it (see release.Bundle.configuration).
    configuration: Digest | None = None

    @model_validator(mode="after")
    def _not_on_training_data(self) -> Self:
        if self.split is Split.TRAIN:
            raise ValueError("training data cannot be used for an evaluation")
        return self

    def references(self) -> list[tuple[str, str]]:
        refs = [("dataset_version", self.dataset_id)]
        if self.trial_id is not None:
            refs.append(("trial", self.trial_id))
        return refs


class ReleaseMode(StrEnum):
    MANUAL = "manual"
    AUTOMATIC = "automatic"


class ReleaseDecision(StrEnum):
    # A limited share of the work, watched closely.
    STAGE = "stage"
    PROMOTE = "promote"
    REJECT = "reject"
    RETAIN = "retain"
    ROLLBACK = "rollback"


class Release(Record):
    record_type: Literal["release"] = "release"
    schema_version: Literal[1] = 1
    decision: ReleaseDecision
    mode: ReleaseMode
    model: Identifier
    previous_model: Identifier
    evaluation_id: Identifier | None = None
    acceptance_policy_digest: Digest
    approved_by: Identifier | None = None
    reason: str = Field(min_length=1)
    # The model itself failed, so it may not be released again, whatever test it passes.
    quarantine: bool = False

    @model_validator(mode="after")
    def _promotion_has_evidence_and_authority(self) -> Self:
        if self.decision not in (ReleaseDecision.STAGE, ReleaseDecision.PROMOTE):
            return self
        if self.evaluation_id is None:
            raise ValueError("a promotion must name its evaluation")
        if self.mode is ReleaseMode.MANUAL and self.approved_by is None:
            raise ValueError("a manual promotion must name who approved it")
        return self

    def references(self) -> list[tuple[str, str]]:
        return [] if self.evaluation_id is None else [("evaluation", self.evaluation_id)]


RECORD_TYPES: dict[str, type[Record]] = {
    cls.model_fields["record_type"].default: cls
    for cls in (
        Task,
        Event,
        Outcome,
        Correction,
        PrivateEvidence,
        Revocation,
        Snapshot,
        DatasetVersion,
        Trial,
        Selection,
        Evaluation,
        Release,
    )
}
