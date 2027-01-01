"""Every kind of record that a ledger can hold."""

from autonode_core.contracts.expertise import Expertise, Hindsight, Made, StatusChange
from autonode_core.contracts.records import (
    Correction,
    DatasetVersion,
    Evaluation,
    Event,
    Outcome,
    PrivateEvidence,
    Record,
    Release,
    Revocation,
    Selection,
    Snapshot,
    Task,
    Trial,
)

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
        Expertise,
        Hindsight,
        StatusChange,
        Made,
    )
}
