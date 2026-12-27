import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import PROVENANCE, identity

from autonode_core.contracts import (
    DatasetVersion,
    Evaluation,
    Outcome,
    PrivateEvidence,
    Snapshot,
    Split,
    Task,
)
from autonode_core.errors import ConflictError, ContractError, PolicyViolation
from autonode_core.policy import AccessPolicy, Identity, Role
from autonode_core.store import Ledger, Session

DIGEST = "sha256:" + "0" * 64


def test_a_retry_stores_one_task(reader: Session, task: Task) -> None:
    first = reader.append(task)
    again = reader.append(task.model_copy(update={"record_id": "new-id"}))
    assert again.duplicate
    assert (again.position, again.record) == (first.position, first.record)


def test_a_retry_with_other_content_is_a_conflict(reader: Session, task: Task) -> None:
    reader.append(task)
    changed = task.model_copy(update={"inputs": {**task.inputs, "message": "Something else"}})
    with pytest.raises(ConflictError) as caught:
        reader.append(changed)
    assert caught.value.code == "retry_conflict"


def test_a_second_first_outcome_must_be_a_correction(
    reader: Session, task: Task, outcome: Outcome
) -> None:
    reader.append(task)
    reader.append(outcome)
    with pytest.raises(ConflictError):
        reader.append(outcome.model_copy(update={"record_id": "other", "success": False}))


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"revision": 3}, "wrong_revision"),
        ({"task_id": "task-2"}, "wrong_task"),
        ({"supersedes": "nothing"}, "missing_reference"),
    ],
)
def test_corrections_must_follow_the_chain(
    reader: Session,
    task: Task,
    outcome: Outcome,
    correction: Outcome,
    changes: dict[str, object],
    code: str,
) -> None:
    reader.append(task)
    reader.append(task.model_copy(update={"record_id": "task-2", "source_ref": "REQ-2"}))
    reader.append(outcome)
    with pytest.raises((ConflictError, ContractError)) as caught:
        reader.append(correction.model_copy(update=changes))
    assert caught.value.code == code


def test_a_backdated_correction_cannot_enter_an_old_cutoff(
    reader: Session, curator: Session, task: Task, outcome: Outcome, correction: Outcome
) -> None:
    reader.append(task)
    reader.append(outcome)
    cutoff = curator.take_snapshot([task.record_id], PROVENANCE).cutoff
    reader.append(correction.model_copy(update={"created_at": task.created_at.replace(year=2020)}))
    assert reader.outcome(task.record_id, cutoff=cutoff) == outcome


def test_a_snapshot_cannot_pin_a_stale_outcome(
    reader: Session,
    curator: Session,
    policy: AccessPolicy,
    task: Task,
    outcome: Outcome,
    correction: Outcome,
) -> None:
    reader.append(task)
    reader.append(outcome)
    position = reader.append(correction).position
    stale = Snapshot(
        scope_id=policy.scope_id,
        provenance=PROVENANCE,
        cutoff=position,
        outcome_ids=(outcome.record_id,),
        access_policy_digest=policy.digest(),
    )
    with pytest.raises(ContractError) as caught:
        curator.append(stale)
    assert caught.value.code == "not_current_at_cutoff"


def test_customers_cannot_see_each_other(
    ledger: Ledger, policy: AccessPolicy, reader: Session, task: Task
) -> None:
    reader.append(task)
    other = AccessPolicy(
        scope_id="other", version=1, identities=policy.identities, grants=policy.grants
    )
    session = ledger.session(other, identity(other, "capture"))
    with pytest.raises(ContractError) as theirs:
        session.get(task.record_id)
    with pytest.raises(ContractError) as nobody:
        session.get("no-such-record")
    assert theirs.value.code == nobody.value.code == "not_found"
    # The same source reference and record id are free in the other scope.
    assert not session.append(task.model_copy(update={"scope_id": "other"})).duplicate


def test_an_identity_outside_the_policy_gets_no_session(
    ledger: Ledger, policy: AccessPolicy
) -> None:
    for impostor in (
        Identity(name="stranger", role=Role.READER),
        Identity(name="trainer", role=Role.RELEASER),
    ):
        with pytest.raises(PolicyViolation) as caught:
            ledger.session(policy, impostor)
        assert caught.value.code == "unknown_identity"


def test_the_trainer_cannot_read_answers_or_release_results(
    reader: Session,
    curator: Session,
    trainer: Session,
    evaluator: Session,
    task: Task,
    outcome: Outcome,
) -> None:
    reader.append(task)
    reader.append(outcome)
    evidence = PrivateEvidence(
        scope_id=task.scope_id,
        provenance=PROVENANCE,
        task_id=task.record_id,
        values={"expected_state": {"office": "Building B"}},
    )
    evaluator.append(evidence)
    with pytest.raises(PolicyViolation):
        trainer.get(evidence.record_id)

    with pytest.raises(PolicyViolation):
        trainer.get(task.record_id)

    snapshot = curator.take_snapshot([task.record_id], PROVENANCE)

    def evaluate(split: Split, dataset_split: Split) -> Evaluation:
        dataset = DatasetVersion(
            scope_id=task.scope_id,
            provenance=PROVENANCE,
            snapshot_id=snapshot.record_id,
            split=dataset_split,
            content=DIGEST,
            row_count=1,
        )
        curator.append(dataset)
        evaluation = Evaluation(
            scope_id=task.scope_id,
            provenance=PROVENANCE,
            model="m",
            dataset_id=dataset.record_id,
            split=split,
            grader_version="g1",
            case_count=1,
            metrics={"success": 1.0},
            acceptance_policy_digest=DIGEST,
        )
        evaluator.append(evaluation)
        return evaluation

    validation = evaluate(Split.VALIDATION, Split.VALIDATION)
    assert trainer.get(validation.record_id) == validation
    release = evaluate(Split.RELEASE, Split.RELEASE)
    for sealed in (release.record_id, release.dataset_id):
        with pytest.raises(PolicyViolation):
            trainer.get(sealed)
    with pytest.raises(ContractError) as caught:
        evaluate(Split.VALIDATION, Split.RELEASE)
    assert caught.value.code == "split_mismatch"


def test_the_trainer_cannot_write_evidence_about_itself(
    trainer: Session, task: Task, outcome: Outcome
) -> None:
    for record in (task, outcome):
        with pytest.raises(PolicyViolation) as caught:
            trainer.append(record)
        assert caught.value.code == "role_denied"


def test_a_dry_run_stores_nothing(reader: Session, task: Task) -> None:
    reader.append(task, dry_run=True)
    with pytest.raises(ContractError):
        reader.get(task.record_id)


def test_records_persist_and_cannot_be_edited(
    tmp_path: Path, policy: AccessPolicy, task: Task
) -> None:
    path = tmp_path / "ledger.sqlite"
    with Ledger(path) as ledger:
        ledger.session(policy, identity(policy, "capture")).append(task)
    with Ledger(path) as ledger:
        session = ledger.session(policy, identity(policy, "capture"))
        assert session.get(task.record_id) == task
    raw = sqlite3.connect(path)
    for statement in ("UPDATE records SET body = '{}'", "DELETE FROM records"):
        with pytest.raises(sqlite3.IntegrityError):
            raw.execute(statement)
    raw.close()


def test_many_threads_can_write_at_once(reader: Session, task: Task) -> None:
    def write(number: int) -> int:
        made = task.model_copy(update={"record_id": f"t{number}", "source_ref": f"s{number}"})
        return reader.append(made).position

    with ThreadPoolExecutor(8) as pool:
        positions = list(pool.map(write, range(200)))
    assert len(set(positions)) == 200 == len(reader.all(Task))
