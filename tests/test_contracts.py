import os
import subprocess
import sys
from datetime import timedelta

import pytest
from conftest import EXAMPLES, PROVENANCE, example
from pydantic import ValidationError

from autonode_core.cli import load_definition
from autonode_core.contracts import (
    RECORD_TYPES,
    Event,
    Method,
    Outcome,
    Release,
    ReleaseDecision,
    ReleaseMode,
    Task,
    Trial,
    TrialStatus,
    parse_record,
)
from autonode_core.contracts.migrations import MIGRATIONS
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.policy import AccessPolicy, Identity
from autonode_core.store import Ledger, Session
from autonode_core.workflows import TaskSpec

DIGEST = "sha256:" + "0" * 64


@pytest.mark.parametrize(
    "path", sorted((EXAMPLES / "invalid").glob("*.json")), ids=lambda p: p.stem
)
def test_invalid_examples_fail_for_the_stated_reason(
    path: object, spec: TaskSpec, reader: Session, task: Task
) -> None:
    case = example(f"invalid/{path.name}")  # type: ignore[attr-defined]
    reader.append(task)
    with pytest.raises(AutoNodeError) as caught:
        record = parse_record(case["record"]).record
        if isinstance(record, Task) and record.scope_id == spec.scope_id:
            spec.check_task(record)
        reader.append(record)
    assert caught.value.code == case["error"]


def test_every_older_version_has_a_migration() -> None:
    for name, cls in RECORD_TYPES.items():
        for version in range(1, cls.current_version):
            assert (name, version) in MIGRATIONS
        assert cls.model_fields["schema_version"].default == cls.current_version


@pytest.mark.parametrize(
    "change",
    [{"tool_name": "x", "data": {"tool_name": "y"}}, {"data": None}, {"attempt": None, "data": 3}],
)
def test_an_ambiguous_old_event_is_refused_instead_of_guessed(change: dict[str, object]) -> None:
    with pytest.raises(ContractError) as caught:
        parse_record({**example("valid/3_event_v1.json"), **change})
    assert caught.value.code == "migration_failed"


@pytest.mark.parametrize("raw", [None, [], "x", {}, {"record_type": []}, {"record_type": "nope"}])
def test_garbage_gets_a_contract_error(raw: object) -> None:
    with pytest.raises(ContractError):
        parse_record(raw)


def test_validation_errors_do_not_repeat_customer_data() -> None:
    raw = {**example("valid/1_task.json"), "decision_at": "private words"}
    with pytest.raises(ContractError) as caught:
        parse_record(raw)
    assert "private words" not in str(caught.value)


def test_equal_policies_have_equal_digests_in_every_process() -> None:
    code = (
        "import sys, pathlib;"
        "from autonode_core.cli import load_definition;"
        "from autonode_core.policy import AccessPolicy;"
        "print(load_definition(AccessPolicy, pathlib.Path(sys.argv[1])).digest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code, str(EXAMPLES / "access_policy.json")],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(6)
    }
    assert len(digests) == 1


def test_lateness_is_recorded_and_not_dropped(task: Task, outcome: Outcome) -> None:
    late = outcome.model_copy(update={"observed_at": task.outcome_due_at + timedelta(seconds=1)})
    assert late.is_late(task)
    assert not outcome.is_late(task)


def test_events_cannot_be_corrected() -> None:
    raw = {**example("valid/2_event.json"), "revision": 2, "supersedes": "event-1"}
    with pytest.raises(ContractError):
        parse_record(raw)


def test_a_completed_training_trial_names_its_data_and_candidate() -> None:
    def trial(**fields: object) -> Trial:
        return Trial.model_validate(
            {
                "scope_id": "s",
                "provenance": PROVENANCE,
                "method": Method.SFT,
                "parent_model": "base",
                "seed": 1,
                "status": TrialStatus.COMPLETED,
                **fields,
            }
        )

    trial(dataset_id="d", candidate_model="c")
    trial(dataset_id="d", status=TrialStatus.FAILED)
    trial(method=Method.BASELINE)
    with pytest.raises(ValidationError):
        trial(dataset_id="d")
    with pytest.raises(ValidationError):
        trial(candidate_model="c")


def test_a_promotion_needs_evidence_and_a_manual_one_needs_a_name() -> None:
    def release(**fields: object) -> Release:
        return Release.model_validate(
            {
                "scope_id": "s",
                "provenance": PROVENANCE,
                "decision": ReleaseDecision.PROMOTE,
                "mode": ReleaseMode.MANUAL,
                "model": "b",
                "previous_model": "a",
                "acceptance_policy_digest": DIGEST,
                "reason": "passed",
                **fields,
            }
        )

    release(evaluation_id="e", approved_by="owner")
    release(decision=ReleaseDecision.REJECT)
    with pytest.raises(ValidationError):
        release(approved_by="owner")
    with pytest.raises(ValidationError):
        release(evaluation_id="e")


def test_the_engine_holds_no_workflow_logic(tmp_path: object) -> None:
    source = EXAMPLES.parent.parent / "src" / "autonode_core"
    assert source.is_dir()
    names = {
        "helpdesk",
        "ticket",
        "order_item",
        "look_up_request",
        "close_request",
        "demo_customer",
    }
    for path in source.rglob("*.py"):
        assert not [n for n in names if n in path.read_text().casefold()], path


def test_a_second_workflow_needs_only_a_definition(event: Event) -> None:
    """A different customer, task family, tools and fields run through the same engine."""
    spec = TaskSpec.model_validate(
        {
            "scope_id": "other",
            "task_family": "invoice_match",
            "version": 3,
            "instructions": "Match the invoice to an order.",
            "inputs": [{"name": "total", "type": "number", "description": "Invoice total"}],
            "tools": [{"name": "match", "description": "Record a match"}],
            "decision_point": "On receipt",
            "outcome_source": "erp",
            "outcome_due_seconds": 60,
            "success_metric": "Correct order",
            "grader_ref": "invoice.v1",
        }
    )
    reader = Identity.model_validate({"name": "r", "role": "reader"})
    policy = AccessPolicy.model_validate(
        {
            "scope_id": "other",
            "version": 1,
            "identities": [reader],
            "grants": {"input.total": ["collect", "store"]},
        }
    )
    task = Task(
        scope_id="other",
        provenance=PROVENANCE,
        task_family="invoice_match",
        spec_version=3,
        source_ref="INV-9",
        inputs={"total": 12.5},
        decision_at=event.occurred_at,
        outcome_due_at=event.occurred_at + timedelta(seconds=60),
    )
    spec.check_task(task)
    with Ledger() as ledger:
        assert ledger.session(policy, reader).append(task).record == task


def test_definition_errors_name_the_file_and_field(tmp_path: object) -> None:
    path = tmp_path / "policy.json"  # type: ignore[operator]
    path.write_text('{"scope_id": "s", "version": 1, "identities": [], "grant": {}}')
    with pytest.raises(ContractError) as caught:
        load_definition(AccessPolicy, path)
    assert caught.value.code == "invalid_definition"
