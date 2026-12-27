"""The engineering plan's acceptance test for package 01, clause by clause."""

import copy

import pytest
from conftest import PROVENANCE, example

from autonode_core.contracts import Event, Outcome, PrivateEvidence, Snapshot, Task, parse_record
from autonode_core.contracts.base import digest_of
from autonode_core.errors import PolicyViolation
from autonode_core.policy import build_model_request, check_model_request
from autonode_core.store import Session
from autonode_core.workflows import TaskSpec


def test_an_old_event_survives_a_schema_upgrade(reader: Session, task: Task) -> None:
    old = example("valid/3_event_v1.json")
    before = copy.deepcopy(old)
    parsed = parse_record(old)
    event = parsed.record

    assert isinstance(event, Event)
    assert (parsed.original_version, event.schema_version) == (1, 2)
    assert event.payload == {"tool_name": old["tool_name"], "tool_args": old["tool_args"]}
    assert event.attempt_id == "task-1/attempt-1"
    for name in ("record_id", "scope_id", "task_id", "sequence", "kind"):
        assert getattr(event, name) == old[name]
    assert event.complete is None, "v1 did not say, so the upgrade must not claim completeness"
    assert old == before
    assert parsed.original_digest == digest_of(before)

    reader.append(task)
    reader.append(event)
    assert reader.get(event.record_id) == event


def test_another_customers_record_is_rejected(reader: Session, task: Task) -> None:
    with pytest.raises(PolicyViolation) as caught:
        reader.append(task.model_copy(update={"scope_id": "another_customer"}))
    assert caught.value.code == "cross_scope"


def test_a_missing_permission_is_rejected(reader: Session, task: Task, event: Event) -> None:
    reader.append(task)
    with pytest.raises(PolicyViolation) as caught:
        reader.append(event.model_copy(update={"payload": {"ungranted": "secret text"}}))
    assert caught.value.code == "missing_permission"
    assert "event.tool_call.ungranted" in caught.value.message
    assert "secret text" not in caught.value.message


@pytest.mark.parametrize(
    ("smuggled", "code"),
    [
        ({"expected_state": {"office": "Building B, Floor 9"}}, "private_field_in_request"),
        ({"note": "hint: BUILDING b,  floor 9"}, "private_value_in_request"),
        ({"steps": [{"deep": ["Building B, Floor 9"]}]}, "private_value_in_request"),
        ({"grader_ref": "helpdesk.final_state.v1"}, "private_field_in_request"),
    ],
)
def test_a_private_answer_in_a_model_request_is_rejected(
    spec: TaskSpec, task: Task, smuggled: dict[str, object], code: str
) -> None:
    evidence = PrivateEvidence(
        scope_id=task.scope_id,
        provenance=PROVENANCE,
        task_id=task.record_id,
        values={"expected_state": {"office": "Building B, Floor 9"}},
    )
    request = build_model_request(spec, task)
    check_model_request(spec, request, evidence)

    with pytest.raises(PolicyViolation) as caught:
        check_model_request(spec, {**request, **smuggled}, evidence)
    assert caught.value.code == code
    assert "Floor 9" not in str(caught.value)


def test_a_correction_supersedes_without_rewriting_the_experiment(
    reader: Session, curator: Session, task: Task, outcome: Outcome, correction: Outcome
) -> None:
    reader.append(task)
    reader.append(outcome)
    experiment = curator.take_snapshot([task.record_id], PROVENANCE)

    reader.append(correction)

    assert reader.outcome(task.record_id) == correction
    assert reader.outcome(task.record_id, cutoff=experiment.cutoff) == outcome
    unchanged = curator.get(experiment.record_id)
    assert isinstance(unchanged, Snapshot)
    assert unchanged == experiment
    assert [curator.get(i) for i in unchanged.outcome_ids] == [outcome]
    assert curator.take_snapshot([task.record_id], PROVENANCE).outcome_ids == ("outcome-2",)
