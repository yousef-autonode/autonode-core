"""Runs testbench cases through capture, the way a live integration would."""

from datetime import UTC, datetime, timedelta

from conftest import PROVENANCE

from autonode_core.capture import Recorder
from autonode_core.contracts import Outcome, Task
from autonode_core.environments import Agent, AttemptResult, Case, run_attempt
from autonode_core.store import Session
from autonode_testbench.helpdesk import SCOPE, FinalStateGrader, HelpdeskSimulator, task_spec

START = datetime(2026, 12, 27, 10, tzinfo=UTC)


def store_task(reader: Session, case: Case) -> Task:
    task = Task(
        scope_id=SCOPE,
        provenance=PROVENANCE,
        task_family="helpdesk_request",
        spec_version=1,
        source_ref=case.case_id,
        inputs=case.inputs,
        decision_at=START,
        outcome_due_at=START + timedelta(hours=1),
    )
    stored = reader.append(task).record
    assert isinstance(stored, Task)
    return stored


def store_outcome(reader: Session, task: Task, success: bool) -> Outcome:
    outcome = Outcome(
        scope_id=SCOPE,
        provenance=PROVENANCE,
        task_id=task.record_id,
        success=success,
        observed_at=START + timedelta(minutes=5),
    )
    reader.append(outcome)
    return outcome


def capture(
    reader: Session, case: Case, agent: Agent, attempt: str = "1", capacity: int = 1000
) -> tuple[Task, AttemptResult, Recorder]:
    task = store_task(reader, case)
    recorder = Recorder(reader, task.record_id, f"{task.record_id}/{attempt}", PROVENANCE, capacity)
    result = run_attempt(task_spec(), HelpdeskSimulator(), case, agent, listener=recorder)
    recorder.end(result.status)
    recorder.flush()
    return task, result, recorder


def succeeded(result: AttemptResult) -> bool:
    return FinalStateGrader().grade(result.receipt).success
