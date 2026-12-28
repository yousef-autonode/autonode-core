from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from conftest import PROVENANCE, identity

from autonode_core.capture import Recorder
from autonode_core.continual import ObservationPolicy, TriggerPolicy, detect, observe
from autonode_core.contracts import EventKind, Outcome, Provenance, Revocation, Task
from autonode_core.environments import AttemptStatus
from autonode_core.errors import ContractError
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger, Session

START = datetime(2027, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
SPECS = {1: "sha256:" + "1" * 64, 2: "sha256:" + "2" * 64}
POLICY = ObservationPolicy(
    origin=START,
    period_seconds=DAY.total_seconds(),
    outcome_sources=frozenset({"simulator"}),
    task_sources=frozenset({"simulator"}),
)


class Work:
    def __init__(self, session: Session, task: Task) -> None:
        self.session, self.example, self.count = session, task, 0

    def add(
        self,
        day: int,
        success: bool | None = True,
        source: str = "simulator",
        judged_by: str = "simulator",
        recorded: bool = True,
        version: int = 1,
    ) -> str:
        self.count += 1
        made = self.example.model_copy(
            update={
                "record_id": f"task-{self.count}",
                "source_ref": f"task-{self.count}",
                "provenance": Provenance(source=source, producer="test"),
                "decision_at": START + day * DAY,
                "outcome_due_at": START + (day + 1) * DAY,
                "spec_version": version,
            }
        )
        self.session.append(made)
        recorder = Recorder(self.session, made.record_id, f"{made.record_id}/1", PROVENANCE)
        recorder.record(EventKind.MODEL_RESPONSE, {"text": "done"})
        if recorded:
            recorder.end(AttemptStatus.FINISHED)
        assert recorder.flush()
        if success is not None:
            self.session.append(
                Outcome(
                    scope_id=made.scope_id,
                    provenance=Provenance(source=judged_by, producer="test"),
                    task_id=made.record_id,
                    success=success,
                    observed_at=START + day * DAY,
                )
            )
        return made.record_id

    def seen(self, days: float = 10, **about: Any) -> Any:
        return observe(self.session, START + days * DAY, POLICY, SPECS, lambda t: "all", **about)


@pytest.fixture
def work(ledger: Ledger, policy: AccessPolicy, task: Task) -> Work:
    return Work(ledger.session(policy, identity(policy, "capture")), task)


def test_periods_are_counted_from_what_the_source_system_reported(work: Work) -> None:
    for success in (True, False, None):
        work.add(0, success)
    # What the model thinks of its own work is no outcome.
    work.add(0, False, judged_by="model")
    work.add(1)
    first, second = work.seen()
    assert (first.period, first.tasks, first.matured, first.misses) == (0, 4, 2, 1)
    assert first.incomplete == first.untrusted == 0 and not first.upstream_outage
    assert (second.period, second.tasks) == (1, 1)


def test_an_unfinished_period_and_an_early_outcome_wait(work: Work) -> None:
    work.add(0)
    work.add(1)
    assert [w.period for w in work.seen(1.5)] == [0]
    late = work.example.model_copy(
        update={
            "record_id": "late",
            "source_ref": "late",
            "decision_at": START,
            "outcome_due_at": START + 5 * DAY,
        }
    )
    work.session.append(late)
    work.session.append(
        Outcome(
            scope_id=late.scope_id,
            provenance=PROVENANCE,
            task_id="late",
            success=False,
            observed_at=START,
        )
    )
    assert [w.misses for w in work.seen(3) if w.period == 0] == [0]
    assert [w.misses for w in work.seen(6) if w.period == 0] == [1]


def test_doubtful_records_are_reported_as_shares(work: Work) -> None:
    work.add(0)
    work.add(0, recorded=False)
    work.add(0, source="web_form")
    work.add(0)
    (window,) = work.seen(outages=frozenset({0}))
    assert (window.incomplete, window.untrusted, window.upstream_outage) == (0.25, 0.25, True)


def test_withdrawn_tasks_are_not_counted(work: Work) -> None:
    work.add(0)
    withdrawn = work.add(0, False)
    work.session.append(
        Revocation(
            scope_id="demo_customer", provenance=PROVENANCE, task_id=withdrawn, reason="asked"
        )
    )
    (window,) = work.seen()
    assert (window.tasks, window.misses) == (1, 0)


def test_a_mixed_period_does_not_pass_for_the_new_task_definition(work: Work) -> None:
    work.add(0, version=2)
    work.add(0, version=1)
    assert work.seen()[0].task_spec_digest == SPECS[1]
    work.add(0, version=3)
    with pytest.raises(ContractError, match="unknown_spec_version"):
        work.seen()


def test_a_lasting_problem_in_the_ledger_triggers_a_cycle(work: Work) -> None:
    for day in range(3):
        for number in range(10):
            work.add(day, success=number > 2)
    policy = TriggerPolicy(
        reference_miss_rate=0.02,
        minimum_rise=0.03,
        sustained=3,
        minimum_matured=10,
        minimum_coverage=0.9,
        maximum_incomplete=0,
        maximum_untrusted=0,
    )
    (trigger,) = detect(work.seen(), SPECS[1], policy).triggers
    assert trigger.miss_rate == pytest.approx(0.3)
