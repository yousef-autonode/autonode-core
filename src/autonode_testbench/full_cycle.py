"""A simulated customer around the engine's loop: requests, systems, experts and a calendar.

Everything it tells the engine goes through the ledger, as a real customer's would. The loop itself
is autonode_core.loop, and knows nothing of what is in here.
"""

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from autonode_core.capture import Recorder
from autonode_core.continual import (
    Curated,
    Diagnosed,
    Frozen,
    ObservationPolicy,
    Permit,
    Selected,
    TriggerPolicy,
)
from autonode_core.contracts import (
    CorrectedStep,
    Correction,
    Outcome,
    PrivateEvidence,
    Provenance,
    Task,
)
from autonode_core.environments import Case, Receipt, ToolStatus, run_attempt
from autonode_core.evaluation import grade_all
from autonode_core.loop import AFTER, BEFORE, Deployment, Plan, Steps
from autonode_core.loop.platform import Platform
from autonode_core.models import ModelAgent, ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy
from autonode_core.selection import NextStep, TrialPolicy
from autonode_core.store import Ledger
from autonode_testbench.workplace import TRAFFIC, WORKFLOWS

SOURCE = Provenance(source="simulator", producer="workplace")
EXPERT = Provenance(source="expert_desk", producer="scripted_expert")
START = datetime(2027, 1, 1, tzinfo=UTC)
PERIOD = timedelta(days=1)

OBSERVATION = ObservationPolicy(
    origin=START,
    period_seconds=PERIOD.total_seconds(),
    outcome_sources=frozenset({SOURCE.source}),
    task_sources=frozenset({SOURCE.source}),
    correction_sources=frozenset({EXPERT.source}),
)
TRIGGER = TriggerPolicy(
    reference_miss_rate=0.05,
    minimum_rise=0.05,
    sustained=2,
    minimum_matured=50,
    minimum_coverage=0.9,
    maximum_incomplete=0.05,
    maximum_untrusted=0.05,
)


def plan(trials: TrialPolicy, **changes: Any) -> Plan:
    return Plan(observation=OBSERVATION, trigger=TRIGGER, trials=trials, **changes)


class Calendar:
    """The customer's own, so a day need not take a day."""

    def __init__(self, folder: Path) -> None:
        self._path = folder / "day"

    def now(self) -> datetime:
        return START + PERIOD * (int(self._path.read_text()) if self._path.exists() else 0)

    def next_day(self) -> None:
        self._path.write_text(str((self.now() - START) // PERIOD + 1))


class Desk(Deployment):
    """One place of work whose model looks after itself. After a crash, a new one carries on."""

    def __init__(
        self,
        folder: Path,
        platform: Platform,
        access: AccessPolicy,
        acceptance: AcceptancePolicy,
        base: ModelManifest,
        environment: dict[str, str],
        plan: Plan,
        exams: Path,
        name: str | None = None,
        work: str = "helpdesk",
        per_period: int = 150,
        while_releasing: int = 100,
        ledger: Ledger | None = None,
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.calendar = Calendar(folder)
        super().__init__(
            folder,
            platform,
            work,
            WORKFLOWS[work],
            access,
            acceptance,
            base,
            environment,
            plan,
            exams,
            name,
            ledger,
            now=self.calendar.now,
            wait=self._more_work,
        )
        self.per_period, self._while_releasing = per_period, while_releasing
        self._traffic = TRAFFIC[work]
        self._writing = threading.Lock()
        # What the expert desk does with a failed request. Tests replace it.
        self.correct: Callable[[Case, Receipt], Correction | None] = self.by_expert

    def live(self, seeds: Sequence[int]) -> None:
        for seed in seeds:
            self.handle(self._traffic.requests(seed, self.per_period))
            self.calendar.next_day()

    def _more_work(self) -> None:
        """While a release waits, requests keep coming in."""
        path = self.folder / "batches"
        with self._writing:
            batch = int(path.read_text()) if path.exists() else 0
            path.write_text(str(batch + 1))
        self.handle(self._traffic.requests(7000 + batch, self._while_releasing))

    def handle(self, cases: Sequence[Case]) -> None:
        """Requests, handled by whichever model the router picks and judged by the workplace."""
        begun = {task.record_id for task in self.session("reader").all(Task)}
        # After a crash halfway, what was begun stays as it is and the rest is done.
        new = [case for case in cases if _task_name(case) not in begun]
        with ThreadPoolExecutor(self.plan.parallel) as pool:
            list(pool.map(self._one, new))

    def _one(self, case: Case) -> None:
        reader, now, spec = self.session("reader"), self.calendar.now(), self.spec
        about: dict[str, Any] = {"scope_id": spec.scope_id, "provenance": SOURCE}
        task = Task(
            **about,
            record_id=_task_name(case),
            task_family=spec.task_family,
            spec_version=spec.version,
            source_ref=case.case_id,
            inputs=case.inputs,
            decision_at=now,
            outcome_due_at=now + timedelta(seconds=spec.outcome_due_seconds),
        )
        reader.append(task)
        receipt = self.attempt(task.record_id, case)
        self.session("evaluator").append(
            PrivateEvidence(
                **about,
                task_id=task.record_id,
                values={BEFORE: case.initial_state, AFTER: receipt.final_state},
            )
        )
        [score] = grade_all(self.workflow.grader, [receipt])
        good = score.success and not score.errors
        reader.append(
            Outcome(
                **about,
                task_id=task.record_id,
                success=good,
                details={"errors": list(score.errors)} if score.errors else {},
                observed_at=now,
            )
        )
        if not good and (given := self.correct(case, receipt)) is not None:
            reader.append(given)

    def attempt(self, task_id: str, case: Case) -> Receipt:
        """The work itself, with Core's own agent. A customer with an agent of their own has it
        in an application of theirs instead."""
        recorder = Recorder(self.session("reader"), task_id, f"{task_id}.1", SOURCE)
        agent = ModelAgent(self.router.engine_for(task_id), self.workflow.decoding)
        result = run_attempt(self.spec, self.workflow.simulator, case, agent, listener=recorder)
        recorder.end(result.status)
        recorder.flush()
        return result.receipt

    def by_expert(self, case: Case, receipt: Receipt) -> Correction:
        """The scripted expert does the same request over."""
        family = self._traffic.family
        spec, simulator = self.spec, self.workflow.simulator
        done = run_attempt(spec, simulator, case, family.expert(case)).receipt
        return Correction(
            scope_id=spec.scope_id,
            provenance=EXPERT,
            task_id=_task_name(case),
            author="expert_1",
            steps=tuple(
                CorrectedStep(
                    tool=step.action.tool,
                    arguments=step.action.arguments,
                    text=step.action.text,
                    timed_out=step.result.status is ToolStatus.TIMEOUT,
                )
                for step in done.steps
            ),
            message=done.final_message or "",
            note=family.correction(case),
            no_change=done.final_state == case.initial_state,
        )


def _task_name(case: Case) -> str:
    return f"task-{case.case_id.split('/')[0]}"


class ReadyMade(Steps):
    """Offers a model that exists already, such as a poor one to see what happens if it gets
    through."""

    def __init__(self, deployment: Deployment, candidate: str, why: str = "a drill") -> None:
        super().__init__(deployment)
        self._candidate, self._why = candidate, why

    def curate(self, key: str, frozen: Frozen) -> Curated:
        return Curated(dataset_id="none")

    def diagnose(self, key: str, data: Curated, frozen: Frozen, permit: Permit) -> Diagnosed:
        return Diagnosed(next_step=NextStep.TRAIN, reason=self._why)

    def select(self, key: str, data: Curated, maximum_compute: float, permit: Permit) -> Selected:
        return Selected(candidate=self._candidate, compute=0, reason=self._why)
