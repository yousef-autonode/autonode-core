import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import PROVENANCE, identity
from test_release import APPROVED, BASE, ROLLOUT, SPEC, Engine, bundle

from autonode_core.cli import main
from autonode_core.continual import (
    Always,
    AutonomyPolicy,
    Control,
    Curated,
    Cycle,
    Diagnosed,
    Ending,
    Frozen,
    Guard,
    Journal,
    Pace,
    Permit,
    Released,
    Selected,
    Stopped,
    Tested,
    TriggerPolicy,
    Window,
    detect,
    roll_out,
    run_cycle,
)
from autonode_core.contracts import (
    DatasetVersion,
    Evaluation,
    Release,
    ReleaseDecision,
    Split,
)
from autonode_core.environments import run_attempt
from autonode_core.errors import AutoNodeError, ConflictError, PolicyViolation
from autonode_core.models import Decoding, ModelAgent
from autonode_core.policy import AccessPolicy, Automation
from autonode_core.release import Rollout, in_use
from autonode_core.selection import NextStep
from autonode_core.store import Ledger
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
)

# The name makes pytest take it for a test class.
Tested.__test__ = False  # type: ignore[attr-defined]

A, B, C = ("sha256:" + letter * 64 for letter in "abc")
AUTOMATIC = APPROVED.model_copy(
    update={
        "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
        "automatic_release_evidence": frozenset({Split.RELEASE}),
    }
)
POLICY = AutonomyPolicy(
    workflow="helpdesk",
    pace=Pace(minimum_seconds_between=100, minimum_new_outcomes=50),
    maximum_compute=10,
    holdouts=("sealed-1", "sealed-2", "sealed-3"),
    approved_by="yousef",
)
STEPS = ("curate", "diagnose", "select", "test", "release")


def frozen(cutoff: int = 100, parent: str = A) -> Frozen:
    return Frozen(
        workflow="helpdesk",
        parent=parent,
        cutoff=cutoff,
        outcomes=cutoff,
        trigger="orders missed",
        policies={"acceptance": C},
    )


class Crash(BaseException):
    """The process dies. Nothing in it gets to react."""


@dataclass
class Fake:
    """Answers with results, and remembers which jobs it started under which key."""

    results: dict[str, Any] = field(default_factory=dict)
    active: str = A
    policy: str = C
    jobs: dict[str, Any] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    holdouts: list[str] = field(default_factory=list)
    promotions: int = 0
    # Runs inside a step, before or after its job was started.
    before: Callable[[str], None] = lambda step: None
    after: Callable[[str], None] = lambda step: None

    def parent(self) -> str:
        return self.active

    def policies(self) -> dict[str, str]:
        return {"acceptance": self.policy}

    def _do(self, key: str, usual: Any) -> Any:
        step = key.split("/")[1]
        self.calls.append(step)
        self.before(step)
        self.jobs.setdefault(key, self.results.get(step, usual))
        self.after(step)
        return self.jobs[key]

    def curate(self, key: str, frozen: Frozen) -> Curated:
        return self._do(key, Curated(dataset_id="data"))

    def diagnose(self, key: str, data: Curated, frozen: Frozen, permit: Permit) -> Diagnosed:
        return self._do(key, Diagnosed(next_step=NextStep.TRAIN, reason="the model's own"))

    def select(self, key: str, data: Curated, maximum_compute: float, permit: Permit) -> Selected:
        return self._do(key, Selected(candidate=B, compute=5, reason="best"))

    def test(self, key: str, candidate: str, holdout: str, permit: Permit) -> Tested:
        self.holdouts.append(holdout)
        return self._do(key, Tested(accepted=True, evaluation_id="eval", reason="passed"))

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released:
        self.calls.append("release")
        self.before("release")
        if key not in self.jobs:
            objection = guard()
            if objection is not None:
                return Released(decision=ReleaseDecision.RETAIN, reason=objection)
            usual = Released(decision=ReleaseDecision.PROMOTE, reason="fine")
            self.jobs[key] = self.results.get("release", usual)
            if self.jobs[key].decision is ReleaseDecision.PROMOTE:
                self.promotions += 1
                self.active = candidate
        self.after("release")
        return self.jobs[key]


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def journal(tmp_path: Path, clock: Clock) -> Iterator[Journal]:
    opened = Journal(tmp_path / "journal.sqlite", clock)
    yield opened
    opened.close()


def run(journal: Journal, work: Any, start: Frozen | None = None, **changes: Any) -> Cycle:
    policy = POLICY.model_copy(update=changes)
    return run_cycle(journal, start or frozen(), work, policy, AUTOMATIC)


# Triggers

TRIGGERS = TriggerPolicy(
    reference_miss_rate=0.02,
    minimum_rise=0.03,
    sustained=3,
    minimum_matured=50,
    minimum_coverage=0.7,
    maximum_incomplete=0.05,
    maximum_untrusted=0.1,
)


def windows(misses: int = 10, periods: tuple[int, ...] = (1, 2, 3), **about: Any) -> list[Window]:
    usual = {"cohort": "orders", "tasks": 100, "matured": 100, "task_spec_digest": A}
    return [Window(period=p, misses=misses, **(usual | about)) for p in periods]


def test_a_lasting_problem_triggers_a_cycle() -> None:
    found = detect(windows() + windows(misses=1, cohort="updates"), A, TRIGGERS)
    assert [t.cohort for t in found.triggers] == ["orders"] and not found.ignored
    assert found.triggers[0].miss_rate == pytest.approx(0.1)


def test_one_bad_period_or_a_missing_one_is_not_lasting() -> None:
    last_only = windows(1, (1, 2)) + windows(10, (3,))
    for seen in (last_only, windows(periods=(1, 2)), windows(periods=(1, 2, 4))):
        assert not detect(seen, A, TRIGGERS).triggers


@pytest.mark.parametrize(
    "about",
    [
        {"task_spec_digest": B},
        {"upstream_outage": True},
        {"incomplete": 0.2},
        {"untrusted": 0.3},
        {"matured": 40},
        {"matured": 60},
    ],
)
def test_a_problem_with_another_explanation_is_ignored(about: dict[str, Any]) -> None:
    found = detect(windows(periods=(1, 2)) + windows(periods=(3,), **about), A, TRIGGERS)
    assert not found.triggers and found.ignored["orders"][0].startswith("period 3: ")


# Endings


def test_a_cycle_runs_unattended_to_a_promotion(journal: Journal) -> None:
    work = Fake()
    cycle = run(journal, work)
    assert (cycle.ending, work.active, work.calls) == (Ending.PROMOTE, B, list(STEPS))


@pytest.mark.parametrize(
    ("results", "ending", "last_step"),
    [
        ({"diagnose": Diagnosed(next_step="nothing", reason="few")}, "retain", "diagnose"),
        ({"diagnose": Diagnosed(next_step="fix_outside", reason="tool")}, "pause", "diagnose"),
        ({"select": Selected(candidate=None, compute=5, reason="none")}, "retain", "select"),
        ({"select": Selected(candidate=B, compute=11, reason="best")}, "pause", "select"),
        ({"test": Tested(accepted=False, evaluation_id="e", reason="no")}, "quarantine", "test"),
        ({"test": Tested(accepted=None, evaluation_id="e", reason="?")}, "pause", "test"),
        ({"release": Released(decision="rollback", reason="slow")}, "rollback", "release"),
        ({"release": Released(decision="stage", reason="odd")}, "pause", "release"),
    ],
)
def test_every_other_ending_keeps_the_incumbent(
    journal: Journal, results: dict[str, Any], ending: str, last_step: str
) -> None:
    work = Fake(results)
    cycle = run(journal, work)
    assert cycle.ending == ending and cycle.reason
    assert work.active == A and work.calls[-1] == last_step


def test_without_authority_the_cycle_waits_for_a_person(journal: Journal) -> None:
    work = Fake()
    cycle = run_cycle(journal, frozen(), work, POLICY, APPROVED)
    assert cycle.ending is Ending.PAUSE and "automation_not_allowed" in (cycle.reason or "")
    assert "release" not in work.calls


def test_promoting_alone_needs_the_authority_to_go_back(journal: Journal) -> None:
    forward = AUTOMATIC.model_copy(update={"allowed_automation": frozenset({Automation.PROMOTE})})
    work = Fake()
    assert run_cycle(journal, frozen(), work, POLICY, forward).ending is Ending.PAUSE
    assert work.promotions == 0


def test_an_approval_covers_one_workflow(journal: Journal) -> None:
    with pytest.raises(PolicyViolation, match="wrong_workflow"):
        run(journal, Fake(), workflow="payroll")


def test_a_release_in_between_makes_the_candidate_out_of_date(journal: Journal) -> None:
    work = Fake()

    def overtake(step: str) -> None:
        if step == "test":
            work.active = C

    work.after = overtake
    cycle = run(journal, work)
    assert cycle.ending is Ending.RETAIN and "came first" in (cycle.reason or "")
    assert work.active == C and work.promotions == 0


@pytest.mark.parametrize("step", ["curate", "test"])
def test_a_policy_change_pauses_the_cycle(journal: Journal, step: str) -> None:
    work = Fake()

    def change(now: str) -> None:
        if now == step:
            work.policy = A

    work.after = change
    cycle = run(journal, work)
    assert cycle.ending is Ending.PAUSE and "policy changed" in (cycle.reason or "")
    assert work.calls[-1] == step


def test_a_policy_change_during_the_release_prevents_the_promotion(journal: Journal) -> None:
    work = Fake()

    def change(now: str) -> None:
        if now == "release":
            work.policy = A

    work.before = change
    assert run(journal, work).ending is Ending.RETAIN and work.promotions == 0


# Restarts


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("moment", ["before", "after"])
def test_a_crash_anywhere_duplicates_nothing(
    tmp_path: Path, clock: Clock, step: str, moment: str
) -> None:
    work = Fake()

    def crash(now: str) -> None:
        if now == step:
            setattr(work, moment, lambda step: None)
            raise Crash

    setattr(work, moment, crash)
    first = Journal(tmp_path / "journal.sqlite", clock)
    with pytest.raises(Crash):
        run(first, work)
    first.close()

    second = Journal(tmp_path / "journal.sqlite", clock)
    unfinished = second.unfinished("helpdesk")
    assert unfinished is not None and unfinished.frozen == frozen()
    assert run(second, work, unfinished.frozen).ending is Ending.PROMOTE
    assert work.promotions == 1 and len(work.jobs) == len(STEPS)
    assert work.calls.count(step) == 2 and len(work.calls) == len(STEPS) + 1
    assert set(work.holdouts) == {"sealed-1"}
    second.close()


def test_the_same_trigger_twice_is_one_cycle(journal: Journal) -> None:
    work = Fake()
    assert run(journal, work) == run(journal, work)
    assert len(work.calls) == len(STEPS) and len(journal.history("helpdesk")) == 1


def test_a_killed_process_is_carried_on_by_the_next(tmp_path: Path) -> None:
    """The real thing: another process, killed by the system in the middle of a step."""
    path = tmp_path / "journal.sqlite"
    script = (
        "import sys, time; from pathlib import Path; import test_continual as t\n"
        "work = t.Fake()\n"
        "def hang(step):\n"
        "    if step == 'select':\n"
        "        print('selecting', flush=True); time.sleep(60)\n"
        "work.after = hang\n"
        "t.run(t.Journal(Path(sys.argv[1])), work)\n"
    )
    paths = os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(path)],
        stdout=subprocess.PIPE,
        env=os.environ | {"PYTHONPATH": paths},
    )
    assert process.stdout is not None and process.stdout.readline() == b"selecting\n"
    journal, work = Journal(path), Fake()
    with pytest.raises(ConflictError, match="already_running"):
        run(journal, work)
    process.send_signal(signal.SIGKILL)
    process.wait()
    process.stdout.close()
    assert run(journal, work).ending is Ending.PROMOTE
    assert work.calls == ["select", "test", "release"]
    journal.close()


def test_a_step_is_tried_again_but_not_forever(journal: Journal) -> None:
    work, waited = Fake(), []

    def fail(step: str) -> None:
        if step == "select":
            raise OSError("no machine free")

    work.before = fail
    cycle = run_cycle(journal, frozen(), work, POLICY, AUTOMATIC, waited.append)
    assert cycle.ending is Ending.PAUSE and "no machine free" in (cycle.reason or "")
    assert work.calls.count("select") == 3 and waited == [1, 2, 3]


def test_a_step_that_kills_the_process_every_time_is_given_up(journal: Journal) -> None:
    work = Fake()

    def crash(step: str) -> None:
        if step == "select":
            raise Crash

    work.before = crash
    for _ in range(3):
        with pytest.raises(Crash):
            run(journal, work)
    assert run(journal, work).ending is Ending.PAUSE


def test_a_refusal_is_not_tried_again(journal: Journal) -> None:
    work = Fake()

    def refuse(step: str) -> None:
        raise PolicyViolation("missing_permission", "input.message (train)")

    work.before = refuse
    cycle = run(journal, work)
    assert cycle.ending is Ending.PAUSE and work.calls == ["curate"]


# Pace


def test_cycles_need_time_and_new_evidence_between_them(journal: Journal, clock: Clock) -> None:
    run(journal, Fake({"select": Selected(candidate=None, compute=1, reason="none")}))
    with pytest.raises(PolicyViolation, match="too_soon"):
        run(journal, Fake(), frozen(200))
    clock.now += 100
    with pytest.raises(PolicyViolation, match="nothing_new"):
        run(journal, Fake(), frozen(149))
    assert run(journal, Fake(), frozen(150)).ending is Ending.PROMOTE


def test_one_cycle_at_a_time(journal: Journal, clock: Clock) -> None:
    journal.open(frozen(), POLICY.pace)
    clock.now += 1000
    with pytest.raises(ConflictError, match="cycle_open"):
        run(journal, Fake(), frozen(500))


def test_sealed_cases_are_opened_for_one_cycle_only(journal: Journal, clock: Clock) -> None:
    opened, endings = [], []
    for number in range(4):
        clock.now += 1000
        failing = {"test": Tested(accepted=False, evaluation_id="e", reason="no")}
        work = Fake(failing)
        endings.append(run(journal, work, frozen(100 * (number + 1))).ending)
        opened += work.holdouts
    assert opened == list(POLICY.holdouts)
    assert endings == [Ending.QUARANTINE] * 3 + [Ending.PAUSE]


# The switch


@pytest.mark.parametrize("step", STEPS[:-1])
def test_a_stop_from_outside_prevents_everything_after_it(
    journal: Journal, tmp_path: Path, step: str
) -> None:
    work = Fake()

    def stop(now: str) -> None:
        if now == step:
            arguments = ["--set", "stopped", "--by", "yousef", "--reason", "test"]
            assert main(["control", str(tmp_path / "journal.sqlite"), "helpdesk", *arguments]) == 0

    work.after = stop
    cycle = run(journal, work)
    assert cycle.ending is Ending.PAUSE and "stopped by yousef" in (cycle.reason or "")
    assert work.calls[-1] == step and work.promotions == 0
    with pytest.raises(PolicyViolation, match="automation_off"):
        run(journal, work, frozen(1000))
    # Resuming allows new cycles. It does not revive the stopped one.
    journal.set_control("helpdesk", Control.RUNNING, "yousef", "done")
    assert run(journal, work).ending is Ending.PAUSE and work.calls[-1] == step


def test_a_cycle_stopped_and_resumed_at_once_stays_ended(journal: Journal) -> None:
    work = Fake()

    def flick(now: str) -> None:
        if now == "select":
            journal.set_control("helpdesk", Control.STOPPED, "yousef", "test")
            journal.set_control("helpdesk", Control.RUNNING, "yousef", "done")

    work.after = flick
    assert run(journal, work).ending is Ending.PAUSE and work.calls[-1] == "select"


def test_a_stop_while_waiting_to_try_again_is_obeyed(journal: Journal) -> None:
    work = Fake()

    def fail(step: str) -> None:
        raise OSError("no machine free")

    def stop(attempt: int) -> None:
        journal.set_control("helpdesk", Control.STOPPED, "yousef", "test")

    work.before = fail
    run_cycle(journal, frozen(), work, POLICY, AUTOMATIC, stop)
    assert work.calls == ["curate"]


@pytest.mark.parametrize("resumed", [False, True])
def test_a_stop_during_the_release_prevents_the_promotion(journal: Journal, resumed: bool) -> None:
    work = Fake()

    def stop(now: str) -> None:
        if now == "release":
            journal.set_control("helpdesk", Control.STOPPED, "yousef", "test")
            if resumed:
                journal.set_control("helpdesk", Control.RUNNING, "yousef", "done")

    work.before = stop
    assert run(journal, work).ending is Ending.PAUSE
    assert work.promotions == 0


def test_a_suspended_cycle_carries_on_after_a_resume(journal: Journal) -> None:
    work = Fake()

    def suspend(now: str) -> None:
        if now == "diagnose":
            journal.set_control("helpdesk", Control.SUSPENDED, "yousef", "holiday")

    work.after = suspend
    assert run(journal, work).ending is None and work.calls == ["curate", "diagnose"]
    assert run(journal, work).ending is None and len(work.calls) == 2
    journal.set_control("helpdesk", Control.RUNNING, "yousef", "back")
    assert run(journal, work).ending is Ending.PROMOTE and work.calls == list(STEPS)


def test_the_switch_needs_a_name_and_an_existing_journal(
    journal: Journal, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = str(tmp_path / "journal.sqlite")
    assert main(["control", path, "helpdesk", "--set", "stopped"]) == 1
    assert journal.control("helpdesk") is Control.RUNNING
    assert main(["control", str(tmp_path / "typo"), "helpdesk"]) == 1
    assert not (tmp_path / "typo").exists()
    assert main(["control", path, "helpdesk"]) == 0
    assert "check the spelling" in capsys.readouterr().out


# The whole thing, with real rollouts on the simulated helpdesk


class Bench(Fake):
    """Everything but training is real: ledger, evaluation, rollout and served requests."""

    def __init__(self, ledger: Ledger, access: AccessPolicy) -> None:
        super().__init__()
        self.releaser = ledger.session(access, identity(access, "releaser"))
        self.curator = ledger.session(access, identity(access, "curator"))
        self.evaluator = ledger.session(access, identity(access, "evaluator"))
        self.original = bundle()
        self.engines = {self.original.digest(): Engine()}
        self.bundles = {self.original.digest(): self.original}
        self.next_agent: Any = careful_agent
        self.accepted = True
        self.rollouts: list[Rollout] = []
        self.seed = 1
        self.while_serving: Callable[[], None] = lambda: None

    def parent(self) -> str:
        return in_use(self.releaser, self.original.digest())

    def test(self, key: str, candidate: str, holdout: str, permit: Permit) -> Tested:
        snapshot = self.curator.take_snapshot([], PROVENANCE)
        about: dict[str, Any] = {"scope_id": "demo_customer", "provenance": PROVENANCE}
        data = DatasetVersion(
            **about, snapshot_id=snapshot.record_id, split="release", content=A, row_count=0
        )
        self.curator.append(data)
        evaluation = Evaluation(
            **about,
            model=BASE.digest(),
            dataset_id=data.record_id,
            split="release",
            grader_version="v2",
            case_count=600,
            metrics={"accepted": float(self.accepted)},
            acceptance_policy_digest=AUTOMATIC.digest(),
            configuration=self.original.configuration(),
        )
        self.evaluator.append(evaluation)
        return Tested(accepted=self.accepted, evaluation_id=evaluation.record_id, reason="test")

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released:
        new = bundle(tested.evaluation_id)
        self.bundles[new.digest()], self.engines[new.digest()] = new, Engine(self.next_agent)

        def prepare(guard: Guard) -> Rollout:
            old = self.parent()
            pair = [(self.bundles[d], self.engines[d]) for d in (old, new.digest())]
            made = Rollout(
                self.releaser, *pair, AUTOMATIC, ROLLOUT, lambda _: None, objection=guard
            )
            self.rollouts.append(made)
            return made

        return roll_out(
            self.releaser, AUTOMATIC, self.original.digest(), new.digest(), guard, prepare,
            self.serve,
        )  # fmt: skip

    def serve(self, count: int = 600) -> None:
        # Which cases the candidate gets differs per run. The hasty agent goes wrong in about 1 of
        # 15, so 60 cases let it through now and then.
        self.while_serving()
        self.seed += 1
        rollout = self.rollouts[-1]
        for case in generate_cases(self.seed, count):
            used = rollout.bundle_for(case.case_id)
            agent = ModelAgent(rollout.engine_for(case.case_id), Decoding())
            receipt = run_attempt(SPEC, HelpdeskSimulator(), case, agent).receipt
            rollout.report_outcome(case.case_id, used, FinalStateGrader().grade(receipt).errors)


@pytest.fixture
def work(ledger: Ledger, policy: AccessPolicy) -> Bench:
    return Bench(ledger, policy)


def test_the_full_drill(journal: Journal, clock: Clock, work: Bench) -> None:
    """Promoted unattended, then a cycle that changes nothing, then a rollback."""
    first = run(journal, work, frozen(100, work.parent()))
    promoted = work.parent()
    assert first.ending is Ending.PROMOTE and promoted != work.original.digest()

    clock.now += 1000
    work.results["select"] = Selected(candidate=None, compute=5, reason="nothing better")
    assert run(journal, work, frozen(200, promoted)).ending is Ending.RETAIN
    assert work.parent() == promoted

    clock.now += 1000
    del work.results["select"]
    work.next_agent = hasty_agent
    third = run(journal, work, frozen(300, promoted))
    assert third.ending is Ending.ROLLBACK and "repeated_change" in (third.reason or "")
    assert work.parent() == promoted
    receipt = work.rollouts[-1].receipt
    assert receipt is not None and receipt.within_limit and receipt.restored == promoted


def test_a_rejected_candidate_never_serves_anyone(journal: Journal, work: Bench) -> None:
    work.accepted = False
    assert run(journal, work, frozen(100, work.original.digest())).ending is Ending.QUARANTINE
    assert not work.rollouts and not work.releaser.all(Release)


def test_an_overtaken_candidate_is_not_even_loaded(journal: Journal, work: Bench) -> None:
    assert run(journal, work, frozen(100, B)).ending is Ending.RETAIN
    assert not work.rollouts and not work.releaser.all(Release)


def test_a_stop_withdraws_a_rollout_in_progress(journal: Journal, work: Bench) -> None:
    work.while_serving = lambda: journal.set_control("helpdesk", Control.STOPPED, "yousef", "test")
    cycle = run(journal, work, frozen(100, work.original.digest()))
    assert cycle.ending is Ending.PAUSE and work.parent() == work.original.digest()
    assert work.releaser.all(Release)[-1].reason == "an emergency stop"


def test_a_crash_during_a_rollout_withdraws_the_candidate(journal: Journal, work: Bench) -> None:
    def crash() -> None:
        raise Crash

    work.while_serving = crash
    with pytest.raises(Crash):
        run(journal, work, frozen(100, work.original.digest()))
    cycle = run(journal, work, frozen(100, work.original.digest()))
    assert cycle.ending is Ending.ROLLBACK and len(work.rollouts) == 1
    assert work.parent() == work.original.digest()


def test_a_crash_right_after_the_promotion_promotes_once(journal: Journal, work: Bench) -> None:
    usual = work.release

    def crash(*about: Any) -> Released:
        usual(*about)
        raise Crash

    work.release = crash  # type: ignore[method-assign]
    with pytest.raises(Crash):
        run(journal, work, frozen(100, work.original.digest()))
    work.release = usual  # type: ignore[method-assign]
    assert (
        run(journal, work, frozen(100, work.original.digest())).ending is Ending.PROMOTE
        and len(work.rollouts) == 1
    )


def test_an_objection_prevents_a_rollout_from_starting(work: Bench) -> None:
    tested = work.test("k", B, "sealed-1", Always())
    new = bundle(tested.evaluation_id)
    rollout = Rollout(
        work.releaser,
        (work.original, Engine()),
        (new, Engine()),
        AUTOMATIC,
        ROLLOUT,
        lambda _: None,
        objection=lambda: "no",
    )
    with pytest.raises(AutoNodeError, match="objection"):
        rollout.start(None)
    assert not work.releaser.all(Release)


@pytest.mark.parametrize("state", [Control.STOPPED, Control.SUSPENDED])
def test_a_step_under_way_starts_no_more_jobs_after_a_stop(
    journal: Journal, state: Control
) -> None:
    started = []

    class Long(Fake):
        def select(
            self, key: str, data: Curated, maximum_compute: float, permit: Permit
        ) -> Selected:
            for number in range(5):
                permit.require()
                started.append(number)
                if number == 1 and journal.control("helpdesk") is Control.RUNNING and once:
                    once.clear()
                    journal.set_control("helpdesk", state, "yousef", "enough")
                    assert permit.ended() == (state is Control.STOPPED)
            return super().select(key, data, maximum_compute, permit)

    once = [True]
    held = run(journal, Long())
    assert started == [0, 1]
    assert held.ending is (Ending.PAUSE if state is Control.STOPPED else None)
    if state is Control.SUSPENDED:
        for _ in range(4):  # being interrupted is not failing
            journal.set_control("helpdesk", Control.RUNNING, "yousef", "go on")
            once.append(True)
            assert run(journal, Long()).ending is None
        journal.set_control("helpdesk", Control.RUNNING, "yousef", "go on")
        assert run(journal, Long()).ending is Ending.PROMOTE


def test_only_a_switch_that_exists_stops_work() -> None:
    Always().require()
    assert not Always().ended() and Stopped("x").code == "stopped"
