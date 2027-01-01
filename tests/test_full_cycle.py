"""The whole loop from end to end, at a simulated customer. Only the models are stand-ins:
jobs/full_cycle.py uses real ones with the same code."""

import dataclasses
import functools
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from laptop import (
    APPROVED,
    NOT_HERE,
    ONCE,
    Death,
    Laptop,
    careless_everywhere,
    cycle,
    made,
    ready_made,
    skilled,
    untrained,
)

from autonode_core.cli import main
from autonode_core.continual import Always, Control, Ending
from autonode_core.contracts import (
    Correction,
    Evaluation,
    Method,
    Outcome,
    Release,
    Selection,
    Trial,
)
from autonode_core.environments import Case
from autonode_core.errors import PolicyViolation
from autonode_core.loop import (
    Service,
    Steps,
)
from autonode_core.loop import steps as loop_steps
from autonode_testbench.full_cycle import Desk, ReadyMade
from autonode_testbench.workplace import WORKFLOWS


def test_work_begun_before_a_crash_is_not_done_twice(make: Callable[..., Desk]) -> None:
    desk = make()
    desk.live([701])
    before = desk.session("reader").all(Outcome)
    desk.live([701, 702])
    assert len(desk.session("reader").all(Outcome)) == 2 * len(before)


def test_a_cycle_promotes_then_finds_nothing_to_do(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make()
    assert not desk.look().triggers
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    first = cycle(desk, trigger.reason)
    assert first.ending is Ending.PROMOTE, first.reason
    promoted = desk.in_use()
    assert promoted != desk.original

    # Every method was tried in full, on the same requests.
    trials = desk.session("trainer").all(Trial)
    assert {t.method for t in trials} == set(Method) - {Method.BASELINE}
    decision = json.loads(next(desk.folder.glob("decision-*.json")).read_text())
    assert set(decision["excluded"]) == NOT_HERE
    assert Counter(t["effort"] for t in decision["trials"]) == {0.3: 10, 1: 10}
    [selection] = desk.session("trainer").all(Selection)
    assert selection.candidate_model in {t.candidate_model for t in trials}
    # The trainer must not see how the sealed test went.
    assert not desk.session("trainer").all(Evaluation)
    # Before it handled anything, it answered copies of live requests.
    shadow = json.loads(next(desk.folder.glob("shadow-*.json")).read_text())
    assert shadow["compared"] >= 30 and not shadow["obstacles"]
    # It was promoted for solving more of the live work.
    assert "the model in use" in (first.reason or "")

    desk.live([703, 704])
    assert not desk.look().triggers
    second = cycle(desk, "a planned check")
    assert (second.ending, desk.in_use()) == (Ending.RETAIN, promoted), second.reason
    assert max(gpu.jobs.values()) == 1


@pytest.mark.parametrize("moment", ["train/", "measure/helpdesk/cycle", "attempt/teacher", "exam"])
def test_a_crash_anywhere_starts_no_job_twice(
    make: Callable[..., Desk], gpu: Laptop, moment: str
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    frozen = desk.freeze("missed")

    def die(key: str) -> None:
        if key.startswith(moment) or (moment == "exam" and "/untrained/reworded/" in key):
            raise Death

    gpu.before_waiting = die
    with pytest.raises(Death):
        desk.run(frozen, Steps(desk), Steps(desk).maximum_compute)
    desk.close()

    gpu.before_waiting = lambda key: None
    again = make(ONCE)
    unfinished = again.journal.unfinished("helpdesk")
    assert unfinished is not None and unfinished.frozen == frozen
    ended = again.run(unfinished.frozen, Steps(again), Steps(again).maximum_compute)
    assert ended.ending is Ending.PROMOTE, ended.reason
    assert max(gpu.jobs.values()) == 1
    assert sum(r.decision == "promote" for r in again.session("releaser").all(Release)) == 1


def test_a_model_that_fails_in_use_is_withdrawn_and_a_stop_ends_it(
    make: Callable[..., Desk], gpu: Laptop, tmp_path: Path
) -> None:
    desk = make(name="helpdesk_drill")
    desk.live([701, 702])
    poor = made("careless")
    desk.know("careless", poor)
    ended = cycle(desk, "a drill", ReadyMade(desk, poor.digest()))
    assert ended.ending is Ending.ROLLBACK and "unauthorised_change" in (ended.reason or "")
    assert desk.in_use() == desk.original
    receipt = json.loads((tmp_path / "rollback.json").read_text())
    assert receipt["within_limit"] and receipt["restored"] == desk.original

    # Another test gives the same model another bundle, but not another chance.
    desk.live([703, 704])
    again = cycle(desk, "once more", ReadyMade(desk, poor.digest()))
    assert again.ending is Ending.PAUSE and "quarantined" in (again.reason or "")

    journal = str(tmp_path / "journal.sqlite")
    stop = ["--set", "stopped", "--by", "someone_else", "--reason", "enough"]
    assert main(["control", journal, "helpdesk_drill", *stop]) == 0
    desk.live([705, 706])
    before = dict(gpu.jobs)
    with pytest.raises(PolicyViolation, match="automation_off"):
        cycle(desk)
    assert gpu.jobs == before


def test_a_serious_error_long_after_the_promotion_brings_the_old_model_back(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    promoted = desk.in_use()
    service = Service(desk)
    service.watch()
    assert desk.in_use() == promoted and not service.notices()
    # It has been in use for a while, and no cycle is running.
    desk.engine_of(promoted).agent = lambda view: careless_everywhere(view)  # type: ignore[attr-defined]
    desk.live([705])
    service.watch()
    assert desk.in_use() == desk.original
    # One about the errors themselves, one about what was done.
    errors, told = service.notices()
    assert (errors.about, told.about) == ("serious_errors", "in_use")
    for notice in (errors, told):
        assert "unauthorised_change" in notice.text and notice.needs_a_person
    # From now on the old one answers, and nothing goes back any further.
    desk.live([706])
    assert desk.router.served_by("task-R706-0") == (desk.original,)
    service.watch()
    assert len(service.notices()) == 2


def test_a_model_that_solves_no_more_live_work_is_not_promoted(
    make: Callable[..., Desk], gpu: Laptop, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = make()
    desk.live([701, 702])
    # Which model gets which request follows from this id. By chance, about one split in fifty makes
    # a model that is no better look better, as the confidence asked for allows.
    same_id = functools.partial(Evaluation, record_id="one")
    monkeypatch.setattr(loop_steps, "Evaluation", same_id)

    def only_in_tests(view: Any) -> Any:
        live = int(view.inputs["request_id"][1:].split("-")[0]) > 5000
        return (untrained if live else skilled)(view)

    ended = ready_made(desk, gpu, "shows_off", only_in_tests)
    assert ended.ending is Ending.ROLLBACK and "no proven gain on live work" in ended.reason
    assert desk.in_use() == desk.original


def test_an_emergency_stop_ends_the_jobs_under_way(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make(ONCE)
    desk.live([701, 702])

    def stop(key: str) -> None:
        if key.startswith("train/") and not gpu.cancelled:
            desk.journal.set_control("helpdesk", Control.STOPPED, "yousef", "enough")

    gpu.before_waiting = stop
    ended = cycle(desk)
    started = sum(gpu.jobs.values())
    assert ended.ending is Ending.PAUSE and "stopped by yousef" in (ended.reason or "")
    assert len(gpu.cancelled) == 1 and gpu.cancelled[0].startswith("train/")
    assert sum(key.startswith("train/") for key in gpu.jobs) == 1
    assert sum(gpu.jobs.values()) == started


def test_without_permission_it_stops_before_the_release(make: Callable[..., Desk]) -> None:
    desk = make(ONCE, acceptance=APPROVED.model_copy(update={"minimum_cases": 60}))
    desk.live([701, 702])
    ended = cycle(desk)
    assert ended.ending is Ending.PAUSE and "automation_not_allowed" in (ended.reason or "")
    assert desk.in_use() == desk.original and not desk.session("releaser").all(Release)


def test_advice_that_is_enough_makes_training_unnecessary(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    gpu.repaired = skilled
    ended = cycle(desk)
    assert ended.ending is Ending.PAUSE and (ended.reason or "").startswith("repair")
    assert not [key for key in gpu.jobs if key.startswith("train/")]
    # The advice itself is there for a person to decide about.
    told = json.loads((desk.folder / "helpdesk-repair.json").read_text())
    assert told["best"]["name"] == "by_hand" and told["accepted"]
    # A stronger model was asked for advice only while something still failed.
    assert not gpu.questions


# What went wrong, and who can do something about it


def diagnosed(desk: Desk, **about: Any) -> Any:
    steps = Steps(desk)
    frozen = desk.freeze("missed")
    return steps.diagnose("diagnose", steps.curate("curate", frozen), frozen, Always())


def with_cause(cause: str) -> Callable[[Desk], None]:
    def change(desk: Desk) -> None:
        def correct(case: Case, receipt: Any) -> Correction:
            given = desk.by_expert(case, receipt)
            return given.model_copy(update={"cause": cause, "steps": (), "message": ""})

        desk.correct = correct

    return change


def broken_tool(desk: Desk) -> None:
    """The real system stopped doing what the simulator does."""

    class Real:
        revision, interactive = "real", True

        def call(self, state: Any, tool: str, arguments: Any) -> Any:
            found = WORKFLOWS["helpdesk"].simulator.call(state, tool, arguments)
            return {"gone": True} if tool == "look_up_record" else found

    inner = desk.workflow
    handle = desk.handle

    def changed(cases: Sequence[Case]) -> None:
        desk.workflow = dataclasses.replace(inner, simulator=Real())
        handle(cases)
        desk.workflow = inner

    desk.handle = changed  # type: ignore[method-assign]
    desk.correct = lambda case, receipt: None


def two_opinions(desk: Desk) -> None:
    def correct(case: Case, receipt: Any) -> Correction:
        given = desk.by_expert(case, receipt)
        # The second expert would have left the request alone and only closed it.
        other = given.model_copy(
            update={
                "record_id": f"{given.record_id}-2",
                "author": "expert_2",
                "steps": (),
                "no_change": True,
            }
        )
        desk.session("reader").append(other)
        return given

    desk.correct = correct


def wrong_label(desk: Desk) -> None:
    """The expert finds nothing wrong with what was done."""

    def correct(case: Case, receipt: Any) -> Correction:
        given = desk.by_expert(case, receipt)
        steps = tuple(
            given.steps[0].model_copy(
                update={"tool": s.action.tool, "arguments": s.action.arguments, "text": ""}
            )
            for s in receipt.steps
        )
        return given.model_copy(update={"steps": steps})

    desk.correct = correct


@pytest.mark.parametrize(
    ("change", "cause"),
    [
        (with_cause("missing_context"), "missing context"),
        (with_cause("policy_conflict"), "policy conflict"),
        (broken_tool, "tool failure"),
        (two_opinions, "policy conflict"),
        (wrong_label, "poor label"),
    ],
)
def test_a_fault_outside_the_model_is_found_and_not_trained_on(
    make: Callable[..., Desk], gpu: Laptop, change: Callable[[Desk], None], cause: str
) -> None:
    desk = make(practice=0)
    change(desk)
    desk.live([701, 702])
    found = diagnosed(desk)
    assert found.next_step == "fix_outside" and cause in found.reason, found.reason


def test_failures_without_a_correction_wait_for_an_expert(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.correct = lambda case, receipt: None
    desk.live([701, 702])
    found = diagnosed(desk)
    assert found.next_step == "investigate" and "wait for an expert" in found.reason


def test_work_after_the_cutoff_plays_no_part(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make()
    desk.live([701, 702])
    frozen = desk.freeze("missed")
    before = [one.task.record_id for one in desk.lived(frozen.cutoff)]
    desk.live([703, 704])
    assert [one.task.record_id for one in desk.lived(frozen.cutoff)] == before
    steps = Steps(desk)
    data = steps.curate("curate", frozen)
    steps.diagnose("diagnose", data, frozen, Always())
    asked = {case.case_id.split("-")[0] for one in gpu.asked for case in one.cases}
    assert asked <= {"R701", "R702", "R110"}  # R110 is the validation set
