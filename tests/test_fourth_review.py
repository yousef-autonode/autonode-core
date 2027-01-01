"""What the review that was sent on 2026-12-31 found, each as a test that failed before."""

import dataclasses
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from laptop import (
    BASE,
    DRILL,
    MADE_UP,
    ONCE,
    SIZES,
    SMALL,
    Laptop,
    careless_everywhere,
    made,
    ready_made,
    skilled,
    untrained,
)
from memos import Reader, proven, rubric

from autonode_core.continual import Always, Ending
from autonode_core.contracts import Release
from autonode_core.contracts.base import digest_of
from autonode_core.environments import Case
from autonode_core.loop import UNTRAINED, Notice, Service, Steps
from autonode_core.loop.evidence import INCOMPLETE
from autonode_core.policy import AccessPolicy
from autonode_testbench.full_cycle import Desk, plan
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.workplace import write_validation

NEW_BASE = BASE.model_copy(update={"files": {**BASE.files, "other.json": digest_of("another")}})


def again(
    desk: Desk, gpu: Laptop, policy: AccessPolicy, exams: Path, base: Any, software: str
) -> Desk:
    """Start the same deployment again, with another base model or other software."""
    desk.close()
    return Desk(
        desk.folder,
        gpu,
        policy,
        DRILL,
        base,
        {"vllm": software},
        plan(ONCE, **{**SIZES, "practice": 40, "qualify": 30}),
        exams,
        per_period=40,
        while_releasing=60,
    )


@pytest.mark.parametrize("change", ["base", "software"])
def test_a_deployment_survives_another_base_model_or_other_software(
    make: Callable[..., Desk], gpu: Laptop, policy: AccessPolicy, exams: Path, change: str
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    promoted, original = desk.in_use(), desk.original
    releases = desk.session("releaser").all(Release)
    base, software = (NEW_BASE, "0.35.0") if change == "base" else (BASE, "0.36.0")
    desk = again(desk, gpu, policy, exams, base, software)
    assert (desk.in_use(), desk.original) == (promoted, original)
    assert desk.released() == {"good"} and desk.model_in(promoted) == "good"
    assert desk.session("releaser").all(Release) == releases
    # It still answers, and a serious error still brings the first model back.
    desk.live([703])
    assert desk.router.served_by("task-R703-0") == (promoted,)
    desk.engine_of(promoted).agent = careless_everywhere  # type: ignore[attr-defined]
    desk.live([704])
    assert desk.watch() and desk.in_use() == original
    assert desk.model_in(original) == UNTRAINED

    if change == "base":
        assert desk.base_name not in (UNTRAINED, "good")
        gpu.agents[desk.base_name] = untrained
        gpu.taught.clear()
        steps = Steps(desk)
        data = steps.curate("curate", desk.freeze("a new base"))
        found = steps.select("select", data, steps.maximum_compute, Always())
        assert found.candidate is not None
        # What was learned so far is taught to the new base, and to no other.
        starts = {start for *_, start in gpu.taught}
        assert desk.base_name in starts and UNTRAINED not in starts
        assert NEW_BASE.digest() in {job.base for _, job, *_ in gpu.taught}


def test_a_loss_in_unfamiliar_wording_is_not_hidden_by_the_standard_requests(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    familiar, reworded = desk.exams.validation.sets.values()
    unknown = {case.inputs["message"] for case in reworded[:40]}
    assert not unknown & {case.inputs["message"] for case in familiar}

    def narrow(view: Any) -> Any:
        return (untrained if view.inputs["message"] in unknown else skilled)(view)

    gpu.agents["narrow"] = narrow
    desk.know("narrow", made("narrow"))
    kept = Steps(desk)._kept("narrow")
    assert kept == {"good (standard)": True, "good (reworded)": False}


def words_only(desk: Desk) -> Callable[..., Any]:
    given = desk.correct

    def correct(case: Case, receipt: Any) -> Any:
        right = given(case, receipt)
        assert right is not None
        return right.model_copy(update={"steps": (), "message": "The number has to be updated."})

    return correct


def test_words_without_steps_become_no_example_and_no_test(
    make: Callable[..., Desk], gpu: Laptop, tmp_path: Path
) -> None:
    folder = tmp_path / "none"
    write_validation("helpdesk", folder, 60)
    marks = DRILL.model_copy(update={"minimum_cases": 5})
    desk = make(exams=folder, acceptance=marks, reserved_share=0.6, minimum_groups=2, practice=0)
    desk._traffic = desk._traffic.__class__(
        desk._traffic.family, lambda seed, count: generate_cases(seed, count, MADE_UP)
    )
    desk.correct = words_only(desk)  # type: ignore[assignment]
    desk.live([701])
    failed = [one for one in desk.lived() if not one.outcome.success]
    assert failed and all(one.worked is None and one.awaits for one in failed)
    assert desk.make_exam() is None
    service = Service(desk)
    service.tick()
    [notice] = [one for one in service.notices() if one.about == "unclear_corrections"]
    assert failed[0].task.record_id in notice.text and notice.needs_a_person


def test_an_expert_can_confirm_that_nothing_should_change(make: Callable[..., Desk]) -> None:
    desk = make(practice=0)
    given = words_only(desk)
    desk.correct = lambda case, receipt: given(case, receipt).model_copy(  # type: ignore[method-assign]
        update={"no_change": True}
    )
    desk.live([701])
    failed = [one for one in desk.lived() if not one.outcome.success]
    assert failed and all(one.worked is not None for one in failed)
    for one in failed:
        assert one.worked and one.worked.case.expected_state == one.worked.case.initial_state


@pytest.mark.parametrize("trouble", ["fails", "hangs"])
def test_a_message_that_does_not_arrive_delays_no_withdrawal(
    make: Callable[..., Desk], gpu: Laptop, trouble: str
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    promoted, working, arrived = desk.in_use(), threading.Event(), []
    in_use_when_told = []

    def tell(notice: Notice) -> None:
        in_use_when_told.append(desk.in_use())
        if not working.is_set():
            if trouble == "fails":
                raise ConnectionError("the mail server is down")
            working.wait(60)
        arrived.append(notice)

    service = Service(desk, tell=tell)
    service.patience = 0.2
    desk.engine_of(promoted).agent = careless_everywhere  # type: ignore[attr-defined]
    desk.live([703])
    service.watch()
    assert desk.in_use() == desk.original and not arrived
    assert set(in_use_when_told) == {desk.original}, "first the withdrawal, then the message"
    service.watch()  # does not get stuck behind the message
    # Once messages work again, each arrives once.
    working.set()
    service.patience = 30
    for _ in range(100):
        service.watch()
        if len(arrived) == len(service.notices()):
            break
        time.sleep(0.05)
    assert arrived == service.notices()
    assert [one.about for one in arrived] == ["serious_errors", "in_use"]
    assert "by the model in use" in arrived[0].text


def test_a_rubric_does_not_stand_in_for_the_steps_of_work_that_changes_systems(
    make: Callable[..., Desk], policy: AccessPolicy
) -> None:
    """The systems are compared with what the steps lead to, so no steps would mean no change."""
    grants = {**policy.grants, "correction.rubric": policy.grants["correction.steps"]}
    desk = make(practice=0, access=policy.model_copy(update={"grants": grants}))
    given = words_only(desk)
    desk.correct = lambda case, receipt: given(case, receipt).model_copy(  # type: ignore[method-assign]
        update={"rubric": rubric(20)}
    )
    desk.live([701])
    marked = [
        proven(Reader(name), actions=check)
        for name, check in (("first", HELPDESK.grader()), ("second", HELPDESK.reward()))
    ]
    desk.workflow = dataclasses.replace(desk.workflow, grader=marked[0], reward=marked[1])
    failed = [one for one in desk.lived() if not one.outcome.success]
    assert failed and all(one.worked is None and one.awaits for one in failed)
    assert {one.skipped for one in failed} == {INCOMPLETE}
