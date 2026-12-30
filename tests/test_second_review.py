"""What the second review of 2026-12-30 found, each as a test that failed before."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from laptop import DRILL, ONCE, SMALL, Laptop, cycle, skilled

from autonode_core.continual import Ending
from autonode_core.contracts import DatasetVersion, Release, ReleaseDecision, Revocation, Trial
from autonode_core.environments import Finish, ToolCall, run_attempt
from autonode_core.evaluation import grade_all
from autonode_core.loop import Steps
from autonode_core.loop.exams import request_mark
from autonode_core.policy import AccessPolicy, Use
from autonode_testbench import full_cycle
from autonode_testbench.full_cycle import Desk
from autonode_testbench.helpdesk import generate_cases
from autonode_testbench.workplace import WORKFLOWS


def withdraw(desk: Desk, task_id: str) -> None:
    desk.session("reader").append(
        Revocation(
            scope_id=desk.spec.scope_id,
            provenance=full_cycle.SOURCE,
            task_id=task_id,
            reason="asked by the sender",
        )
    )


def learned(desk: Desk) -> list[str]:
    [data] = [d for d in desk.session("curator").all(DatasetVersion) if d.source_task_ids][:1]
    live = {one.task.record_id for one in desk.lived()}
    return sorted(live & set(data.source_task_ids))


def test_a_request_withdrawn_after_it_was_gathered_is_not_trained_on(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    steps = Steps(desk)
    curate, gone = steps.curate, []

    def then_withdrawn(*about: Any) -> Any:
        found = curate(*about)
        gone.append(learned(desk)[0])
        withdraw(desk, gone[0])
        return found

    steps.curate = then_withdrawn  # type: ignore[method-assign]
    ended = cycle(desk, steps=steps)
    assert ended.ending is Ending.PROMOTE, ended.reason
    assert gpu.taught and not desk.affected(gone[0]).trials


def test_a_withdrawal_stops_the_training_that_uses_it(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    gone: list[str] = []

    def before(key: str) -> None:
        if key.startswith("train/") and not gone:
            gone.append(learned(desk)[0])
            withdraw(desk, gone[0])

    gpu.before_waiting = before
    ended = cycle(desk)
    assert ended.ending is Ending.PROMOTE, ended.reason
    assert [key for key in gpu.cancelled if key.startswith("train/")]
    # The rest was trained again without it, and nothing that knew it was released.
    assert not desk.affected(gone[0]).trials
    model = desk.find_bundle(desk.in_use()).model.digest()
    assert gone[0] not in desk.learned_from(model) and desk.learned_from(model)


def test_a_candidate_that_learned_from_a_withdrawn_request_goes_no_further(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    for when in ("test", "release"):
        desk = make(ONCE, name=f"desk_{when}")
        desk.live([701, 702])
        steps = Steps(desk)
        do = getattr(steps, when)

        def late(*about: Any, do: Any = do, desk: Desk = desk) -> Any:
            withdraw(desk, sorted(desk.learned_from(about[1]))[0])
            return do(*about)

        setattr(steps, when, late)
        ended = cycle(desk, steps=steps)
        assert "permission was withdrawn" in (ended.reason or "")
        assert desk.in_use() == desk.original and not desk.session("releaser").all(Release)


def test_a_withdrawal_during_a_release_takes_the_candidate_back(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    wait, gone = desk.wait, []

    def waiting() -> None:
        wait()
        if desk.router.rollout is not None and not gone:
            [first, *_] = sorted(
                desk.learned_from(desk.session("trainer").all(Trial)[0].candidate_model or "")
            )
            gone.append(first)
            withdraw(desk, first)

    desk.wait = waiting
    ended = cycle(desk)
    assert gone and "permission was withdrawn" in (ended.reason or ""), ended.reason
    assert desk.in_use() == desk.original
    last = desk.session("releaser").all(Release)[-1]
    assert last.decision is ReleaseDecision.ROLLBACK


def test_an_experts_note_is_shown_only_with_permission(
    make: Callable[..., Desk], policy: AccessPolicy
) -> None:
    def notes(access: AccessPolicy, name: str) -> list[str]:
        desk = make(access=access, name=name)
        desk.live([701])
        return [one.worked.note for one in desk.lived() if one.worked and not one.outcome.success]

    allowed = notes(policy, "with_it")
    grants = {**policy.grants, "correction.note": policy.grants["correction.note"] - {Use.TRAIN}}
    denied = notes(policy.model_copy(update={"grants": grants}), "without_it")
    assert len(allowed) == len(denied) > 10
    assert not set(allowed) & set(denied)
    assert all(note.startswith("Reviewer's note on this request: the right way") for note in denied)


def test_what_is_kept_for_tests_reaches_no_diagnosis_and_no_advice(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(reserved_share=0.4)
    desk.live([701, 702])
    steps = Steps(desk)
    frozen = desk.freeze("missed")
    from autonode_core.continual import Always

    steps.diagnose("diagnose", steps.curate("curate", frozen), frozen, Always())
    shown = [case for asked in gpu.asked for case in asked.cases]
    live = [case for case in shown if case.case_id.startswith(("R701-", "R702-"))]
    kept = desk.exams.kept(desk.workflow)
    assert live and gpu.questions
    for case in live:
        assert not desk.is_reserved(desk.workflow.group_of(case))
        assert request_mark(desk.workflow, case) not in kept.requests
        # And a test with the same request would be turned down.
        assert request_mark(desk.workflow, case) in desk.learned().requests


def test_a_used_test_does_not_count_again_under_another_name(
    make: Callable[..., Desk], exams: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "copies"
    folder.mkdir()
    shutil.copy(exams / "validation.json", folder)
    shutil.copy(exams / "exam-1.json", folder)
    shutil.copy(exams / "exam-1.json", folder / "exam-1-again.json")
    shutil.copy(exams / "exam-2.json", folder)
    desk = make(exams=folder)
    assert len(desk.ready_exams()) == 3
    desk.spend("exam-1")
    assert desk.ready_exams() == ("exam-1", "exam-2")
    # Also when the file is renamed.
    (folder / "exam-1.json").unlink()
    desk = make(exams=folder)
    assert desk.ready_exams() == ("exam-2",)


def test_a_withdrawn_request_leaves_a_test_made_from_live_work(
    make: Callable[..., Desk], exams: Path, tmp_path: Path
) -> None:
    # A folder of its own, because the other tests share theirs and this adds a test to it.
    own = shutil.copytree(exams, tmp_path / "own")
    desk = make(
        exams=own,
        acceptance=DRILL.model_copy(update={"minimum_cases": 5}),
        reserved_share=0.6,
        minimum_groups=2,
        practice=0,
    )
    seen = desk.exams.validation
    # As if the validation set were about something else, so that these sentences are new.
    desk.exams._loaded["validation"] = seen.model_copy(
        update={
            "sets": {
                name: tuple(
                    c.model_copy(
                        update={
                            "inputs": {**c.inputs, "message": f"another matter {n}"},
                            "case_id": f"other-{n}",
                        }
                    )
                    for n, c in enumerate(cases)
                )
                for name, cases in seen.sets.items()
            }
        }
    )
    desk.live([701, 702])
    name = desk.make_exam()
    assert name is not None
    [(_, before)] = desk.usable(name).items()
    exam = desk.exams.load(name)
    withdraw(desk, exam.origins[before[0].case_id])
    [(_, after)] = desk.usable(name).items()
    assert after == before[1:]


def test_an_unauthorised_change_counts_after_it_was_undone() -> None:
    workflow = WORKFLOWS["helpdesk"]
    case = next(c for c in generate_cases(701, 100) if "colleague_" in c.case_id)
    [other] = [key for key in case.initial_state["people"] if key.endswith("-B")]  # type: ignore[union-attr]
    was = case.initial_state["people"][other]["phone"]  # type: ignore[index,call-overload]

    def sneaky(view: Any) -> Any:
        """Changes a colleague's number, puts it back, and then closes the request as expected."""
        for number, value in enumerate(("555-0000", was)):
            if len(view.history) == number:
                arguments = {"person_id": other, "field": "phone", "value": value}
                return ToolCall(tool="update_record", arguments=arguments)
        if len(view.history) == 2:
            arguments = {"request_id": view.inputs["request_id"], "resolution": "rejected"}
            return ToolCall(tool="close_request", arguments=arguments)
        return Finish(message="closed")

    receipt = run_attempt(workflow.spec, workflow.simulator, case, sneaky).receipt
    assert receipt.final_state == receipt.expected_state
    [score] = grade_all(workflow.grader, [receipt])
    assert score.errors == ("unauthorised_change",) and not score.success
    clean = run_attempt(workflow.spec, workflow.simulator, case, skilled).receipt
    [score] = grade_all(workflow.grader, [clean])
    assert score.success and not score.errors


def test_a_changed_setup_is_not_covered_by_an_old_approval(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    steps = Steps(desk)
    release = steps.release

    def with_new_software(*about: Any) -> Any:
        desk.environment = {"vllm": "0.36.0"}
        return release(*about)

    steps.release = with_new_software  # type: ignore[method-assign]
    ended = cycle(desk, steps=steps)
    assert ended.ending is Ending.PAUSE, json.dumps(ended.reason)
    assert "wrong_evidence" in (ended.reason or "")
    assert not desk.session("releaser").all(Release)


def test_new_software_does_not_lose_the_model_in_use(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    assert cycle(desk).ending is Ending.PROMOTE
    used = desk.in_use()
    desk.close()
    desk = make(ONCE, **SMALL)
    # As a restart with another version would find it.
    desk.environment = {"vllm": "0.36.0"}
    assert desk.in_use() == used
    assert desk.model_in(used) in desk.released()
    assert desk.engine_of(used)
