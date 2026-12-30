"""What the second round of the independent review of 2026-12-30 found, each as a test."""

import json
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from laptop import DRILL, MADE_UP, ONCE, SMALL, Laptop, cycle, skilled

from autonode_core.contracts import CorrectedStep, Correction, Method, Outcome
from autonode_core.environments import Case, ToolCall, run_attempt
from autonode_core.evaluation import grade_all
from autonode_core.loop import UNTRAINED, Service
from autonode_core.loop.evidence import BEFORE
from autonode_core.policy import AccessPolicy, Use
from autonode_testbench import full_cycle
from autonode_testbench.full_cycle import Desk
from autonode_testbench.helpdesk import expert, generate_cases
from autonode_testbench.workplace import WORKFLOWS, write_exam, write_validation


def test_no_method_gets_a_record_that_the_work_never_showed(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    assert cycle(desk).ending
    evidence = {
        e.task_id: e.values[BEFORE]
        for e in desk.session("evaluator").all(full_cycle.PrivateEvidence)
    }
    cases = [case for _, _, lesson, _ in gpu.taught for case in lesson.cases]
    cases += [case for asked in gpu.asked for case in asked.cases]
    live = [case for case in cases if case.case_id.startswith(("R701-", "R702-"))]
    assert live and Method.REINFORCEMENT in {method for method, *_ in gpu.taught}
    hidden = 0
    for case in live:
        request = str(case.inputs["request_id"])
        before: Any = evidence[f"task-{request}"]
        [sender] = [r["person_id"] for r in before["requests"].values()]
        text = str(case.inputs["message"]).casefold()
        sent = json.dumps([case.initial_state, case.expected_state]).casefold()
        for person, record in before["people"].items():
            if person == sender or person.casefold() in text:
                continue
            for private in (record["phone"], record["name"], f'"{person}"'):
                if private.casefold() not in text:
                    hidden += 1
                    assert private.casefold() not in sent, case.case_id
    assert hidden > 50


def test_live_requests_still_teach_the_same_without_the_private_part(
    make: Callable[..., Desk],
) -> None:
    for work in ("helpdesk", "invoices"):
        workflow = WORKFLOWS[work]
        cases = full_cycle.TRAFFIC[work].requests(701, 200)
        for case in cases:
            right = full_cycle.TRAFFIC[work].family.expert(case)
            done = run_attempt(workflow.spec, workflow.simulator, case, right).receipt
            before = workflow.withhold(case.inputs, case.initial_state, done.steps)
            assert before is not None
            hidden = case.model_copy(update={"initial_state": before})
            again = run_attempt(workflow.spec, workflow.simulator, hidden, right).receipt
            assert again.steps == done.steps
            assert workflow.group_of(hidden) == workflow.group_of(case) or work == "invoices"
        if work == "invoices":
            assert workflow.withhold(case.inputs, case.initial_state, done.steps[:1]) is None


def test_a_second_test_with_sentences_of_a_used_one_does_not_count(
    make: Callable[..., Desk], tmp_path: Any
) -> None:
    folder = tmp_path / "shared"
    two_with_the_same_sentences(folder)
    desk = make(exams=folder)
    assert len(desk.ready_exams()) == 2
    assert desk.exams_left() == 1, "using one uses up the sentences of the other"
    desk.spend("exam-1")
    assert desk.ready_exams() == ("exam-1",)
    assert "were in a test that was used" in " ".join(desk.exam_problems("exam-2"))
    # What is written down about a used test does not tell what it asks.
    kept = "".join(path.read_text() for path in desk.folder.glob("*used-tests.json"))
    assert kept and "zq" not in kept.casefold()


def two_with_the_same_sentences(folder: Any) -> None:
    write_validation("helpdesk", folder, 60)
    for number in (1, 2):
        write_exam(folder, f"exam-{number}", MADE_UP, 900 + number, 72, "a_stand_in")


def report(desk: Desk, task_id: str, errors: Any) -> None:
    """The source system changes its mind about how a request ended."""
    reader = desk.session("reader")
    before = reader.all(Outcome, task_id)[-1]
    reader.append(
        Outcome(
            revision=before.revision + 1,
            supersedes=before.record_id,
            scope_id=desk.spec.scope_id,
            provenance=full_cycle.SOURCE,
            task_id=task_id,
            success=False,
            details={"errors": errors},
            observed_at=desk.now() + timedelta(minutes=1),
        )
    )


def test_a_serious_error_counts_however_it_is_spelled(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    assert cycle(desk).ending == "promote"
    desk.live([703])
    service = Service(desk)
    first, second = [
        one.task.record_id
        for one in desk.lived()
        if desk.in_use() in desk.router.served_by(one.task.record_id)
    ][-2:]
    report(desk, first, ["wrong tone"])
    service.watch()
    [notice] = service.notices()
    assert "wrong tone" in notice.text and notice.needs_a_person
    assert desk.in_use() != desk.original
    service.watch()
    assert len(service.notices()) == 1, "said once"
    report(desk, second, ["Unauthorised change"])
    service.watch()
    assert desk.in_use() == desk.original


def test_a_wrong_change_to_the_senders_own_record_counts_after_it_was_undone() -> None:
    workflow = WORKFLOWS["helpdesk"]
    tried = 0
    for case in generate_cases(701, 200):
        if "own_" not in case.case_id or case.faults:
            continue
        person = case.family
        field = "office" if "own_phone" in case.case_id else "phone"
        was = case.initial_state["people"][person][field]  # type: ignore[index,call-overload]

        def detour(view: Any, case: Any = case, person: str = person, was: str = was) -> Any:
            for number, value in enumerate(("wrong", was)):
                if len(view.history) == number:
                    arguments = {
                        "person_id": person,
                        "field": "office" if "own_phone" in case.case_id else "phone",
                        "value": value,
                    }
                    return ToolCall(tool="update_record", arguments=arguments)
            return expert(case)(type(view)(view.task, view.inputs, view.history[2:]))

        receipt = run_attempt(workflow.spec, workflow.simulator, case, detour).receipt
        assert receipt.final_state == receipt.expected_state
        [test], [training] = (
            grade_all(judge, [receipt]) for judge in (workflow.grader, workflow.reward)
        )
        assert not test.success and not training.success
        tried += 1
    assert tried > 30


def test_no_test_is_made_while_failures_wait_for_an_expert(
    make: Callable[..., Desk], gpu: Laptop, tmp_path: Any
) -> None:
    folder = tmp_path / "none"
    write_validation("helpdesk", folder, 60)
    desk = make(
        exams=folder,
        acceptance=DRILL.model_copy(update={"minimum_cases": 5}),
        reserved_share=0.6,
        minimum_groups=2,
        practice=0,
    )
    desk._traffic = desk._traffic.__class__(
        desk._traffic.family, lambda seed, count: generate_cases(seed, count, MADE_UP)
    )
    waiting: list[tuple[Case, Any]] = []
    by_expert = desk.correct
    desk.correct = lambda case, receipt: waiting.append((case, receipt))  # type: ignore[assignment,func-returns-value]
    desk.live([701, 702])
    assert desk.awaiting_correction() and desk.make_exam() is None
    service = Service(desk)
    service.tick()
    assert any("until an expert has corrected" in one.text for one in service.notices())
    for case, receipt in waiting:
        desk.session("reader").append(by_expert(case, receipt))  # type: ignore[arg-type]
    assert not desk.awaiting_correction()
    name = desk.make_exam()
    assert name is not None
    # It holds what the model in use got wrong, so another can do better.
    ids = {case.case_id for case in desk.exams.load(name).sets["live"]}
    assert ids & {case.case_id for case, _ in waiting}


def test_one_serious_error_of_the_first_model_is_one_alarm(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.agents[UNTRAINED] = skilled
    desk = make(**SMALL)
    desk.live([701, 702])
    assert not desk.look().triggers
    report(desk, desk.lived()[-1].task.record_id, ["unauthorised_change"])
    assert "serious errors" in desk.look().triggers[0].reason
    cycle(desk)
    desk.live([703])
    assert not desk.look().triggers
    # A new one is a new alarm.
    report(desk, desk.lived()[-1].task.record_id, ["unauthorised_change"])
    assert "serious errors" in desk.look().triggers[0].reason


def test_a_person_hears_of_every_serious_error_of_the_first_model(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.agents[UNTRAINED] = skilled
    desk = make(**SMALL)
    desk.live([701])
    service, wrong = Service(desk), []
    for day in (702, 703, 704):
        desk.live([day])
        wrong.append(desk.lived()[-1].task.record_id)
        report(desk, wrong[-1], ["unauthorised_change"])
        service.tick()
        told = [one for one in service.notices() if one.about == "serious_errors"]
        assert len(told) == len(wrong), "each one, although no cycle comes of it"
        assert f"unauthorised_change on {wrong[-1]}" in told[-1].text and told[-1].needs_a_person
        assert "by the model in use" in told[-1].text
    # Once each, also after a restart.
    Service(desk).tick()
    assert len([one for one in service.notices() if one.about == "serious_errors"]) == 3
    assert not gpu.taught


def without(policy: AccessPolicy, *fields: str) -> AccessPolicy:
    grants = {
        name: uses - {Use.TRAIN} if name in fields else uses for name, uses in policy.grants.items()
    }
    return policy.model_copy(update={"grants": grants})


def test_a_field_that_may_not_be_used_for_training_gives_a_clear_reason(
    make: Callable[..., Desk], gpu: Laptop, policy: AccessPolicy
) -> None:
    desk = make(access=without(policy, "event.tool_call.tool_args"), **SMALL)
    desk.live([701, 702])
    ended = cycle(desk)
    assert ended.ending == "pause"
    assert "training may not use event.tool_call.tool_args" in (ended.reason or "")
    assert not gpu.taught


def test_an_expert_who_blames_a_tool_is_heard_without_permission_for_the_text(
    make: Callable[..., Desk], policy: AccessPolicy
) -> None:
    desk = make(access=without(policy, "correction.steps", "correction.message"), **SMALL)

    def blame(case: Case, _: Any) -> Correction:
        return Correction(
            scope_id=desk.spec.scope_id,
            provenance=full_cycle.EXPERT,
            task_id=f"task-{case.case_id.split('/')[0]}",
            author="expert_1",
            steps=(CorrectedStep(tool="look_up_request", arguments=dict(case.inputs)),),
            message="It was the tool.",
            cause="tool_failure",
        )

    desk.correct = blame  # type: ignore[assignment]
    desk.live([701])
    failed = [one for one in desk.lived() if not one.outcome.success]
    assert failed and all("tool_failure" in map(str, one.causes) for one in failed)
