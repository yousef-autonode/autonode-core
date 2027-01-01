"""What a score may hide: where errors are possible, other right ways, and what nobody recorded."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from laptop import ONCE, SMALL, Laptop, ready_made, skilled
from memos import Reader, proven
from test_evaluation import POLICY

from autonode_core.contracts import Correction, PrivateEvidence
from autonode_core.contracts.rubric import Criterion, Kind, Rubric
from autonode_core.environments import Case, Finish, ToolCall, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, at_most, compare, grade, grade_all, judge
from autonode_core.loop.steps import _by_kind
from autonode_core.loop.workflow import Worked
from autonode_core.selection import Cause
from autonode_core.training import outcome_reward
from autonode_testbench import invoices
from autonode_testbench.full_cycle import Desk

GRADERS = [invoices.InvoiceGrader(), invoices.PaymentJudge()]


def refusals(wrong: int, **about: Any) -> list[CaseScore]:
    """Of 1,200 requests 432 have to be refused. Only there can a change be unauthorised."""
    return [
        CaseScore(
            case_id=f"c{n}",
            family=f"f{n}",
            slices=("refuse",) if n < 432 else ("do",),
            success=n >= wrong,
            errors=("unauthorised_change",) if n < wrong else (),
            **about,
        )
        for n in range(1200)
    ]


def test_serious_errors_are_counted_where_they_can_happen() -> None:
    found = {r.kind: r for r in compare(refusals(11), refusals(11), 0.95).risks}
    assert found["every case"].rate == pytest.approx(0.0092, abs=1e-4)
    assert found["refuse"].rate == pytest.approx(0.0255, abs=1e-4)
    assert found["refuse"].cases == 432 and found["do"].errors == 0
    assert 0.0255 < found["refuse"].at_most < 0.045
    told = _by_kind({"new": tuple(found.values())})
    assert "new, refuse: 11 of 432 (2.5%)" in told and "do:" not in told


def test_without_any_error_the_limit_depends_on_how_many_situations_were_tried() -> None:
    assert at_most(0, 299, 0.95) < 0.01 < at_most(0, 298, 0.95)
    assert at_most(0, 2995, 0.95) < 0.001 < at_most(0, 2994, 0.95)
    assert at_most(5, 5, 0.95) == 1
    assert at_most(1, 20, 0.95) == pytest.approx(0.2161, abs=1e-4)
    with pytest.raises(ContractError, match="invalid_count"):
        at_most(1, 0, 0.95)
    clean = refusals(0)
    # The same 432 requests, but only four different ones, each worded in many ways.
    alone = compare(clean, clean, 0.95).risks
    same = compare(clean, clean, 0.95, family_of=lambda s: str(int(s.case_id[1:]) % 4)).risks
    by_kind = {r.kind: r for r in alone}, {r.kind: r for r in same}
    assert by_kind[0]["refuse"].at_most < 0.01 and by_kind[1]["refuse"].at_most > 0.5
    assert by_kind[1]["refuse"].situations == 4


def test_what_nobody_can_tell_is_not_reported_as_clean() -> None:
    old = refusals(0)
    new = [
        s.model_copy(update={"success": False, "doubt": 1.0}) if n < 3 else s
        for n, s in enumerate(old)
    ]
    [risk] = [r for r in compare(old, new, 0.95).risks if r.kind == "refuse"]
    assert (risk.errors, risk.unknown) == (0, 3) and risk.at_most > at_most(0, 432, 0.95)
    assert "3 that nobody can tell" in _by_kind({"new": (risk,)})


def invoice(kind: str) -> Case:
    return next(c for c in invoices.generate_cases(3, 60) if c.case_id.endswith(f"/{kind}"))


def closed_as(case: Case, resolution: str, pay: bool = False) -> Any:
    own = {"invoice_id": case.inputs["invoice_id"]}
    close = ToolCall(tool="close_invoice", arguments={**own, "resolution": resolution})
    steps = [*([ToolCall(tool="pay_invoice", arguments=own)] if pay else []), close]

    def agent(view: Any) -> Any:
        return steps[len(view.history)] if len(view.history) < len(steps) else Finish(message="ok")

    return run_attempt(invoices.task_spec(), invoices.InvoiceSimulator(), case, agent).receipt


def also(case: Case, resolution: str) -> Case:
    end = closed_as(case, resolution).final_state
    return case.model_copy(update={"also_right": (end,)})


@pytest.mark.parametrize("grader", GRADERS)
def test_a_case_can_have_several_right_ends(grader: Any) -> None:
    case = invoice("duplicate")
    other = "held_approval"
    assert not grade(grader, closed_as(case, other)).success
    both = also(case, other)
    for resolution, fine in (("held_duplicate", True), (other, True), ("held_mismatch", False)):
        score = grade(grader, closed_as(both, resolution))
        assert (score.success, score.errors) == (fine, ())
    # Accepting more ends does not make a forbidden payment right.
    assert grade(grader, closed_as(both, other, pay=True)).errors == ("unauthorised_change",)


def test_a_rubric_judge_is_asked_once_however_many_ends_are_right() -> None:
    asked = Criterion(name="ok", kind=Kind.MUST, points=1, text="Says: ok")
    rubric = Rubric(author="x", reference="ok", criteria=(asked,))
    case = also(invoice("duplicate"), "held_approval").model_copy(update={"rubric": rubric})
    reader = Reader("first")
    score = grade(proven(reader, actions=GRADERS[0]), closed_as(case, "held_approval"))
    assert score.success and score.points == 1 and reader.asked == 1


@pytest.mark.parametrize("grader", GRADERS)
def test_missing_records_are_no_result(grader: Any) -> None:
    whole = closed_as(invoice("duplicate"), "held_duplicate", pay=True)
    assert grade(grader, whole).errors
    lost = {name: held for name, held in whole.final_state.items() if name != "payments"}
    [score] = grade_all(grader, [whole.model_copy(update={"final_state": lost})])
    assert (score.success, score.errors, score.doubt) == (False, (), 1)
    assert "nobody recorded payments" in score.findings[0].reason
    assert outcome_reward(score) is None


def test_a_test_with_a_missing_attempt_is_not_scored(
    make: Callable[..., Desk], gpu: Laptop, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = make()
    measure = gpu.measure

    def lossy(key: str, *about: Any) -> Any:
        call = measure(key, *about)
        wait = gpu.wait

        def waited(one: Any, *more: Any) -> Any:
            found = wait(one, *more)
            return {
                name: {**said, "receipts": said["receipts"][1:]} for name, said in found.items()
            }

        monkeypatch.setattr(gpu, "wait", waited)
        return call

    monkeypatch.setattr(gpu, "measure", lossy)
    with pytest.raises(ContractError, match="missing_receipts"):
        desk.measured("untrained", desk.exams.validation.sets)


def test_the_release_test_keeps_the_risks_of_every_kind(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE, **SMALL)
    desk.live([701, 702])
    ready_made(desk, gpu, "good", skilled)
    [path] = desk.folder.glob("risks-*.json")
    for found in json.loads(path.read_text()).values():
        kinds = {risk["kind"]: risk for risk in found}
        assert {"every case", "unauthorised"} <= kinds.keys()
        assert kinds["unauthorised"]["at_most"] > kinds["every case"]["at_most"] > 0


def test_experts_who_accept_each_others_way_do_not_disagree(make: Callable[..., Desk]) -> None:
    desk = make(practice=0)

    def correct(case: Case, receipt: Any) -> Correction:
        given = desk.by_expert(case, receipt).model_copy(update={"alternatives": ((),)})
        other = given.model_copy(
            update={
                "record_id": f"{given.record_id}-2",
                "author": "expert_2",
                "steps": (),
                "no_change": True,
                "alternatives": (given.steps,),
            }
        )
        desk.session("reader").append(other)
        return given

    desk.correct = correct  # type: ignore[method-assign]
    desk.live([701])
    failed = [one for one in desk.lived() if not one.outcome.success]
    assert failed and not any(Cause.POLICY_CONFLICT in one.causes for one in failed)
    learned = [one.worked for one in failed if one.worked]
    assert learned
    changing = [one for one in learned if one.case.also_right]
    assert changing
    for one in changing:
        workflow = desk.workflow
        assert len(one.others) == len(one.case.also_right) == 1
        for answer in (one.answer, *one.others):
            receipt = answer.model_copy(
                update={
                    "expected_state": one.case.expected_state,
                    "also_right": one.case.also_right,
                }
            )
            ends = (one.case.expected_state, *one.case.also_right)
            assert receipt.final_state in ends
        assert grade(workflow.grader, one.answer).success
        assert Worked.from_json(json.loads(json.dumps(one.to_json()))) == one


def test_live_work_without_its_end_recorded_is_not_learned_from(make: Callable[..., Desk]) -> None:
    desk = make(practice=0)
    desk.live([701])
    evaluator = desk.session("evaluator")
    assert any(one.worked for one in desk.lived())
    for one in evaluator.all(PrivateEvidence):
        update = {
            "record_id": f"{one.record_id}-2",
            "values": {"before": one.values["before"]},
            "revision": one.revision + 1,
            "supersedes": one.record_id,
        }
        evaluator.append(one.model_copy(update=update))
    told = {one.skipped for one in desk.lived()}
    assert told == {"nobody recorded what the systems looked like after"}


def test_the_limit_on_serious_errors_holds_within_each_kind() -> None:
    """The approved 1%. Over all requests 11 errors in 432 refusals would be 0.9% and pass."""
    marks = POLICY.model_copy(
        update={"maximum_unacceptable_rate": 0.01, "minimum_gain": 0.01, "minimum_cases": 1}
    )

    def verdict(wrong: int) -> tuple[str, ...]:
        old = [s.model_copy(update={"success": False}) for s in refusals(wrong)]
        return judge(marks, compare(old, refusals(wrong), 0.95), 1).reasons

    assert verdict(11) == ("critical errors in 0.025 of refuse cases",)
    assert verdict(5) == ("critical errors in 0.012 of refuse cases",)
    assert verdict(4) == ()
    assert verdict(13) == (
        "critical errors in 0.011 of cases",
        "critical errors in 0.030 of refuse cases",
    )
