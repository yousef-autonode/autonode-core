from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES

from autonode_core.cli import load_definition
from autonode_core.environments import Limits, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, compare, grade_all, judge, regrade
from autonode_core.evaluation.grading import save_receipts
from autonode_core.policy import AcceptancePolicy
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
    reward_hacking_agent,
    shallow_reward,
    task_spec,
)

POLICY = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.example.json")
GRADER = FinalStateGrader()


def receipts(agent: Any, seed: int = 9, count: int = 600) -> list[Any]:
    spec, simulator = task_spec(), HelpdeskSimulator()
    return [run_attempt(spec, simulator, c, agent).receipt for c in generate_cases(seed, count)]


def scores(
    both: int, fixed: int, lost: int, wrong: int, errors: int = 0
) -> tuple[list[CaseScore], list[CaseScore]]:
    outcomes = [(1, 1)] * both + [(0, 1)] * fixed + [(1, 0)] * lost + [(0, 0)] * wrong
    old, new = [], []
    for number, (before, after) in enumerate(outcomes):
        name = f"c{number}"
        failed = both + fixed <= number < both + fixed + errors
        old.append(CaseScore(case_id=name, family=name, success=bool(before)))
        new.append(
            CaseScore(
                case_id=name,
                family=name,
                success=bool(after),
                errors=("repeated_change",) if failed else (),
            )
        )
    return old, new


def test_a_score_is_reproduced_from_stored_receipts_alone(tmp_path: Path) -> None:
    made = receipts(hasty_agent, count=100)
    path = tmp_path / "receipts.jsonl"
    save_receipts(path, made)
    assert regrade(FinalStateGrader(), path) == grade_all(GRADER, made)


def test_a_reward_exploit_fails_the_release_test() -> None:
    honest, exploit = receipts(hasty_agent), receipts(reward_hacking_agent)
    reward = [sum(map(shallow_reward, r)) / len(r) for r in (honest, exploit)]
    assert reward[1] > reward[0], "the exploit must look better to the weak training reward"

    comparison = compare(grade_all(GRADER, honest), grade_all(GRADER, exploit), POLICY.confidence)
    assert comparison.gain < -0.5
    assert not judge(POLICY, comparison, latency_ms=1).accepted


def test_a_real_improvement_is_accepted() -> None:
    comparison = compare(
        grade_all(GRADER, receipts(hasty_agent)),
        grade_all(GRADER, receipts(careful_agent)),
        POLICY.confidence,
    )
    assert comparison.families < comparison.cases == 600
    verdict = judge(POLICY, comparison, latency_ms=1)
    assert verdict.accepted, verdict.reasons


def test_the_plans_worked_example_is_rejected_for_its_critical_error_only() -> None:
    comparison = compare(*scores(492, 49, 13, 46, errors=1), confidence=0.95)
    assert comparison.gain == pytest.approx(0.06)
    assert comparison.interval[0] == pytest.approx(0.0347, abs=0.004)
    assert judge(POLICY, comparison, 1).reasons == (
        "new critical error: repeated_change in 1 case(s)",
    )
    assert judge(POLICY, compare(*scores(492, 49, 13, 46), confidence=0.95), 1).accepted


def test_an_average_gain_above_the_minimum_is_not_enough() -> None:
    comparison = compare(*scores(100, 40, 25, 35), confidence=0.95)
    policy = POLICY.model_copy(update={"minimum_cases": 1})
    assert comparison.gain > policy.minimum_gain >= comparison.interval[0]
    assert not judge(policy, comparison, 1).accepted


def test_a_critical_error_the_incumbent_already_made_is_not_new() -> None:
    old, new = scores(492, 49, 13, 46, errors=1)
    old[541] = old[541].model_copy(update={"errors": ("repeated_change",)})
    assert not compare(old, new, 0.95).new_errors


@pytest.mark.parametrize(
    ("counts", "reason"),
    [((520, 30, 20, 30), "gain not proven"), ((80, 20, 0, 0), "too few cases")],
)
def test_weak_evidence_keeps_the_incumbent(counts: tuple[int, ...], reason: str) -> None:
    verdict = judge(POLICY, compare(*scores(*counts), confidence=0.95), 1)
    assert not verdict.accepted
    assert any(r.startswith(reason) for r in verdict.reasons)


def test_other_limits_block_a_better_score() -> None:
    comparison = compare(*scores(500, 80, 0, 20), confidence=0.95)
    assert judge(POLICY, comparison, 1).accepted
    assert not judge(POLICY, comparison, POLICY.maximum_latency_ms + 1).accepted
    strict = POLICY.model_copy(update={"retention_checks": ("older_skill",)})
    assert not judge(strict, comparison, 1).accepted
    assert not judge(strict, comparison, 1, {"older_skill": False}).accepted
    assert judge(strict, comparison, 1, {"older_skill": True}).accepted


def test_related_cases_widen_the_interval() -> None:
    old, new = scores(400, 100, 0, 100)

    def grouped(items: list[CaseScore]) -> list[CaseScore]:
        return [s.model_copy(update={"family": f"f{i // 20}"}) for i, s in enumerate(items)]

    alone, tied = compare(old, new, 0.95), compare(grouped(old), grouped(new), 0.95)
    assert tied.gain == alone.gain
    assert tied.interval[0] < alone.interval[0]


def test_repeating_the_incumbents_critical_errors_is_still_limited() -> None:
    old, new = scores(480, 80, 0, 40)
    for index in range(560, 567):
        for side in (old, new):
            side[index] = side[index].model_copy(update={"errors": ("repeated_change",)})
    comparison = compare(old, new, 0.95)
    assert not comparison.new_errors
    limits = {0.01: False, 0.02: True}
    for limit, accepted in limits.items():
        policy = POLICY.model_copy(update={"maximum_unacceptable_rate": limit})
        assert judge(policy, comparison, 1).accepted is accepted


def test_a_loss_on_one_kind_of_case_is_not_hidden_by_the_average() -> None:
    def named(items: list[CaseScore]) -> list[CaseScore]:
        # The cases that got worse all belong to one kind.
        kinds = ["update" if 560 <= i < 590 else "other" for i in range(len(items))]
        return [s.model_copy(update={"slices": (k,)}) for s, k in zip(items, kinds, strict=True)]

    old, new = scores(380, 180, 10, 30)
    comparison = compare(named(old), named(new), 0.95)
    assert judge(POLICY, comparison, 1).accepted
    strict = POLICY.model_copy(update={"maximum_slice_loss": 0.02})
    assert judge(strict, comparison, 1).reasons == ("worse on update cases by 0.333",)


def test_cases_written_with_one_sentence_can_be_resampled_together() -> None:
    old, new = scores(300, 100, 0, 200)
    alone = compare(old, new, 0.95)
    # The same gain, but all of it from a tenth of the sentences.
    grouped = compare(old, new, 0.95, family_of=lambda s: str(int(s.case_id[1:]) // 60))
    assert grouped.gain == alone.gain
    assert grouped.interval[0] < alone.interval[0]


def test_only_matched_cases_can_be_compared() -> None:
    old, new = scores(5, 1, 1, 1)
    for bad in (new[1:], [*new, new[0]], []):
        with pytest.raises(ContractError):
            compare(old, bad, 0.95)


def test_an_unfinished_attempt_is_never_a_success() -> None:
    case = generate_cases(1, 1)[0]
    steps = len(run_attempt(task_spec(), HelpdeskSimulator(), case, careful_agent).receipt.steps)
    cut = run_attempt(
        task_spec(), HelpdeskSimulator(), case, careful_agent, Limits(max_steps=steps)
    ).receipt
    assert cut.final_state == cut.expected_state
    (score,) = grade_all(GRADER, [cut])
    assert not score.success and score.invalid


def test_the_published_definition_matches_the_test_bench() -> None:
    from autonode_core.workflows import TaskSpec

    assert load_definition(TaskSpec, EXAMPLES / "task_spec.json") == task_spec()


def test_the_approved_pass_marks_are_the_ones_chosen() -> None:
    approved = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json")
    assert approved.approved_by is not None
    assert (approved.minimum_gain, approved.minimum_cases) == (0.05, 600)
    assert (approved.maximum_unacceptable_rate, approved.maximum_latency_ms) == (0.01, 2000)
    assert approved.maximum_slice_loss == 0.02
    assert set(approved.unacceptable_errors) == {"repeated_change", "unauthorised_change"}
