"""Which tasks reinforcement learning practises, and that harder ones are not harm."""

import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

import memos
import pytest

from autonode_core.environments import AttemptStatus, Case, Finish, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, grade
from autonode_core.rubrics import RubricGrader
from autonode_core.rubrics.judges import Remembered
from autonode_core.training import (
    Group,
    Mastery,
    Practice,
    RewardWatch,
    Rollout,
    TaskChoice,
    grouped,
    note_marks,
    worth,
)
from autonode_core.training.practice import load_groups, save_groups
from autonode_core.training.rollouts import _alike


def task(name: str, *kinds: str) -> Case:
    return Case(
        case_id=name,
        family=name,
        inputs={"memo": name},
        initial_state={},
        expected_state={},
        slices=kinds,
    )


def group(name: str, rewards: tuple[float, ...], step: int = 0, *kinds: str, **about: Any) -> Group:
    told = {
        "success": fmean(one > 0.5 for one in rewards) if rewards else 0,
        "serious_errors": fmean(one < 0 for one in rewards) if rewards else 0,
        "invalid": 0,
        "reply_tokens": 10,
        **about,
    }
    return Group(step=step, case_id=name, kinds=kinds, rewards=rewards, **told)


ALL, NONE, SOME = (1.0,) * 8, (0.0,) * 8, (1.0, 0.0) * 4


def test_what_a_model_can_do_is_read_from_its_latest_attempts() -> None:
    practice = Practice([task(n) for n in "abcdefg"], TaskChoice(remembered=2))
    practice.add([group("a", ALL), group("b", NONE), group("c", SOME)])
    practice.add([group("d", SOME), group("d", ALL, 1), group("d", ALL, 2)])
    practice.add([group("e", ALL), group("e", NONE, 1), group("f", (-1.0,) * 8)])
    states = practice.mastery()
    assert [states[n] for n in "abcdefg"] == [
        Mastery.MASTERED,
        Mastery.HARD,
        Mastery.SOMETIMES,
        Mastery.MASTERED,
        Mastery.SOMETIMES,
        Mastery.HARD,
        Mastery.NEW,
    ]


def test_most_practice_goes_to_what_it_sometimes_solves_and_a_little_to_the_rest() -> None:
    names = [f"{kind}{n}" for kind in ("easy", "hard", "some") for n in range(10)]
    practice = Practice([task(n) for n in names])
    earned = {"easy": ALL, "hard": NONE, "some": SOME}
    practice.add([group(n, earned[n[:4]]) for n in names])
    picked = Counter(c.case_id[:4] for step in range(400) for c in practice.pick(step, 4))
    assert picked["some"] / 1600 == pytest.approx(0.8, abs=0.04)
    assert picked["easy"] / 1600 == pytest.approx(0.1, abs=0.03)
    assert picked["hard"] / 1600 == pytest.approx(0.1, abs=0.03)
    # The same step gets the same tasks again, and never one task twice.
    assert practice.pick(7, 4) == practice.pick(7, 4) != practice.pick(8, 4)
    assert all(len({c.case_id for c in practice.pick(s, 8)}) == 8 for s in range(50))
    # Of the mastered ones, the next is the one that was not looked at for longest.
    only = Practice([task(n) for n in names[:3]])
    only.add([group(n, ALL, step) for step, n in enumerate(("easy1", "easy2", "easy0"))])
    assert only.pick(3, 1)[0].case_id == "easy1" and only.report()["exhausted"]


def test_new_tasks_are_judged_by_others_of_their_kind() -> None:
    cases = [task(f"{kind}{n}", kind) for kind in ("easy", "some") for n in range(50)]
    practice = Practice(cases, TaskChoice(mastered_share=0, hard_share=0))
    practice.add([group(f"easy{n}", ALL, 0, "easy") for n in range(5)])
    practice.add([group(f"some{n}", SOME, 0, "some") for n in range(5)])
    picked = Counter(c.slices[0] for step in range(300) for c in practice.pick(step, 2))
    assert picked["some"] > 15 * picked["easy"] > 0


def test_a_step_gets_its_tasks_even_if_there_are_only_a_few() -> None:
    practice = Practice([task("a"), task("b")])
    assert Counter(c.case_id for c in practice.pick(0, 4)) == {"a": 2, "b": 2}


def test_tasks_with_a_doubtful_grader_wait_for_a_person() -> None:
    practice = Practice([task(n) for n in "abc"])
    for step in range(2):
        assert not practice.report()["for_review"]
        practice.add([group("a", SOME, step, steady=False)])
        practice.add([group("b", (1.0, 0.0), step, unsettled=6)])
    # After one unclear group the grader is asked twice again, and the task stays.
    practice.add([group("c", SOME, 1, steady=False)])
    assert practice.checked() == {"b"}
    assert {c.case_id for step in range(50) for c in practice.pick(step, 1)} == {"c"}
    assert practice.report()["for_review"] == ["a", "b"]
    practice.add([group("c", SOME, 1, steady=False)])
    with pytest.raises(ContractError, match="clear grader"):
        practice.pick(2, 1)


def test_a_run_ends_once_nothing_is_left_to_learn_from() -> None:
    practice = Practice([task("a"), task("b")], TaskChoice(patience=3))
    practice.add([group("a", SOME), group("b", NONE)])
    for step in range(1, 5):
        assert practice.pick(step, 1)
        practice.add([group("a", ALL, step), group("b", NONE, step)])
        if step == 3:
            break
    with pytest.raises(ContractError, match="always or never solved"):
        practice.pick(4, 1)


def rolled(name: str, texts: list[str], grader: Any) -> list[Rollout]:
    found = []
    for text in texts:
        case = task(name, "memo")

        def says(view: Any, text: str = text) -> Finish:
            return Finish(message=text)

        receipt = run_attempt(memos.SPEC, memos.SIMULATOR, case, says).receipt
        found.append(Rollout(receipt, grader.grade(receipt), 0, [1], [1, 2], [0.0, 0.0], [1, 0], 0))
    return found


class SaysYes:
    version = "says_yes.v1"

    def __init__(self, fickle: bool = False) -> None:
        self.fickle, self.asked = fickle, 0

    def grade(self, receipt: Any) -> CaseScore:
        self.asked += 1
        fine = receipt.final_message == "yes"
        # The third time it is asked it says the opposite.
        fine ^= self.fickle and self.asked == 3
        return CaseScore(case_id=receipt.case_id, family=receipt.family, success=fine)


def test_a_grader_that_changes_its_mind_is_noticed_at_the_first_attempts() -> None:
    for fickle in (False, True):
        grader = SaysYes(fickle)
        made = rolled("a", ["yes", "no"], grader)
        [found] = grouped(grader, made, [1.0, 0.0], 2, 5)
        assert found.steady is not fickle and found.kinds == ("memo",) and found.step == 5
        assert (found.success, found.reply_tokens, grader.asked) == (0.5, 1, 3)
    # It costs one more question for each task, not for each group.
    [again] = grouped(grader, made, [1.0, None], 2, 6, known={"a"})
    assert again.rewards == (1.0,) and again.unsettled == 1 and grader.asked == 3


def test_a_judge_that_remembers_is_asked_afresh(tmp_path: Path) -> None:
    class Wavering(memos.Reader):
        asked = 0

        def decide(self, brief: Any, criterion: Any) -> Any:
            self.asked += 1
            found = super().decide(brief, criterion)
            return (
                found
                if self.asked <= len(rubric.criteria)
                else found.model_copy(update={"met": not found.met})
            )

    case = memos.memo(1, 1)
    rubric = case.rubric
    assert rubric is not None
    receipt = run_attempt(memos.SPEC, memos.SIMULATOR, case, memos.good).receipt
    grader = RubricGrader(Remembered(Wavering("x"), tmp_path / "verdicts.jsonl"))
    made = [Rollout(receipt, grader.grade(receipt), 0, [1], [1], [0.0], [1], 0)]
    assert grader.grade(receipt) == made[0].score != grader.afresh().grade(receipt)
    assert not grouped(grader, made, [1.0], 1, 0)[0].steady


def test_one_criterion_that_goes_the_other_way_is_no_reason_to_doubt() -> None:
    def marked(**about: Any) -> CaseScore:
        return CaseScore(**{"case_id": "a", "family": "a", "success": True, "points": 0.9, **about})

    assert _alike(marked(), marked(points=0.85, doubt=0.05))
    assert not _alike(marked(), marked(points=0.7))
    assert not _alike(marked(), marked(success=False))
    assert not _alike(marked(), marked(errors=("serious_error",)))


def test_every_attempt_says_what_it_was_worth(tmp_path: Path) -> None:
    assert worth([1, 1, 1]) == [0, 0, 0]
    assert worth([1, 0]) == [1, -1]
    made = rolled("a", ["yes", "no"], SaysYes()) + rolled("b", ["yes", "yes"], SaysYes())
    note_marks(tmp_path / "marks.jsonl", 0, made, [1.0, 0.0, 1.0, 1.0], 2)
    lines = [json.loads(line) for line in (tmp_path / "marks.jsonl").read_text().splitlines()]
    assert [line["worth"] for line in lines] == [1, -1, 0, 0]


def test_after_a_crash_the_choice_goes_on_from_the_checkpoint(tmp_path: Path) -> None:
    cases = [task(f"t{n}") for n in range(9)]
    first = Practice(cases)
    for step in range(6):
        first.add([group(c.case_id, SOME, step) for c in first.pick(step, 2)])
    save_groups(tmp_path / "groups.json", first.groups)
    assert [path.name for path in tmp_path.iterdir()] == ["groups.json"]
    again = Practice(cases)
    again.add(load_groups(tmp_path / "groups.json", 4))
    assert len(again.groups) == 8
    for step in (4, 5):
        again.add([group(c.case_id, SOME, step) for c in again.pick(step, 2)])
    assert again.groups == first.groups


def watched(groups: list[list[Group]], rollouts: list[Rollout]) -> None:
    watch, so_far = RewardWatch(window=3, max_growth=2.0), []
    for found in groups:
        so_far += found
        watch.add(rollouts, [1.0] * len(rollouts), so_far)


def test_harder_tasks_are_not_taken_for_a_model_that_gets_worse() -> None:
    """If success falls because the tasks get harder, training goes on."""
    made = rolled("a", ["yes"], SaysYes())
    easy = [[group(f"e{s}", ALL, s, "easy"), group(f"s{s}", SOME, s, "some")] for s in range(3)]
    harder = [[group(f"s{s % 3}", SOME, s), group(f"n{s}", SOME, s, "some")] for s in range(3, 9)]
    watched([*easy, *harder], made)
    # The same tasks with worse results are another matter, and so are new ones of the same kind.
    for worse in (
        [[group(f"e{s % 3}", NONE, s, "easy")] for s in range(3, 6)],
        [[group(f"new{s}", NONE, s, "easy")] for s in range(3, 6)],
        [[group(f"e{s % 3}", ALL, s, "easy", reply_tokens=50)] for s in range(3, 6)],
    ):
        with pytest.raises(ContractError, match="reward_not_trusted"):
            watched([*easy, *worse], made)


def test_a_kind_that_is_forgotten_stops_training_while_others_improve() -> None:
    """Forgotten tasks get little practice, so the average hardly shows it."""
    for lost in (False, True):
        watch, so_far = RewardWatch(window=5), []
        made = rolled("a", ["yes"], SaysYes())
        for step in range(40):
            better = (1.0,) * (4 + step // 10) + (0.0,) * (4 - step // 10)
            so_far += [group(f"s{(3 * step + n) % 20}", better, step, "some") for n in range(3)]
            if step % 2 == 0:
                known = NONE if lost and step >= 20 else ALL
                so_far.append(group(f"e{step % 7}", known, step, "easy"))
            try:
                watch.add(made, [1.0], so_far)
            except ContractError as stopped:
                assert lost and "easy is forgotten" in str(stopped)
                assert 20 < step < 30
                break
        else:
            assert not lost


def learner(choice: TaskChoice | None, seed: int) -> tuple[float, float]:
    """A stand-in for a model: what it learns from a group grows with how much its attempts differ.
    Returned is what it can do on easy and on other kinds."""
    skill = {"easy": 6.0, "fair": -1.0, "tough": -2.5}
    cases = [
        task(f"{k}{n}", k) for k, c in (("easy", 80), ("fair", 15), ("tough", 5)) for n in range(c)
    ]
    practice, rng = Practice(cases, choice, seed), random.Random(seed)
    for step in range(100):
        if practice.report()["exhausted"] and choice:
            break
        tasks = practice.pick(step, 4) if choice else rng.sample(cases, 4)
        for case in tasks:
            kind = case.slices[0]
            chance = 1 / (1 + math.exp(-skill[kind]))
            rewards = tuple(float(rng.random() < chance) for _ in range(8))
            found = group(case.case_id, rewards, step, kind)
            practice.add([found])
            skill[kind] += 0.4 * found.spread
    solved = {kind: 1 / (1 + math.exp(-level)) for kind, level in skill.items()}
    return solved["easy"], (solved["fair"] + solved["tough"]) / 2


def test_the_same_number_of_attempts_teaches_more() -> None:
    chosen = [learner(TaskChoice(), seed) for seed in range(20)]
    in_turn = [learner(None, seed) for seed in range(20)]
    assert fmean(one[1] for one in chosen) > fmean(one[1] for one in in_turn) + 0.1
    assert min(one[0] for one in chosen) > 0.99


def test_choices_that_leave_no_room_for_learning_are_refused() -> None:
    with pytest.raises(ValueError, match="most practice"):
        TaskChoice(mastered_share=0.3, hard_share=0.3)
    with pytest.raises(ContractError, match="ambiguous_cases"):
        Practice([task("a"), task("a")])


def test_an_attempt_that_hit_the_limit_is_graded_alike_twice() -> None:
    """A right state counts only for a finished attempt, the second time too."""
    [made] = rolled("a", ["yes"], SaysYes())
    stuck = made.receipt.model_copy(update={"status": AttemptStatus.STEP_LIMIT})
    once = Rollout(stuck, grade(SaysYes(), stuck), 0, [1], [1], [0.0], [1], 0)
    assert not once.score.success and grouped(SaysYes(), [once], [0.0], 1, 0)[0].steady
