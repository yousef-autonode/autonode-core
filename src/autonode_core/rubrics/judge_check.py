"""Is an automatic judge as good as the people it stands in for, and do its marks mean anything?

An expert marks answers criterion by criterion on a sheet that names no model, and a second one
may mark some of the same. The judge is trusted only if it agrees with the expert often enough, or
about as well as the second person does, and rarely lets a failed must or a serious error pass.

Agreeing on each criterion is not enough: a rubric can ask the wrong things. So the expert also says
of each whole answer whether they would use it, and passing has to predict that.
"""

import csv
import hashlib
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import Field

from autonode_core.contracts.base import Contract
from autonode_core.contracts.rubric import Criterion, FieldCheck
from autonode_core.environments import Receipt
from autonode_core.errors import ContractError
from autonode_core.evaluation.grading import grade
from autonode_core.evaluation.people import BlindSet, blind, harmless
from autonode_core.rubrics.fields import MARK, plant_contradiction
from autonode_core.rubrics.grader import (
    JudgeCheck,
    RubricGrader,
    rubric_of,
    shown,
    with_people,
    work_of,
)
from autonode_core.rubrics.judges import Brief
from autonode_core.rubrics.scoring import PROGRAM
from autonode_core.workflows import TaskSpec

_COLUMNS = ("answer", "line", "text", "yes/no", "why")
# The line that asks about the whole answer.
WOULD_USE = "would_use"

# An answer's meaningless name and a criterion, to whether it is true of the answer.
PeopleMarks = Mapping[tuple[str, str], bool]


class JudgePolicy(Contract):
    # How often the judge has to agree with the expert if nobody else marked.
    agreement: float = Field(default=0.9, gt=0, le=1)
    # How well two people have to agree. Below that the criteria are not clear enough.
    people_agreement: float = Field(default=0.9, gt=0, le=1)
    # How much worse than the second person the judge may agree with the expert.
    behind_people: float = Field(default=0.03, ge=0, lt=1)
    # The share of failed musts and serious errors that the judge may let pass.
    wrong_passes: float = Field(default=0.05, ge=0, lt=1)
    # Fewer of either prove nothing.
    minimum_marks: int = Field(default=200, ge=1)
    minimum_failed: int = Field(default=100, ge=1)
    minimum_shared: int = Field(default=100, ge=1)
    # How often pass or fail has to agree with whether the expert would use the answer.
    acceptance: float = Field(default=0.9, gt=0, le=1)
    # The share of answers the expert would not use that may pass.
    unusable_passes: float = Field(default=0.05, ge=0, lt=1)
    minimum_answers: int = Field(default=40, ge=1)
    minimum_unusable: int = Field(default=20, ge=1)
    # Contradictions that Core plants in right answers, if the work gives figures in fields. The
    # judge has to notice every one.
    minimum_planted: int = Field(default=20, ge=1)


def blind_answers(receipts: Mapping[str, Sequence[Receipt]], secret: bytes) -> BlindSet:
    """Several models' answers under meaningless names. Keep the key from the people who mark."""
    return blind(receipts, lambda r: r.final_message or "(no answer)", lambda r: "answer", secret)


def named(found: BlindSet, receipts: Mapping[str, Sequence[Receipt]]) -> dict[str, Receipt]:
    """The answers by their meaningless names."""
    by = {(model, one.case_id): one for model, made in receipts.items() for one in made}
    return {item: by[about] for item, about in found.key.items()}


def write_marking_sheet(path: Path, answers: Mapping[str, Receipt], reviewer: str) -> None:
    """One block per answer, in an order of the reviewer's own: the task, the answer, one line for
    each criterion, and whether they would use it."""

    def place(name: str) -> str:
        return hashlib.sha256(f"{reviewer}\0{name}".encode()).hexdigest()

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_COLUMNS)
        for name in sorted(answers, key=place):
            receipt = answers[name]
            answer = receipt.final_message or "(no answer)"
            writer.writerow([name, "", harmless(f"TASK\n{shown(receipt)}"), "", ""])
            writer.writerow([name, "", harmless(f"ANSWER\n{answer}"), "", ""])
            for criterion in rubric_of(receipt).criteria:
                writer.writerow([name, criterion.name, harmless(criterion.text), "", ""])
            writer.writerow([name, WOULD_USE, "Would you use this answer as it is?", "", ""])


def read_marking_sheet(path: Path) -> dict[tuple[str, str], bool]:
    """Lines left empty are skipped. Anything but yes or no is refused."""
    marks: dict[tuple[str, str], bool] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if missing := [column for column in _COLUMNS if row.get(column) is None]:
                raise ContractError("unreadable_sheet", f"{path}: no column {missing[0]!r}")
            said, key = row["yes/no"].strip().lower(), (row["answer"], row["line"])
            if not said:
                continue
            if said not in ("yes", "no") or not key[1]:
                raise ContractError("unreadable_sheet", f"{path}: {' '.join(key)} says {said!r}")
            if key in marks:
                raise ContractError("repeated_label", f"{path}: {' '.join(key)} is there twice")
            marks[key] = said == "yes"
    return marks


def check_judge(
    grader: RubricGrader,
    spec: TaskSpec,
    answers: Mapping[str, Receipt],
    expert: PeopleMarks,
    policy: JudgePolicy,
    second: PeopleMarks | None = None,
    tuned_on: Collection[str] = (),
) -> JudgeCheck:
    """second holds another person's marks on some of the same, to show how clear the rubrics are.
    tuned_on names answers that were looked at while writing the judge's instructions."""
    marked = {name for name, _ in expert}
    if any(answers[name].spec_digest != spec.digest() for name in marked & answers.keys()):
        raise ContractError("other_work", f"some answers are not from {work_of(spec)}")
    other = second or {}
    if marked & set(tuned_on):
        raise ContractError("not_independent", "the judge was tuned on some of these answers")
    criteria = {
        (name, criterion.name): criterion
        for name, receipt in answers.items()
        for criterion in rubric_of(receipt).criteria
    }
    lines = {key for key in (*expert, *other) if key[1] != WOULD_USE}
    if strange := lines - criteria.keys():
        raise ContractError("unknown_item", " ".join(sorted(strange)[0]))

    agreed = marks = failed = wrong = unsure = 0
    planted = missed = 0
    differs = []
    whole: list[tuple[str, bool, bool, bool]] = []
    for name in sorted(marked):
        findings = grader.findings(answers[name])
        if (name, WOULD_USE) in expert:
            said = {line: yes for (of, line), yes in expert.items() if of == name}
            would_use = said.pop(WOULD_USE)
            by_people = grader.scored(answers[name], with_people(findings, said)).success
            by_grader = grader.scored(answers[name], findings).success
            whole.append((name, would_use, by_people, by_grader))
        for finding in findings:
            key = (name, finding.criterion)
            if key not in expert:
                continue
            if finding.by == PROGRAM:
                differs += [] if finding.met is expert[key] else [" ".join(key)]
                continue
            criterion = criteria[key]
            how = criterion.check
            if isinstance(how, FieldCheck) and criterion.wanted and expert[key] and finding.met:
                receipt = answers[name]
                text = plant_contradiction(receipt.final_message or "", how, planted)
                seen = grader.decide(Brief(task=shown(receipt), answer=text), criterion)
                planted += 1
                missed += seen.met is True
            marks += 1
            agreed += finding.met is expert[key]
            unsure += finding.met is None
            if criteria[key].decisive and not _fine(criteria[key], expert[key]):
                failed += 1
                wrong += finding.met is not None and _fine(criteria[key], finding.met)
    shared = [key for key in lines if key in expert and key in other]
    people = sum(expert[key] is other[key] for key in shared) / len(shared) if shared else None
    agreement = agreed / marks if marks else 0.0

    problems = []
    if marks < policy.minimum_marks:
        problems.append(f"only {marks} of {policy.minimum_marks} marks to compare with")
    if failed < policy.minimum_failed:
        problems.append(
            f"only {failed} of {policy.minimum_failed} failed musts and serious errors seen"
        )
    if second is None:
        if agreement < policy.agreement:
            problems.append(f"it agrees with the expert on only {agreement:.1%}")
    elif people is None or len(shared) < policy.minimum_shared:
        problems.append(
            f"a second person marked only {len(shared)} of {policy.minimum_shared} of the same"
        )
    elif people < policy.people_agreement:
        problems.append(f"two people agree on only {people:.1%}, so the criteria are not clear")
    if people is not None and agreement < people - policy.behind_people:
        problems.append(f"it agrees with the expert on {agreement:.1%}, people on {people:.1%}")
    if wrong > policy.wrong_passes * failed:
        problems.append(f"it let {wrong} of {failed} failed musts and serious errors pass")
    if missed:
        problems.append(f"it overlooked {missed} of {planted} contradictions planted in the text")
    if MARK in spec.instructions and planted < policy.minimum_planted:
        problems.append(
            f"only {planted} of {policy.minimum_planted} right answers to plant a contradiction in"
        )
    if differs:
        problems.append(f"a program check and the expert differ on {len(differs)}: {differs[0]}")
    unusable = [one for one in whole if not one[1]]
    meets = sum(use is passed for _, use, passed, _ in whole) / max(len(whole), 1)
    passes = sum(use is passed for _, use, _, passed in whole) / max(len(whole), 1)
    slipped = sum(passed for *_, passed in unusable)
    if len(whole) < policy.minimum_answers or len(unusable) < policy.minimum_unusable:
        problems.append(
            f"the expert said of only {len(whole)} of {policy.minimum_answers} answers whether they"
            f" would use them, and no to {len(unusable)} of {policy.minimum_unusable}"
        )
    if whole and meets < policy.acceptance:
        problems.append(
            f"meeting the rubric means that the expert would use it in only {meets:.1%},"
            " so the rubrics ask the wrong things"
        )
    if whole and passes < policy.acceptance:
        problems.append(f"a pass means that the expert would use it in only {passes:.1%}")
    if slipped > policy.unusable_passes * len(unusable):
        problems.append(f"it passed {slipped} of {len(unusable)} answers they would not use")
    return JudgeCheck(
        judge=grader.judge.name,
        work=work_of(spec),
        version=grader.version,
        answers=len(whole),
        unusable=len(unusable),
        rubric_agreement=meets,
        grader_agreement=passes,
        unusable_passes=slipped,
        planted=planted,
        planted_missed=missed,
        rubric_differs=tuple(name for name, use, passed, _ in whole if use is not passed),
        marks=marks,
        agreement=agreement,
        people_agreement=people,
        failed=failed,
        wrong_passes=wrong,
        unsure=unsure,
        program_differs=tuple(differs),
        problems=tuple(problems),
    )


def _fine(criterion: Criterion, met: bool) -> bool:
    return met is criterion.wanted


def rubric_problems(
    grader: RubricGrader, answers: Iterable[tuple[str, Receipt, bool]]
) -> list[str]:
    """Tries rubrics on answers whose worth is known: the author's own, a wrong one, an empty one, a
    long one full of guesses. Each with a name and whether it should pass."""
    found = []
    for name, receipt, should_pass in answers:
        scored = grade(grader, receipt)
        if scored.success is not should_pass:
            wanted = {criterion.name: criterion.wanted for criterion in rubric_of(receipt).criteria}
            # What was done is looked at besides the criteria, and has to be right.
            open_ones = [
                one.criterion
                for one in scored.findings
                if one.met is not wanted.get(one.criterion, True)
            ]
            told = f"{receipt.case_id}: {name} {'fails' if should_pass else 'passes'}"
            found.append(f"{told} ({', '.join(open_ones) or 'everything met'})")
    return found
