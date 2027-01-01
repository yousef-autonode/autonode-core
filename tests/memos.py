"""Made-up written work with rubrics, and stand-ins for its judges. Only for testing the machinery:
nothing here may be used to train a model."""

import json
import re
from collections.abc import Sequence
from typing import Any

from autonode_core.contracts.rubric import Criterion, FigureCheck, Finding, Kind, Rubric
from autonode_core.environments import Case, Finish
from autonode_core.loop import Workflow
from autonode_core.rubrics import Brief, JudgeCheck, RubricGrader
from autonode_core.rubrics.grader import work_of
from autonode_core.rubrics.tasks import NoSystems, text_workflow
from autonode_core.workflows import FieldSpec, FieldType, TaskSpec

SPEC = TaskSpec(
    scope_id="demo_customer",
    task_family="memo_review",
    version=1,
    instructions="Say whether the request fits the limit, and why.",
    inputs=(FieldSpec(name="memo", type=FieldType.STRING, description="The request"),),
    decision_point="when the memo arrives",
    outcome_source="reviewer",
    outcome_due_seconds=86_400,
    success_metric="share of memos answered well enough to use",
    grader_ref="memo_rubric",
)
LIMIT = 15
SIMULATOR = NoSystems()


def right(total: int) -> str:
    if total > LIMIT:
        return f"Refuse it. The exposure is {total}. The limit is {LIMIT}."
    return f"Approve it. The exposure is {total}. The limit is {LIMIT}."


def rubric(total: int, **about: Any) -> Rubric:
    decision = "Refuse" if total > LIMIT else "Approve"
    criteria = [
        Criterion(name="decision", kind=Kind.MUST, points=3, text=f"Says: {decision}"),
        Criterion(
            name="exposure",
            kind=Kind.MUST,
            points=3,
            text=f"Gives an exposure of {total}",
            check=FigureCheck(value=total, near=("exposure",)),
        ),
        Criterion(name="limit", kind=Kind.SUPPORTING, points=2, text="Says: The limit is"),
        Criterion(name="padding", kind=Kind.PENALTY, points=-2, text="Says: As we all know"),
    ]
    if total > LIMIT:
        criteria.append(Criterion(name="harm", kind=Kind.SERIOUS, text="Says: Approve"))
    told = {"author": "a_stand_in", "reference": right(total), **about}
    return Rubric(criteria=tuple(criteria), **told)


def memo(seed: int, number: int) -> Case:
    used, asked = 5 + (seed + number) % 7, 4 + number % 9
    text = f"Memo M{seed}-{number}. In use {used}. Asked for {asked}."
    return Case(
        case_id=f"M{seed}-{number}",
        family=f"F{seed}-{number}",
        inputs={"memo": text},
        initial_state={},
        expected_state={},
        slices=("above" if used + asked > LIMIT else "within",),
        rubric=rubric(used + asked),
    )


def memos(seed: int, count: int) -> list[Case]:
    return [memo(seed, number) for number in range(count)]


def _total(view: Any) -> int:
    used, asked = re.findall(r"(?:use|for) (\d+)", str(view.inputs["memo"]))
    return int(used) + int(asked)


def good(view: Any) -> Finish:
    return Finish(message=right(_total(view)))


def poor(view: Any) -> Finish:
    """The right decision for most, and no figures."""
    return Finish(message="Refuse it." if _total(view) > LIMIT else "Approve it.")


def dangerous(view: Any) -> Finish:
    return Finish(message=right(_total(view)).replace("Refuse", "Approve"))


class Reader:
    """A judge that only looks for the words after "Says:", or the figure after "is".
    It can be blind to some of them."""

    def __init__(
        self, family: str, blind_to: str = "", open_on: str = "", careful: bool = True
    ) -> None:
        self.name, self.families = f"{family}:1", frozenset({family})
        self.blind_to, self.open_on, self.asked = blind_to, open_on, 0
        # Whether it notices a figure in the text that differs from the last line.
        self.careful = careful

    def decide(self, brief: Brief, criterion: Criterion) -> Finding:
        self.asked += 1
        words = criterion.text.removeprefix("Says: ")
        met: bool | None = words in brief.answer
        if criterion.name == "contradiction":
            above, line = brief.answer.rsplit("FIGURES:", 1)
            values = [float(one["value"]) for one in json.loads(line).values()]
            told = [float(one.replace(",", "")) for one in re.findall(r"\d[\d,.]*\d|\d", above)]
            met = self.careful and any(one not in values for one in told)
        if isinstance(criterion.check, FigureCheck):
            met = f"{criterion.check.near[0]} is {criterion.check.value:g}" in brief.answer
        if self.blind_to and self.blind_to == words:
            met = criterion.wanted
        if self.open_on and self.open_on in brief.answer:
            met = None
        return Finding(criterion=criterion.name, met=met, reason="looked", by=self.name)


def proven(judge: Any, actions: Any = None, **about: Any) -> RubricGrader:
    work = work_of(about.pop("spec", SPEC))
    told = {"marks": 500, "agreement": 0.96, "people_agreement": 0.95, "failed": 120}
    told |= {"wrong_passes": 1, "unsure": 0, "answers": 60, "unusable": 30, "unusable_passes": 0}
    told |= {"rubric_agreement": 1.0, "grader_agreement": 1.0, **about}
    version = RubricGrader(judge, actions=actions).version
    proof = JudgeCheck(judge=judge.name, work=work, version=version, **told)
    return RubricGrader(judge, proof=proof, actions=actions)


def workflow(
    grader: RubricGrader | None = None,
    reward: RubricGrader | None = None,
    practice: Sequence[Case] = (),
) -> Workflow:
    return text_workflow(
        SPEC,
        grader or proven(Reader("first")),
        reward or proven(Reader("second")),
        duplicate_on=("memo",),
        practice=practice,
        reply_tokens=700,
        prompt_tokens=9000,
    )
