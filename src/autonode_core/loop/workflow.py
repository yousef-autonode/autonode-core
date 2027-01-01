"""All that a new kind of work supplies: a definition, its systems in miniature, and two judges.

Everything else in this folder is the same for every workflow.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from pydantic import JsonValue

from autonode_core.data.dataset import near_key
from autonode_core.environments import Case, Receipt, Simulator
from autonode_core.environments.runner import Step
from autonode_core.environments.simulator import State
from autonode_core.errors import ContractError
from autonode_core.evaluation import Grader
from autonode_core.guard import Guard, StepCheck, oversee
from autonode_core.rubrics import (
    RubricGrader,
    require_action_check,
    require_separate_checks,
)
from autonode_core.selection import Repair
from autonode_core.workflows import TaskSpec


@dataclass(frozen=True)
class Worked:
    """A request with a way to handle it that an expert gave or the source system confirmed."""

    case: Case
    answer: Receipt
    # What a reviewer would say about it. Shown to a model that corrects itself.
    note: str
    # The live task it comes from.
    origin: str | None = None
    # Other answers that end just as well, in the order of the case's other right ends.
    others: tuple[Receipt, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "case": self.case.model_dump(mode="json"),
            "answer": self.answer.model_dump(mode="json"),
            "note": self.note,
            "origin": self.origin,
            "others": [other.model_dump(mode="json") for other in self.others],
        }

    @classmethod
    def from_json(cls, stored: Mapping[str, Any]) -> "Worked":
        case, answer = Case.model_validate(stored["case"]), Receipt.model_validate(stored["answer"])
        others = tuple(Receipt.model_validate(other) for other in stored.get("others", ()))
        return cls(case, answer, stored["note"], stored["origin"], others)


# From the inputs, and the systems before and after correct handling: which requests rise and fall
# together, such as those of one person, and the kinds of case it belongs to.
Describe = Callable[[Mapping[str, JsonValue], State, State], tuple[str, tuple[str, ...]]]
# From the inputs, the systems before the work, and the steps that were taken.
Withhold = Callable[[Mapping[str, JsonValue], State, Sequence[Step]], State | None]


def _by_rubric(grader: Grader) -> TypeGuard[RubricGrader]:
    return isinstance(grader, RubricGrader)


def _by_family(case: Case) -> str:
    return case.family


def _no_practice(count: int) -> Sequence[Worked]:
    return ()


@dataclass(frozen=True)
class Workflow:
    spec: TaskSpec
    simulator: Simulator
    # Judges tests and releases. Training never sees its marks.
    grader: Grader
    # Judges practice. It must reach its verdict in another way, so that a model that learns to
    # please it does not also please the first.
    reward: Grader
    # The inputs that make two tasks the same request.
    duplicate_on: tuple[str, ...]
    describe: Describe
    # Gives the systems as they were before, with everything private made up that the work did not
    # show, or None if too little was shown.
    withhold: Withhold
    # What must be new in a test: the sentence a request is written with, or the person it is about.
    group_of: Callable[[Case], str] = _by_family
    # What to try before training anything.
    repairs: tuple[Repair, ...] = ()
    # Told to the teacher only. The student has to learn to do without.
    teacher_advice: str = ""
    # More worked requests, besides the live ones. Fewer may come back than asked for.
    practice: Callable[[int], Sequence[Worked]] = field(default=_no_practice)
    # For finding causes. The calculation that decides a request, in words, if there is one.
    calculation: Callable[[Worked], str | None] | None = None
    # A simulator whose replies somebody compared with the real systems, if the usual one is not.
    checked: Simulator | None = None
    # Marks the same answers in another way. Without it, the training judge does.
    second_marker: Grader | None = None
    # The longest reply, and the longest request with everything around it, in tokens.
    reply_tokens: int = 512
    prompt_tokens: int = 4096

    # Who may do what. The simulator then has the same guard as the real systems.
    guard: Guard | None = None
    # What has to be looked at before something is done.
    checks: tuple[StepCheck, ...] = ()

    def __post_init__(self) -> None:
        for name in sorted({t for c in self.checks for t in (c.look, *c.before)}):
            if name not in {tool.name for tool in self.spec.tools}:
                raise ContractError("no_such_tool", f"a check names {name}")
        if self.guard is not None:
            self.guard.permissions.check(self.spec)
        object.__setattr__(self, "simulator", oversee(self.simulator, self.guard, self.checks))
        if self.checked is not None:
            object.__setattr__(self, "checked", oversee(self.checked, self.guard, self.checks))
        if self.grader.version == self.reward.version:
            raise ContractError("one_judge", "training and testing need separate graders")
        for one in (self.grader, self.reward):
            require_action_check(self.spec, one)
        if _by_rubric(self.grader) and _by_rubric(self.reward):
            require_separate_checks(self.grader, self.reward)
        judges = [g.judge.families for g in (self.grader, self.reward) if _by_rubric(g)]
        if len(judges) == 1:
            raise ContractError("one_rubric", "both judges must mark by the rubric, or neither")
        if judges and judges[0] & judges[1]:
            # Models of one family are fooled by the same answers.
            raise ContractError("one_judge", "training and testing need judges of other families")

    @property
    def by_rubric(self) -> bool:
        return _by_rubric(self.grader)

    @property
    def context(self) -> int:
        """What a server or a trainer has to make room for."""
        return max(8192, self.prompt_tokens + self.reply_tokens)

    def request_of(self, case: Case) -> tuple[str, ...]:
        """Equal for two cases that ask the same."""
        return tuple(near_key(case.inputs.get(name)) for name in self.duplicate_on)
