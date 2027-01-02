"""All that a new kind of work supplies: a definition, its systems in miniature, and two judges.

Everything else in this folder is the same for every workflow.
"""

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeGuard

from pydantic import JsonValue

from autonode_core.agents.harness import Harness
from autonode_core.contracts.base import Contract
from autonode_core.data.dataset import near_key
from autonode_core.environments import Case, Limits, Receipt, Simulator, ToolFailure
from autonode_core.environments.runner import Step
from autonode_core.environments.simulator import State
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader
from autonode_core.guard import Effect, Guard, StepCheck, oversee
from autonode_core.models import Decoding
from autonode_core.rubrics import (
    RubricGrader,
    require_action_check,
    require_separate_checks,
)
from autonode_core.selection import Repair
from autonode_core.workflows import TaskSpec


class Mistake(Contract):
    """What a model did instead, in live work."""

    steps: tuple[Step, ...]
    message: str | None = None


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
    # Why it is right, in the words of a person. Empty if nobody said.
    why: str = ""
    # The library items that say so.
    taught_by: tuple[str, ...] = ()
    mistake: Mistake | None = None
    # The notes that the model saw when it did the live task, each as its kind and name.
    shown: tuple[tuple[str, str], ...] = ()

    @property
    def rests_on(self) -> frozenset[str]:
        """The live tasks and the library items behind it."""
        seen = (name for _, name in self.shown)
        return frozenset((*self.taught_by, *seen, *([self.origin] if self.origin else [])))

    def with_expert_calls(self) -> "Worked":
        """The case then also says what the expert did, for finding mistakes in the guard."""
        calls = [step.action.model_copy(update={"text": ""}) for step in self.answer.steps]
        for other in self.others:
            calls += [step.action.model_copy(update={"text": ""}) for step in other.steps]
        unique = tuple({repr(call): call for call in calls}.values())
        return replace(self, case=self.case.model_copy(update={"expert_calls": unique}))

    def to_json(self) -> dict[str, Any]:
        return {
            "case": self.case.model_dump(mode="json"),
            "answer": self.answer.model_dump(mode="json"),
            "note": self.note,
            "origin": self.origin,
            "others": [other.model_dump(mode="json") for other in self.others],
            "why": self.why,
            "taught_by": list(self.taught_by),
            "shown": [list(one) for one in self.shown],
            "mistake": self.mistake.model_dump(mode="json") if self.mistake else None,
        }

    @classmethod
    def from_json(cls, stored: Mapping[str, Any]) -> "Worked":
        case, answer = Case.model_validate(stored["case"]), Receipt.model_validate(stored["answer"])
        others = tuple(Receipt.model_validate(other) for other in stored.get("others", ()))
        mistake = Mistake.model_validate(found) if (found := stored.get("mistake")) else None
        said = stored.get("why", ""), tuple(stored.get("taught_by", ())), mistake
        shown = tuple((kind, name) for kind, name in stored.get("shown", ()))
        return cls(case, answer, stored["note"], stored["origin"], others, *said, shown)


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
    # Up to so many harder versions of one request, each with the right way to handle it. They are
    # made by the workflow's own rules, and checked like any other request before they are used.
    harder: Callable[[Worked, int], Sequence[Worked]] | None = None
    # For finding causes. The calculation that decides a request, in words, if there is one.
    calculation: Callable[[Worked], str | None] | None = None
    # A simulator whose replies somebody compared with the real systems, if the usual one is not.
    checked: Simulator | None = None
    # Marks the same answers in another way. Without it, the training judge does.
    second_marker: Grader | None = None
    # The customer's own agent, if the model works for one. Otherwise it works for Core's.
    harness: Harness | None = None
    # Whether one reply may ask for several tools.
    several_calls: bool = False
    # How many steps an attempt may have, in tests and in practice alike.
    max_steps: int = 20
    # The longest reply, and the longest request with everything around it, in tokens.
    reply_tokens: int = 512
    prompt_tokens: int = 4096

    # What practice pays for a score, if neither the outcome nor a rubric's points say it well. Its
    # docstring says it in words, for people who watch.
    pay: Callable[[CaseScore], float | None] | None = None
    # How many cases of each test are also done one at a time, to measure how long a reply takes.
    # 100 are about 500 replies, so the slowest twentieth is about 25 of them.
    timed: int = 100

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
    def decoding(self) -> Decoding:
        """How the model answers in live work, and so in its tests."""
        return Decoding(max_tokens=self.reply_tokens, several_calls=self.several_calls)

    @property
    def limits(self) -> Limits:
        return Limits(max_steps=self.max_steps)

    @property
    def by_rubric(self) -> bool:
        return _by_rubric(self.grader)

    @property
    def context(self) -> int:
        """What a server or a trainer has to make room for."""
        return max(8192, self.prompt_tokens + self.reply_tokens)

    def reads(self, worked: Sequence[Worked]) -> frozenset[str]:
        """The tools that only look something up, by the rules of the guard. Without a guard, those
        that changed nothing in any of the experts' answers, where at least one used them."""
        if self.guard is not None:
            rules = self.guard.permissions.rules
            return frozenset(rule.tool for rule in rules if rule.effect is Effect.READ)
        used, changed = set[str](), set[str]()
        for one in worked:
            state = copy.deepcopy(one.case.initial_state)
            for step in one.answer.steps:
                tool, before = step.action.tool, copy.deepcopy(state)
                try:
                    self.simulator.call(state, tool, copy.deepcopy(step.action.arguments))
                except ToolFailure:
                    continue
                used.add(tool)
                if state != before:
                    changed.add(tool)
        return frozenset(used - changed)

    def request_of(self, case: Case) -> tuple[str, ...]:
        """Equal for two cases that ask the same."""
        return tuple(near_key(case.inputs.get(name)) for name in self.duplicate_on)
