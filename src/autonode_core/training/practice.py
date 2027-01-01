"""Which tasks reinforcement learning practises: mostly those the model sometimes solves.

Attempts at one task are compared with each other. If all of them earn the same, nothing is learned,
so practice on mastered or hopeless tasks is mostly wasted. What the model can do is measured from
its own attempts and measured again as it learns. Nothing here sees a test.
"""

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from statistics import fmean, pstdev

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract
from autonode_core.environments import Case
from autonode_core.errors import ContractError


class TaskChoice(Contract):
    """Starting values. Equal numbers of attempts on separate cases have to show if they help."""

    # Mastered tasks that stay in, to notice and repair forgetting.
    mastered_share: float = Field(default=0.1, ge=0, lt=1)
    # Tasks never solved so far. A few failures do not prove that a task is impossible.
    hard_share: float = Field(default=0.1, ge=0, lt=1)
    # Older results of a task no longer count, since the model that made them is gone.
    remembered: int = Field(default=2, ge=1)
    # The latest results that say what to expect of a new task of the same kind.
    kind_remembered: int = Field(default=20, ge=1)
    # Training ends after this many steps in which no task taught anything and none is left that
    # the model sometimes solves.
    patience: int = Field(default=10, ge=1)

    @model_validator(mode="after")
    def _most_is_for_learning(self) -> "TaskChoice":
        if self.mastered_share + self.hard_share > 0.5:
            raise ValueError("most practice has to go to tasks that the model sometimes solves")
        return self


class Mastery(StrEnum):
    NEW = "new"
    SOMETIMES = "sometimes_solved"
    MASTERED = "mastered"
    HARD = "never_solved"
    # Its grader was unsure or changed its mind twice, so a person has to look at the task.
    DOUBTFUL = "doubtful_grader"


class Group(Contract):
    """What one step's attempts at one task earned."""

    step: int
    case_id: str
    kinds: tuple[str, ...] = ()
    # Without the attempts that the grader could not settle.
    rewards: tuple[float, ...]
    unsettled: int = 0
    # Whether the grader said the same when it was asked again.
    steady: bool = True
    success: float
    serious_errors: float
    invalid: float
    reply_tokens: float

    @property
    def spread(self) -> float:
        """Zero if nothing can be learned from comparing these attempts."""
        return pstdev(self.rewards) if self.rewards else 0.0

    @property
    def doubtful(self) -> bool:
        return not self.steady or self.unsettled > len(self.rewards)


# One unclear group can be bad luck. So many take a task out.
_DOUBTS = 2
# Even a task that seems to teach nothing is tried now and then.
_LEAST = 0.02
# What to expect of a task of which nothing is known: as many failures as successes.
_UNKNOWN = 0.5


class Practice:
    """Keeps what each task showed, and picks the next ones."""

    def __init__(
        self, cases: Sequence[Case], choice: TaskChoice | None = None, seed: int = 0
    ) -> None:
        self._cases = {case.case_id: case for case in cases}
        if len(self._cases) != len(cases) or not cases:
            raise ContractError("ambiguous_cases", "every task needs a name of its own")
        self._choice, self._seed = choice or TaskChoice(), seed
        self.groups: list[Group] = []

    def add(self, groups: Sequence[Group]) -> None:
        self.groups += groups

    def mastery(self) -> dict[str, Mastery]:
        by_case = self._by_case()
        return {name: self._state(by_case.get(name, [])) for name in self._cases}

    def pick(self, step: int, count: int) -> list[Case]:
        """Tasks for one step, different ones as long as there are enough. The same step after a
        crash gets the same tasks."""
        states, expected = self.mastery(), self._expected()
        if set(states.values()) == {Mastery.DOUBTFUL}:
            raise ContractError("no_tasks", "no task with a clear grader is left")
        if _exhausted(states) and self._steps_without_signal() >= self._choice.patience:
            raise ContractError("no_tasks", "every task is always or never solved")
        rng = random.Random(f"{self._seed}/{step}")
        last = {group.case_id: number for number, group in enumerate(self.groups)}
        learning: list[str] = []
        mastered: list[str] = []
        hard: list[str] = []
        lists = {Mastery.MASTERED: mastered, Mastery.HARD: hard}
        picked: list[Case] = []
        while len(picked) < count:
            if not (learning or mastered or hard):
                for name, state in states.items():
                    if state is not Mastery.DOUBTFUL:
                        lists.get(state, learning).append(name)
            drawn = rng.random()
            if drawn < self._choice.mastered_share:
                order = [mastered, learning, hard]
            elif drawn < self._choice.mastered_share + self._choice.hard_share:
                order = [hard, learning, mastered]
            else:
                order = [learning, hard, mastered]
            among = next(names for names in order if names)
            if among is learning:
                [name] = rng.choices(among, [expected[name] for name in among])
            else:
                # The one that was not looked at for longest.
                name = min(among, key=lambda one: last[one])
            among.remove(name)
            picked.append(self._cases[name])
        return picked

    def checked(self) -> set[str]:
        """Tasks whose grader said the same when it was last asked twice."""
        return {name for name, groups in self._by_case().items() if groups[-1].steady}

    def _steps_without_signal(self) -> int:
        useful = max((group.step for group in self.groups if group.spread), default=-1)
        return len({group.step for group in self.groups if group.step > useful})

    def report(self) -> dict[str, object]:
        """What the attempts were worth, and which tasks need a person or a harder successor."""
        states = self.mastery()
        attempts = sum(len(group.rewards) + group.unsettled for group in self.groups)
        useful = sum(group.spread > 0 for group in self.groups)
        counted = Counter(states.values())
        return {
            "groups": len(self.groups),
            "useful_groups": useful,
            "attempts": attempts,
            "useful_groups_per_1000_attempts": 1000 * useful / attempts if attempts else 0.0,
            "tasks": {state.value: counted[state] for state in Mastery},
            # Nothing left to learn from: time for harder tasks.
            "exhausted": _exhausted(states),
            "for_review": sorted(n for n, s in states.items() if s is Mastery.DOUBTFUL),
        }

    def _by_case(self) -> dict[str, list[Group]]:
        found: dict[str, list[Group]] = {}
        for group in self.groups:
            found.setdefault(group.case_id, []).append(group)
        return found

    def _state(self, groups: Sequence[Group]) -> Mastery:
        if not groups:
            return Mastery.NEW
        if sum(group.doubtful for group in groups) >= _DOUBTS:
            return Mastery.DOUBTFUL
        latest = groups[-self._choice.remembered :]
        if any(group.spread for group in latest):
            return Mastery.SOMETIMES
        solved = {group.success == 1 and not group.serious_errors for group in latest}
        if solved == {True}:
            return Mastery.MASTERED
        # Solved by all at one time and by none at another is anything but settled.
        return Mastery.HARD if solved == {False} else Mastery.SOMETIMES

    def _expected(self) -> dict[str, float]:
        """How much the attempts at each task will probably differ. A new task is judged by others
        of its kind, which matters if there are more tasks than can be tried twice."""
        by_kind: dict[str, list[float]] = {}
        for group in self.groups:
            for kind in group.kinds:
                by_kind.setdefault(kind, []).append(group.spread)
        known = {
            kind: fmean(spreads[-self._choice.kind_remembered :])
            for kind, spreads in by_kind.items()
        }
        by_case = self._by_case()
        found = {}
        for name, case in self._cases.items():
            alike = [known[kind] for kind in case.slices if kind in known]
            others = fmean(alike) if alike else _UNKNOWN
            own = [group.spread for group in by_case.get(name, [])[-self._choice.remembered :]]
            found[name] = max(_LEAST, (sum(own) + others) / (len(own) + 1))
        return found


def _exhausted(states: Mapping[str, Mastery]) -> bool:
    return not {Mastery.NEW, Mastery.SOMETIMES} & set(states.values())


def worth(rewards: Sequence[float]) -> list[float]:
    """How much better than the others at its task each attempt was, in the trainer's own measure.
    Zero means that nothing is learned from it."""
    middle, spread = fmean(rewards), pstdev(rewards)
    return [(one - middle) / spread if spread else 0.0 for one in rewards]


def save_groups(path: Path, groups: Sequence[Group]) -> None:
    write_whole(path, json.dumps([group.model_dump(mode="json") for group in groups]))


def write_whole(path: Path, text: str) -> None:
    """A crash leaves either the earlier file or this one, and never half of it."""
    unfinished = path.with_name(path.name + ".part")
    unfinished.write_text(text, encoding="utf-8")
    unfinished.replace(path)


def load_groups(path: Path, before_step: int) -> list[Group]:
    """After a crash the steps since the last checkpoint are done again."""
    found = [Group.model_validate(one) for one in json.loads(path.read_text())]
    return [group for group in found if group.step < before_step]
