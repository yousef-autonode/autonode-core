"""Sealed tests, each used for one cycle.

Someone who has no part in the training writes them and puts them in a folder outside the code. A
test must contain requests that are new in kind, not only in their details: written in sentences,
or about people, that neither training nor the choice between methods ever saw.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.environments import Case
from autonode_core.errors import ContractError
from autonode_core.loop.workflow import Workflow


class CaseSets(Contract):
    """Cases for measuring, in named sets."""

    written_by: Identifier
    sets: dict[Identifier, tuple[Case, ...]] = Field(min_length=1)
    # The sets whose requests are new in kind.
    unfamiliar: tuple[Identifier, ...] = Field(min_length=1)
    # The live task behind a case, by case, for tests made from live work.
    origins: dict[Identifier, Identifier] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sets_exist(self) -> Self:
        if set(self.unfamiliar) - self.sets.keys():
            raise ValueError("unfamiliar names a set that is not there")
        for name, cases in self.sets.items():
            if len({case.case_id for case in cases}) != len(cases) or not cases:
                raise ValueError(f"{name} is empty or repeats a case")
        return self


class Seen(Contract):
    """What training and choosing have seen so far."""

    requests: frozenset[tuple[str, ...]] = frozenset()
    groups: frozenset[str] = frozenset()

    def and_also(self, workflow: Workflow, cases: Iterable[Case]) -> "Seen":
        found = list(cases)
        return Seen(
            requests=self.requests | {workflow.request_of(case) for case in found},
            groups=self.groups | {workflow.group_of(case) for case in found},
        )


@dataclass(frozen=True)
class Spent:
    """What a test can no longer use."""

    # The requests of every test that was used, by its name.
    tests: Mapping[str, frozenset[tuple[str, ...]]] = field(default_factory=dict)
    # Live tasks whose permission was withdrawn.
    withdrawn: frozenset[str] = frozenset()


_NOTHING_SPENT = Spent()


class Exams:
    """The folder with the tests, one file each, and what the selector may look at."""

    VALIDATION = "validation"

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loaded: dict[str, CaseSets] = {}

    def load(self, name: str) -> CaseSets:
        if name not in self._loaded:
            path = self._path(name)
            if not path.is_file():
                raise ContractError("no_such_exam", f"there is no {path.name} in {self._folder}")
            self._loaded[name] = CaseSets.model_validate_json(path.read_text(encoding="utf-8"))
        return self._loaded[name]

    @property
    def validation(self) -> CaseSets:
        return self.load(self.VALIDATION)

    def names(self) -> tuple[str, ...]:
        found = sorted(path.stem for path in self._folder.glob("*.json"))
        return tuple(name for name in found if name != self.VALIDATION)

    def add(self, name: str, sets: CaseSets) -> None:
        path = self._path(name)
        if path.exists():
            raise ContractError("exam_exists", f"{name} is never changed once it is there")
        self._folder.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        unfinished.write_text(sets.model_dump_json(), encoding="utf-8")
        unfinished.replace(path)

    def kept(self, workflow: Workflow) -> Seen:
        """Every request in any set, and every kind that must stay new. None may be learned from."""
        requests: set[tuple[str, ...]] = set()
        groups: set[str] = set()
        for name in (self.VALIDATION, *self.names()):
            for of, cases in self.load(name).sets.items():
                requests |= {workflow.request_of(case) for case in cases}
                if of in self.load(name).unfamiliar:
                    groups |= {workflow.group_of(case) for case in cases}
        return Seen(requests=frozenset(requests), groups=frozenset(groups))

    def usable(
        self, name: str, workflow: Workflow, learned: Seen, spent: Spent = _NOTHING_SPENT
    ) -> dict[str, tuple[Case, ...]]:
        """The cases without the few that happen to repeat a request seen elsewhere."""
        seen, exam = learned.and_also(workflow, self._chosen_on()).requests, self.load(name)
        # A test that was used counts as used under any other name too.
        for other, requests in spent.tests.items():
            seen |= requests if other != name else frozenset()
        return {
            of: tuple(
                case
                for case in cases
                if workflow.request_of(case) not in seen
                and exam.origins.get(case.case_id) not in spent.withdrawn
            )
            for of, cases in exam.sets.items()
        }

    def problems(
        self,
        name: str,
        workflow: Workflow,
        learned: Seen,
        cases: int,
        groups: int,
        spent: Spent = _NOTHING_SPENT,
    ) -> tuple[str, ...]:
        """Why this test would prove too little."""
        exam, found = self.load(name), []
        seen = learned.and_also(workflow, self._chosen_on())
        for of, chosen in self.usable(name, workflow, learned, spent).items():
            if len(chosen) < cases:
                found.append(f"{of} has {len(chosen)} of {cases} cases")
            if of not in exam.unfamiliar:
                continue
            kinds = Counter(workflow.group_of(case) for case in chosen)
            if len(kinds) < groups:
                found.append(f"{of} has only {len(kinds)} of {groups} different kinds of request")
            known = len(kinds.keys() & seen.groups)
            if known:
                found.append(f"{known} kinds of request in {of} were seen before")
        return tuple(found)

    def _chosen_on(self) -> list[Case]:
        return [case for cases in self.validation.sets.values() for case in cases]

    def together(self, name: str, of: str, workflow: Workflow) -> dict[str, str]:
        """Which cases of a set are solved or missed together, by case."""
        sets = self.load(name)
        by = workflow.group_of if of in sets.unfamiliar else (lambda case: case.family)
        return {case.case_id: by(case) for case in sets.sets[of]}

    def _path(self, name: str) -> Path:
        return self._folder / f"{name}.json"


def reserved(group: str, share: float, salt: str) -> bool:
    """Whether live requests of this kind are kept for tests, and never learned from."""
    drawn = int(digest_of([salt, group]).removeprefix("sha256:")[:16], 16) / 2**64
    return drawn < share
