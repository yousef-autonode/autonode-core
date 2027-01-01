"""Sealed tests, each used for one cycle.

Someone who has no part in the training writes them and puts them in a folder outside the code. A
test must contain requests that are new in kind, not only in their details: written in sentences,
or about people, that neither training nor the choice between methods ever saw.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from pydantic import Field, JsonValue, model_validator

from autonode_core.contracts.base import Contract, Digest, Identifier, digest_of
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
    """Requests and kinds of request, as fingerprints. This is written down in places that sealed
    tests and customers' words must not reach."""

    requests: frozenset[Digest] = frozenset()
    groups: frozenset[Digest] = frozenset()

    def and_also(
        self, workflow: Workflow, cases: Iterable[Case], of_new_kinds: bool = True
    ) -> "Seen":
        found = list(cases)
        kinds = {group_mark(workflow, case) for case in found} if of_new_kinds else set()
        return Seen(
            requests=self.requests | {request_mark(workflow, case) for case in found},
            groups=self.groups | kinds,
        )

    def __or__(self, other: "Seen") -> "Seen":
        return Seen(requests=self.requests | other.requests, groups=self.groups | other.groups)


def request_mark(workflow: Workflow, case: Case) -> str:
    return digest_of(["request", *workflow.request_of(case)])


def group_mark(workflow: Workflow, case: Case) -> str:
    return digest_of(["kind", workflow.group_of(case)])


@dataclass(frozen=True)
class Spent:
    """What a test can no longer use."""

    # What every used test asked, by its name.
    tests: Mapping[str, Seen] = field(default_factory=dict)
    # Live tasks whose permission was withdrawn.
    withdrawn: frozenset[str] = frozenset()

    def by_others(self, name: str) -> Seen:
        """A test that was used counts as used under any other name too."""
        found = Seen()
        for other, seen in self.tests.items():
            found |= seen if other != name else Seen()
        return found


_NOTHING_SPENT = Spent()
# Shorter texts, such as a name or a date, are in many places by chance.
_TELLING = 24
_WORDS = 3
_SHORTEST_NAME = 5


def leaks(exam: CaseSets, shown: Iterable[str]) -> tuple[str, ...]:
    """The cases of a sealed test whose words or names appear in something that a model, a teacher
    or an expert gets to see. Run it over look-up material, practice and interview questions.

    A short sentence counts if it is there on its own. What is shorter still cannot be told from
    chance: see too_short_to_check."""
    parts = [part for text in shown for part in _parts(text)]
    plain, whole = f" {' '.join(parts)} ", set(parts)

    def seen(text: str) -> bool:
        return f" {text} " in plain if len(text) >= _TELLING else text in whole

    return tuple(
        case.case_id
        for cases in exam.sets.values()
        for case in cases
        if _named(case.case_id, plain) or any(map(seen, _told_by(case)))
    )


def _named(case_id: str, plain: str) -> bool:
    """A name such as 7 is in any text with a 7, so it says nothing."""
    name = _plain(case_id)
    return len(name) >= _SHORTEST_NAME and f" {name} " in plain


def too_short_to_check(exam: CaseSets) -> tuple[str, ...]:
    """The cases that leaks can only recognise by their name."""
    return tuple(
        case.case_id for cases in exam.sets.values() for case in cases if not _told_by(case)
    )


def _told_by(case: Case) -> list[str]:
    found = list[str]()
    if case.rubric is not None:
        found += _parts(case.rubric.reference)
        for criterion in case.rubric.criteria:
            found += _parts(criterion.text)
    waiting: list[JsonValue] = list(case.inputs.values())
    while waiting:
        value = waiting.pop()
        if isinstance(value, str):
            # A part is a leak as well.
            found += _parts(value)
        elif isinstance(value, dict):
            waiting += value.values()
        elif isinstance(value, list):
            waiting += value
    return [text for text in found if len(text) >= _TELLING or text.count(" ") >= _WORDS - 1]


def _parts(text: str) -> list[str]:
    return [_plain(part) for part in re.split(r"(?<=[.!?\u061f])\s+|\n+", text)]


def _plain(text: str) -> str:
    """Without case, signs, accents, vowel marks and lengthened letters."""
    spread = unicodedata.normalize("NFKD", text.casefold()).replace("\u0640", "")
    bare = "".join(one for one in spread if not unicodedata.combining(one))
    return " ".join(re.findall(r"\w+", bare))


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

    def shows(self, texts: Iterable[str]) -> bool:
        """Whether any of these gives away a sealed test. Ask before showing them to anybody."""
        texts = list(texts)
        return any(leaks(self.load(name), texts) for name in (self.VALIDATION, *self.names()))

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
        found = Seen()
        for name in (self.VALIDATION, *self.names()):
            found |= self.asks(name, workflow)
        return found

    def asks(self, name: str, workflow: Workflow) -> Seen:
        """Every request of a test, and the kinds that are new in it."""
        exam, found = self.load(name), Seen()
        for of, cases in exam.sets.items():
            found = found.and_also(workflow, cases, of_new_kinds=of in exam.unfamiliar)
        return found

    def usable(
        self, name: str, workflow: Workflow, learned: Seen, spent: Spent = _NOTHING_SPENT
    ) -> dict[str, tuple[Case, ...]]:
        """The cases without the few that happen to repeat a request seen elsewhere."""
        seen, exam = learned.and_also(workflow, self._chosen_on()), self.load(name)
        seen |= spent.by_others(name)
        return {
            of: tuple(
                case
                for case in cases
                if request_mark(workflow, case) not in seen.requests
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
        seen, used = learned.and_also(workflow, self._chosen_on()), spent.by_others(name)
        for of, chosen in self.usable(name, workflow, learned, spent).items():
            if len(chosen) < cases:
                found.append(f"{of} has {len(chosen)} of {cases} cases")
            if of not in exam.unfamiliar:
                continue
            kinds = Counter(group_mark(workflow, case) for case in chosen)
            if len(kinds) < groups:
                found.append(f"{of} has only {len(kinds)} of {groups} different kinds of request")
            known = len(kinds.keys() & seen.groups)
            if known:
                found.append(f"{known} kinds of request in {of} were seen before")
            again = len(kinds.keys() & used.groups)
            if again:
                found.append(f"{again} kinds of request in {of} were in a test that was used")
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
