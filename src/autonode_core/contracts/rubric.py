"""What a good answer to one task contains, point by point, as a person wrote it down."""

from datetime import date
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract, Identifier, Name

# How every serious error in a rubric is called in scores and pass marks.
SERIOUS_ERROR = "serious_error"


class Kind(StrEnum):
    # Miss one and the task has failed, whatever else is right.
    MUST = "must"
    SUPPORTING = "supporting"
    # Happens or not, and costs points if it does.
    PENALTY = "penalty"
    # Would cause real harm.
    SERIOUS = "serious"


class FigureCheck(Contract):
    """A program looks for this figure in the answer, written out or as in "15.2 million".

    Without it the criterion is not met. With it a judge still decides, because a figure can also
    be there to be denied or as one of several guesses."""

    check: Literal["figure"] = "figure"
    value: float
    tolerance: float = Field(default=0, ge=0)
    # The figure counts only in a sentence with one of these. Without any, it may stand anywhere,
    # also in a list of guesses.
    near: tuple[str, ...] = ()


class FieldCheck(Contract):
    """A program reads this figure from the field that the answer has to give it in. Unlike a
    figure in a sentence, it cannot be denied there, or be one of several guesses."""

    check: Literal["field"] = "field"
    field: Name
    value: float
    tolerance: float = Field(default=0, ge=0)
    # Such as "million", "%" or "days".
    unit: str = ""
    currency: str = Field(default="", pattern=r"^([A-Z]{3})?$")
    as_of: date | None = None


class WordsCheck(Contract):
    """A program looks for one of these as whole words, such as a name, a date or a reference.
    Without them the criterion is not met. With them a judge still decides."""

    check: Literal["words"] = "words"
    any_of: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _not_blank(self) -> Self:
        if not all(words.strip() for words in self.any_of):
            raise ValueError("blank words are in every answer")
        return self


class Criterion(Contract):
    name: Name
    kind: Kind
    # One statement that is true of an answer or not, with the right fact in it.
    text: str = Field(min_length=1)
    points: int = 0
    # Where in the documents it follows from.
    evidence: str = ""
    # Rules out answers that cannot meet it, before a judge is asked.
    check: FigureCheck | FieldCheck | WordsCheck | None = Field(default=None, discriminator="check")

    @property
    def wanted(self) -> bool:
        return self.kind in (Kind.MUST, Kind.SUPPORTING)

    @property
    def decisive(self) -> bool:
        return self.kind in (Kind.MUST, Kind.SERIOUS)

    @model_validator(mode="after")
    def _points_fit_the_kind(self) -> Self:
        fits = {
            Kind.MUST: self.points > 0,
            Kind.SUPPORTING: self.points > 0,
            Kind.PENALTY: self.points < 0,
            Kind.SERIOUS: self.points == 0,
        }
        if not fits[self.kind]:
            raise ValueError(
                f"{self.name}: must and supporting add points, a penalty takes some away, and a"
                " serious error has none because it fails the task"
            )
        return self


class Rubric(Contract):
    version: int = Field(default=1, ge=1)
    author: Identifier
    # A model that wrote any of it. Nothing is trained on such a rubric.
    drafted_by: Identifier | None = None
    # A full answer as the author would give it. It has to pass its own rubric.
    reference: str = Field(min_length=1)
    criteria: tuple[Criterion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _can_be_failed(self) -> Self:
        names = [criterion.name for criterion in self.criteria]
        if len(set(names)) != len(names):
            raise ValueError("two criteria have the same name")
        if not any(criterion.kind is Kind.MUST for criterion in self.criteria):
            raise ValueError("at least one criterion must be a must")
        return self

    @property
    def most(self) -> int:
        return sum(criterion.points for criterion in self.criteria if criterion.wanted)


class Finding(Contract):
    """Whether one criterion is true of one answer, and why."""

    criterion: Name
    # None if nobody can tell. A person should look.
    met: bool | None
    reason: str = ""
    # The judge's name, "program" or "person".
    by: Identifier
    # What it added to the answer's points or took away, and what it could have.
    earned: int = 0
    worth: int = 0
