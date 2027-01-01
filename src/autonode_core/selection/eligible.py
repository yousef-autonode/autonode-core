"""Which training methods the available evidence and permissions allow."""

from collections.abc import Sequence
from typing import Literal, Self

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract, Name
from autonode_core.contracts.records import Fields, Method
from autonode_core.policy.access import AccessPolicy, FieldPath, Use


class Recipe(Contract):
    """One way to make a candidate. Several stages run in order, each from the last one's model."""

    name: Name
    stages: tuple[Method, ...] = Field(min_length=1)
    settings: Fields = Field(default_factory=dict)
    # Practise also on harder versions of what the model still gets wrong.
    harder: bool = False
    # What a model that corrects itself sees: the note on this very request, or how similar ones
    # were handled before.
    notes: Literal["reviewer", "memory"] = "reviewer"
    # Who says what was wrong with a mistake that the model learns from.
    critique: Literal["expert", "teacher", "nobody"] = "expert"

    @property
    def kind(self) -> str:
        """The same for recipes that only differ in their settings."""
        return self.model_copy(update={"name": "", "settings": {}}).model_dump_json()

    @model_validator(mode="after")
    def _only_training(self) -> Self:
        if Method.BASELINE in self.stages:
            raise ValueError("the baseline is the incumbent, which is always compared")
        return self


class TeacherEvidence(Contract):
    # What the teacher would be shown.
    fields: tuple[FieldPath, ...] = Field(min_length=1)
    # Its gain over the incumbent on matched cases, as the lower end of the interval.
    proven_gain: float
    available: bool = True
    # Whether training can ask it how likely each word is, and not only for whole answers.
    word_by_word: bool = False


class CorrectionEvidence(Contract):
    # Corrections that a person or a verified result confirmed.
    verified: int = Field(ge=0)
    # The incumbent's gain when it sees them, as the lower end of the interval.
    proven_gain: float
    # Whether that could be found out at all.
    available: bool = True


class EnvironmentEvidence(Contract):
    # From verify_simulator, or a comparison with the real tools.
    reproduces_recordings: bool
    # Scoring twice, and by a second grader, gives the same result.
    grader_reliable: bool
    interactive: bool


class Supervision(Contract):
    """Everything there is to learn from."""

    demonstrations: int = Field(ge=0)
    minimum_demonstrations: int = Field(ge=1)
    # Whether the access policy allows training on every field the rows use.
    trained_fields: tuple[FieldPath, ...] = Field(min_length=1)
    teacher: TeacherEvidence | None = None
    corrections: CorrectionEvidence | None = None
    # The same for similar requests from before, instead of a note on the very request.
    memory: CorrectionEvidence | None = None
    environment: EnvironmentEvidence | None = None
    # Whether the workflow can make harder versions of a request.
    harder: bool = False


class Eligibility(Contract):
    recipes: tuple[Recipe, ...]
    # Each refused recipe with every reason, for the record.
    excluded: dict[Name, tuple[str, ...]]


def eligible(
    recipes: Sequence[Recipe], supervision: Supervision, access: AccessPolicy
) -> Eligibility:
    allowed, excluded = [], {}
    for recipe in recipes:
        reasons = tuple(
            dict.fromkeys(
                reason
                for stage in recipe.stages
                for reason in _obstacles(recipe, stage, supervision, access)
            )
        )
        if reasons:
            excluded[recipe.name] = reasons
        else:
            allowed.append(recipe)
    return Eligibility(recipes=tuple(allowed), excluded=excluded)


def _obstacles(
    recipe: Recipe, method: Method, supervision: Supervision, access: AccessPolicy
) -> list[str]:
    found = _denied(supervision.trained_fields, Use.TRAIN, access)
    teacher, corrections = supervision.teacher, supervision.corrections
    if recipe.notes == "memory":
        corrections = supervision.memory
    environment = supervision.environment
    match method:
        case Method.SFT | Method.EXPLAINED_CORRECTION | Method.PREFERENCE:
            if supervision.demonstrations < supervision.minimum_demonstrations:
                found.append(f"only {supervision.demonstrations} demonstrations")
            if method is Method.EXPLAINED_CORRECTION and recipe.critique == "teacher":
                if teacher is None or not teacher.available:
                    found.append("no teacher is available")
                else:
                    found += _denied(teacher.fields, Use.TEACHER, access)
        case Method.DISTILLATION | Method.TOKEN_DISTILLATION:
            if teacher is None or not teacher.available:
                found.append("no teacher is available")
            else:
                found += _denied(teacher.fields, Use.TEACHER, access)
                if teacher.proven_gain <= 0:
                    found.append("the teacher is not proven better than the incumbent")
                if method is Method.TOKEN_DISTILLATION and not teacher.word_by_word:
                    found.append("the teacher cannot be asked word by word")
        case Method.SELF_DISTILLATION:
            if corrections is None or corrections.verified < supervision.minimum_demonstrations:
                found.append("too few verified corrections")
            elif not corrections.available:
                found.append("it could not be tested whether corrections help")
            elif corrections.proven_gain <= 0:
                found.append("corrections are not proven to help")
        case Method.REINFORCEMENT:
            if environment is None or not environment.interactive:
                found.append("nothing to practise in")
            else:
                if not environment.reproduces_recordings:
                    found.append("the simulator does not match the recordings")
                if not environment.grader_reliable:
                    found.append("the grader is not reliable")
            if recipe.harder and not supervision.harder:
                found.append("this work has no way to make harder requests")
    return found


def _denied(fields: tuple[FieldPath, ...], use: Use, access: AccessPolicy) -> list[str]:
    return [f"no permission: {path} ({use})" for path in fields if not access.allows(path, use)]
