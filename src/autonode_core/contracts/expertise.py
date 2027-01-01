"""What people know about their work, as lasting records that belong to no model.

A statement is not true because somebody made it. Where it stands is kept beside it, and only what
a named person approved may teach a model. What was learned after a decision has a record of its
own, so that a model is never taught with hindsight.
"""

from collections.abc import Callable
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from autonode_core.contracts.base import (
    SORTED,
    Contract,
    Digest,
    Identifier,
    Name,
    Timestamp,
    digest_of,
)
from autonode_core.contracts.records import Record

# Named in the expert's own words and language.
Facts = dict[Annotated[str, Field(min_length=1, max_length=200)], JsonValue]

# As an access policy names it, such as input.message.
FieldName = Annotated[str, Field(pattern=r"^input\.[a-z][a-z0-9_]*$")]


class Form(StrEnum):
    DECISION = "decision"
    RULE = "rule"
    EXCEPTION = "exception"
    # Which of two answers is better.
    COMPARISON = "comparison"
    # What is wrong with an answer, why, and the repair.
    MISTAKE = "mistake"
    # Something that changes, such as a price or a name. It is looked up and never trained.
    FACT = "fact"
    # What two experts do not agree on. Nobody averages it away.
    OPEN_QUESTION = "open_question"


class Basis(StrEnum):
    """One person's preference must never quietly become a rule of the company."""

    POLICY = "policy"
    PRACTICE = "established_practice"
    JUDGEMENT = "individual_judgement"


class Confidence(StrEnum):
    SURE = "sure"
    FAIRLY_SURE = "fairly_sure"
    UNSURE = "unsure"


class Purpose(StrEnum):
    TRAIN = "train"
    LOOK_UP = "look_up"
    TEST = "test"


class Status(StrEnum):
    CAPTURED = "captured"
    VERIFIED = "verified"
    APPROVED = "approved"
    DISPUTED = "disputed"
    SUPERSEDED = "superseded"
    WITHDRAWN = "withdrawn"


class Change(StrEnum):
    """Why something no longer holds. Each calls for another response."""

    NEW_FACT = "new_fact"
    NEW_POLICY = "new_policy"
    WRONG = "wrong_expertise"
    PERMISSION_WITHDRAWN = "permission_withdrawn"
    SAFETY = "safety_rule"


class ChangedFact(Contract):
    """The same case with one thing different, and what the expert says then."""

    fact: str = Field(min_length=1)
    before: JsonValue = None
    after: JsonValue = None
    decision: str = Field(min_length=1)
    # Whether the expert would decide otherwise than before.
    changes_the_decision: bool
    # A number from which on the decision is another, seen from the case itself.
    boundary: bool = False
    # How far beyond it the new decision holds: to this number, or for every one. If neither is
    # said, nothing is known beyond the boundary.
    until: JsonValue = None
    holds_beyond: bool = False
    reason: str = ""

    @model_validator(mode="after")
    def _has_a_direction(self) -> Self:
        if not self.boundary:
            if self.until is not None or self.holds_beyond:
                raise ValueError("only a boundary has something beyond it")
            return self
        numbers = [
            float(one)
            for one in (self.before, self.after, self.until)
            if isinstance(one, int | float) and not isinstance(one, bool)
        ]
        if len(numbers) != (2 if self.until is None else 3):
            raise ValueError("a boundary lies between numbers")
        if numbers[0] == numbers[1]:
            raise ValueError("a boundary is not the case itself")
        if self.until is not None and (numbers[2] - numbers[1]) * (numbers[1] - numbers[0]) < 0:
            raise ValueError("what lies beyond a boundary is on the far side of the case")
        return self


class Link(Contract):
    """Where an item comes from."""

    record_type: Literal["task", "event", "correction", "expertise"]
    record_id: Identifier


class Expertise(Record):
    """One thing that an expert said, with what it rests on."""

    record_type: Literal["expertise"] = "expertise"
    schema_version: Literal[1] = 1
    author: Identifier
    given_at: Timestamp
    task_family: Name
    # The version of the customer's own policy that applied.
    policy_version: Identifier | None = None
    # Items about one situation belong together, and never end up on both sides of a test.
    situation: Identifier | None = None
    form: Form
    basis: Basis
    confidence: Confidence
    # The decision, rule, fact or question itself.
    statement: str = Field(min_length=1)
    # What settled it.
    evidence: tuple[str, ...] = ()
    rejected: str = ""
    reason: str = ""
    exceptions: tuple[str, ...] = ()
    changed: tuple[ChangedFact, ...] = ()
    # Who may decide this.
    authority: str = ""
    # What the case was about, in the expert's words.
    case: str = ""
    # The facts as they were known when it was decided.
    known: Facts = Field(default_factory=dict)
    # Which of these facts came from the customer's system, and from which field. That field's
    # permission goes with them.
    taken_from: dict[str, FieldName] = Field(default_factory=dict)
    uses: Annotated[frozenset[Purpose], SORTED] = frozenset()
    sources: tuple[Link, ...] = ()
    # Set on a later revision: why the earlier one no longer holds.
    change: Change | None = None

    @model_validator(mode="after")
    def _hangs_together(self) -> Self:
        if Purpose.TEST in self.uses and len(self.uses) > 1:
            raise ValueError("what a test uses may not be used for anything else")
        if self.form is Form.FACT and Purpose.TRAIN in self.uses:
            raise ValueError("facts change, so they are looked up and not trained")
        # Marked for tests, it is only kept from everybody else.
        if self.form is Form.OPEN_QUESTION and self.uses - {Purpose.TEST}:
            raise ValueError("an open question cannot be used before it is settled")
        if self.basis is Basis.POLICY and self.policy_version is None:
            raise ValueError("policy needs the version of the policy")
        if self.form in (Form.COMPARISON, Form.MISTAKE) and not (self.rejected and self.reason):
            raise ValueError("say what was rejected, and why")
        if self.taken_from.keys() - self.known.keys():
            raise ValueError("taken_from names a fact that is not known")
        if (self.change is None) != (self.supersedes is None):
            raise ValueError("a later revision says why, and a first one has nothing to change")
        return self

    def references(self) -> list[tuple[str, str]]:
        return [(link.record_type, link.record_id) for link in self.sources]

    def policy_fields(self) -> dict[str, JsonValue]:
        told: dict[str, JsonValue] = {
            "expertise.statement": self.statement,
            "expertise.evidence": list(self.evidence),
            "expertise.rejected": self.rejected,
            "expertise.reason": self.reason,
            "expertise.exceptions": list(self.exceptions),
            "expertise.changed": [
                one.model_dump(mode="json")
                for one in self.changed
                if one.fact not in self.taken_from
            ],
            "expertise.case": self.case,
            "expertise.known": {n: v for n, v in self.known.items() if n not in self.taken_from},
        }
        for fact, field in self.taken_from.items():
            told[field] = {
                "known": self.known[fact],
                "changed": [
                    one.model_dump(mode="json") for one in self.changed if one.fact == fact
                ],
            }
        return {name: value for name, value in told.items() if value}

    def only(self, allowed: Callable[[str], bool]) -> "Expertise":
        """Without the facts whose field may not be used for this, and what was said of them."""
        out = {fact for fact, field in self.taken_from.items() if not allowed(field)}
        if not out:
            return self
        return self.model_copy(
            update={
                "known": {name: value for name, value in self.known.items() if name not in out},
                "changed": tuple(one for one in self.changed if one.fact not in out),
                "evidence": tuple(one for one in self.evidence if one not in out),
                "taken_from": {n: f for n, f in self.taken_from.items() if n not in out},
            }
        )


class Hindsight(Record):
    """What came out later. Kept apart, because nobody knew it when the decision was made."""

    record_type: Literal["hindsight"] = "hindsight"
    schema_version: Literal[1] = 1
    expertise_id: Identifier
    author: Identifier
    facts: Facts = Field(default_factory=dict)
    result: str = ""
    # Whether the decision was sound with what was known then, in a reviewer's words.
    review: str = ""

    def references(self) -> list[tuple[str, str]]:
        return [("expertise", self.expertise_id)]

    def policy_fields(self) -> dict[str, JsonValue]:
        told: dict[str, JsonValue] = {
            "hindsight.facts": self.facts,
            "hindsight.result": self.result,
            "hindsight.review": self.review,
        }
        return {name: value for name, value in told.items() if value}


class StatusChange(Record):
    """Where an item stands from now on, who says so, and why. Nothing is overwritten."""

    record_type: Literal["status_change"] = "status_change"
    schema_version: Literal[1] = 1
    expertise_id: Identifier
    # Counts the changes of one item, so two people cannot both change it from the same state.
    number: int = Field(ge=1)
    status: Status
    by: Identifier
    reason: str = Field(min_length=1)
    change: Change | None = None
    # The reason can give a test away, so it is as closed as the item.
    about_test: bool = False

    @model_validator(mode="after")
    def _can_be_said(self) -> Self:
        if self.status in (Status.CAPTURED, Status.SUPERSEDED):
            raise ValueError(f"{self.status} follows from the records and is not declared")
        if (self.status is Status.WITHDRAWN) != (self.change is not None):
            raise ValueError("a withdrawal says what changed, and nothing else does")
        return self

    def retry_key(self) -> str:
        return digest_of([self.expertise_id, self.number])

    def references(self) -> list[tuple[str, str]]:
        return [("expertise", self.expertise_id)]


class MadeKind(StrEnum):
    EXAMPLE = "example"
    PREFERENCE = "preference"
    RUBRIC = "rubric"
    PRACTICE_TASK = "practice_task"
    STEP_CHECK = "step_check"
    PERMISSION = "permission"
    TEST = "test"


class Made(Record):
    """Something that was made from the library: an example, a rubric, a test."""

    record_type: Literal["made"] = "made"
    schema_version: Literal[1] = 1
    kind: MadeKind
    # Of its content, which is kept with the other material.
    content: Digest
    label: Identifier
    expertise_ids: tuple[Identifier, ...] = Field(min_length=1)

    def retry_key(self) -> str:
        return digest_of([self.kind, self.content, sorted(self.expertise_ids)])

    def references(self) -> list[tuple[str, str]]:
        return [("expertise", one) for one in self.expertise_ids]
