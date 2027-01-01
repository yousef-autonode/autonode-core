"""The questions that turn one real decision into library records.

Experts often cannot list what they know, so they are asked about a decision they made, and then
what they would do if the facts were different. Each conversation is a function that asks and
returns records. It always asks the same after the same answers, so it can stop and go on at any
point by replaying them.
"""

import re
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import Field, JsonValue

from autonode_core.contracts.base import Contract, Digest, Identifier, Name, Timestamp, digest_of
from autonode_core.contracts.expertise import (
    Basis,
    ChangedFact,
    Confidence,
    Expertise,
    FieldName,
    Form,
    Hindsight,
    Link,
    Purpose,
)
from autonode_core.errors import ContractError
from autonode_core.library.shelf import LIBRARY


class Ask(StrEnum):
    TEXT = "text"
    NUMBER = "number"
    # One per line.
    LINES = "lines"
    # One per line, as name: value.
    FACTS = "facts"
    ONE = "one"
    SEVERAL = "several"
    # Not for the person: changed facts that a model suggests. The person answers each.
    SUGGESTION = "suggestion"


@dataclass(frozen=True)
class Question:
    text: str
    ask: Ask = Ask.TEXT
    choices: tuple[str, ...] = ()
    help: str = ""
    optional: bool = False
    # What the answer field holds at first.
    filled: str = ""
    # What belongs to the question and is shown above it, such as an answer to judge.
    shown: tuple[tuple[str, str], ...] = ()
    # A number that is asked for lies beyond the second of these, seen from the first. If both are
    # the same, it only has to be another one.
    beyond: tuple[float, float] | None = None

    def read(self, answer: JsonValue) -> JsonValue:
        """What a person typed or chose, checked. Problems are told in words for that person."""
        found: JsonValue
        if self.ask is Ask.SUGGESTION:
            return answer
        if self.ask is Ask.SEVERAL:
            found = [answer] if isinstance(answer, str) and answer else answer or []
            picked = found if isinstance(found, list) else [found]
            if any(one not in self.choices for one in picked):
                raise ContractError("unreadable_answer", "Please choose from the list.")
        elif self.ask is Ask.FACTS and isinstance(answer, dict):
            found = answer
        elif not isinstance(answer, str):
            raise ContractError("unreadable_answer", "Please answer in words.")
        elif self.ask is Ask.ONE:
            if answer and answer not in self.choices:
                raise ContractError("unreadable_answer", "Please choose from the list.")
            found = answer
        elif self.ask is Ask.NUMBER:
            found = _value(answer.strip())
            if isinstance(found, bool | str):
                raise ContractError("unreadable_answer", "Please give a number, such as 250.")
            if self.beyond and isinstance(found, int | float):
                seen_from, past = self.beyond
                if found == seen_from or (found - past) * (past - seen_from) < 0:
                    raise ContractError(
                        "unreadable_answer",
                        f"This cannot be {written(found)}. Please look at the numbers above again.",
                    )
            return found
        elif self.ask is Ask.LINES:
            found = [line.strip() for line in answer.splitlines() if line.strip()]
        elif self.ask is Ask.FACTS:
            found = read_facts(answer)
        else:
            found = answer.strip()
        if not found and not self.optional:
            raise ContractError("unreadable_answer", "Please answer this question to go on.")
        return found


def read_facts(text: str) -> dict[str, JsonValue]:
    found: dict[str, JsonValue] = {}
    for line in filter(None, (one.strip() for one in text.splitlines())):
        name, mark, value = line.partition(":")
        name, value = name.strip(), value.strip()
        if not (mark and name and value):
            raise ContractError(
                "unreadable_answer",
                f"Please write this as a name, a colon and a value: {line}",
            )
        if name in found:
            raise ContractError("unreadable_answer", f"{name} is there twice.")
        if len(name) > 200:
            raise ContractError("unreadable_answer", f"This name is too long: {name[:60]}...")
        found[name] = _value(value)
    return found


def _value(text: str) -> JsonValue:
    if text.lower() in ("yes", "no"):
        return text.lower() == "yes"
    # A number with a leading zero is a code or a phone number.
    if re.fullmatch(r"-?(0|[1-9]\d{0,14})", text):
        return int(text)
    if re.fullmatch(r"-?(0|[1-9]\d{0,14})\.\d{1,9}", text):
        return float(text)
    return text


def written(value: JsonValue) -> str:
    return {True: "yes", False: "no"}[value] if isinstance(value, bool) else str(value)


class Talk(StrEnum):
    DECISION = "decision"
    SECOND_OPINION = "second_opinion"
    COMPARISON = "comparison"
    # Only the decision on a case that is shown, to compare it with what the library says.
    CASE = "case"


class Setup(Contract):
    """What is settled before the first question."""

    talk: Talk
    talk_id: Identifier
    scope_id: Identifier
    task_family: Name
    opened_at: Timestamp
    # Items about one situation belong together.
    situation: Digest
    purpose: Purpose = Purpose.TRAIN
    task_id: Identifier | None = None
    # What is known of the case already, from the customer's system or the first expert.
    known: dict[str, JsonValue] = Field(default_factory=dict)
    # Which of these facts came from a captured request, and from which of its fields.
    taken_from: dict[str, FieldName] = Field(default_factory=dict)
    # If the work ends in one of a few ways. Otherwise the expert uses their own words.
    decisions: tuple[str, ...] = ()
    # For a second opinion: the item, its author and what was decided.
    first: tuple[Identifier, Identifier, str] | None = None
    # For a comparison, in the order shown. The expert is not told where they come from.
    answers: tuple[str, str] | None = None
    # How many facts are changed, at most.
    changed_facts: int = Field(default=5, ge=0)


@dataclass(frozen=True)
class Gathered:
    """The records that a conversation led to, and what they say about the first expert's item."""

    expertise: tuple[Expertise, ...]
    hindsight: Hindsight | None = None
    # These contradict each other until somebody settles it.
    disputed: tuple[str, ...] = ()


Conversation = Generator[Question, Any, Gathered]

YES, NO, NOT_SURE = "Yes", "No", "I am not sure"
_BASIS = {
    "A written policy says so": Basis.POLICY,
    "Everybody here does it this way": Basis.PRACTICE,
    "It is my own judgement": Basis.JUDGEMENT,
}
_CONFIDENCE = {
    "Sure": Confidence.SURE,
    "Fairly sure": Confidence.FAIRLY_SURE,
    "Not sure": Confidence.UNSURE,
}
TEACH, LOOK_UP = "Teach the assistant", "Let the assistant look it up"
_USES = {TEACH: Purpose.TRAIN, LOOK_UP: Purpose.LOOK_UP}
SAME, BOTH_FINE, ONE_RIGHT = (
    "It is the same decision",
    "They differ, and both are fine",
    "They differ, and only one can be right",
)
FIRST, SECOND = "Answer 1", "Answer 2"
BOTH_GOOD, BOTH_WRONG = "Both are good", "Both are wrong"


class _Notes:
    """Makes the records. Their names follow from the conversation, so saving twice is harmless."""

    def __init__(self, setup: Setup, author: str) -> None:
        self._setup, self._author = setup, author
        self._count = 0
        self.about: dict[str, Any] = {}

    def item(self, form: Form, statement: str, **more: Any) -> Expertise:
        setup = self._setup
        self._count += 1
        told = {
            "basis": Basis.JUDGEMENT,
            "confidence": Confidence.SURE,
            "sources": self.task(),
            **self.about,
            **more,
        }
        if setup.purpose is Purpose.TEST:
            told["uses"] = {Purpose.TEST}
        elif form is Form.FACT:
            told["uses"] = {Purpose.LOOK_UP}
        elif form is Form.OPEN_QUESTION:
            told["uses"] = set()
        told["taken_from"] = self._taken(told.get("known", {}))
        return Expertise(
            record_id=self.name(self._count),
            scope_id=setup.scope_id,
            provenance=LIBRARY,
            author=self._author,
            given_at=setup.opened_at,
            task_family=setup.task_family,
            situation=setup.situation,
            form=form,
            statement=statement,
            **told,
        )

    def _taken(self, known: Mapping[str, JsonValue]) -> dict[str, str]:
        """A fact still comes from the customer's system if the expert only gave it a new name."""
        setup, found = self._setup, {}
        for name, value in known.items():
            for fact, field in setup.taken_from.items():
                alike = len(_line(value)) > 3 and _line(value) == _line(setup.known[fact])
                if name == fact or alike:
                    found[name] = field
                    break
        return found

    def name(self, number: int) -> str:
        return digest_of([self._setup.talk_id, number])[7:39]

    def task(self) -> tuple[Link, ...]:
        if self._setup.task_id is None:
            return ()
        return (Link(record_type="task", record_id=self._setup.task_id),)


def _came_from(*items: Expertise | str) -> tuple[Link, ...]:
    names = [one if isinstance(one, str) else one.record_id for one in items]
    return tuple(Link(record_type="expertise", record_id=name) for name in names)


def _which(choices: Sequence[str], text: str, **more: Any) -> Question:
    return Question(text, Ask.ONE, tuple(choices), **more)


def _decided(setup: Setup, text: str, **more: Any) -> Question:
    """The decision itself, from the list if there is one."""
    return _which(setup.decisions, text, **more) if setup.decisions else Question(text, **more)


def _standing(setup: Setup) -> Generator[Question, Any, dict[str, Any]]:
    """What the decision rests on, and what it may be used for."""
    found: dict[str, Any] = {}
    basis = _BASIS[(yield _which(list(_BASIS), "Why is it done like this?"))]
    found["basis"] = basis
    if basis is Basis.POLICY:
        version = yield Question(
            "Which policy is it, and which version or date?",
            help="For example: refund policy, March 2026",
        )
        found["policy_version"] = "_".join(version.split())[:200]
    found["authority"] = yield Question(
        "Who may decide this?", optional=True, help="A role, such as team lead"
    )
    found["confidence"] = _CONFIDENCE[
        (yield _which(list(_CONFIDENCE), "How sure are you of this decision?"))
    ]
    if setup.purpose is not Purpose.TEST:
        uses = yield Question(
            "What may be done with your answers?",
            Ask.SEVERAL,
            tuple(_USES),
            help="Choose nothing to keep them only as a record.",
            optional=True,
        )
        found["uses"] = {_USES[one] for one in uses}
    return found


def _with_changed_facts(
    setup: Setup, known: Mapping[str, JsonValue], settled: Sequence[str], decision: str
) -> Generator[Question, Any, tuple[list[ChangedFact], list[str]]]:
    """Asks what would change the decision. Returns the answers, and the facts that stay open."""
    found: list[ChangedFact] = []
    unclear: list[str] = []
    order = [*(name for name in known if name in settled)]
    order += [name for name in known if name not in settled]
    for name in order[: setup.changed_facts]:
        now = written(known[name])
        alike = yield _which(
            (YES, NO, NOT_SURE),
            f"If “{name}” had not been “{now}”, would you still have decided the same?",
            help="Everything else stays as it was.",
        )
        if alike == NOT_SURE:
            unclear.append(name)
            continue
        if alike == YES:
            found.append(
                ChangedFact(
                    fact=name, before=known[name], decision=decision, changes_the_decision=False
                )
            )
            continue
        value = known[name]
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if number:
            after = yield Question(
                f"From which “{name}” on would you decide otherwise? Give the first such number.",
                Ask.NUMBER,
                help=f"It was: {now}",
                beyond=(float(now), float(now)),
            )
        else:
            after = yield Question(
                f"What would “{name}” have to be for another decision?", help=f"It was: {now}"
            )
            after = _value(after)
        found.append((yield from _changed(setup, name, value, after, decision, number)))
    facts = tuple((name, _line(value)) for name, value in known.items())
    wanted = yield Question(decision, Ask.SUGGESTION, shown=facts)
    for suggested in wanted or []:
        name, after = str(suggested[0]), suggested[1]
        if any((one.fact, one.after) == (name, after) for one in found):
            continue
        found.append((yield from _changed(setup, name, known.get(name), after, decision)))
    return found, unclear


def _changed(
    setup: Setup,
    name: str,
    before: JsonValue,
    after: JsonValue,
    decision: str,
    boundary: bool = False,
) -> Generator[Question, Any, ChangedFact]:
    what = yield _decided(
        setup,
        f"Suppose “{name}” had been “{written(after)}”. What would you have done?",
        help=f"Before, you decided: {decision}",
    )
    same = (
        what == decision
        if setup.decisions
        else (yield _which((YES, NO), "Is that another decision than before?")) == NO
    )
    why = "" if same else (yield Question("Why?", optional=True))
    until, beyond = None, False
    if boundary and not same:
        until, beyond = yield from _how_far(name, before, after)
    return ChangedFact(
        fact=name,
        before=before,
        after=after,
        decision=what,
        changes_the_decision=not same,
        boundary=boundary and not same,
        until=until,
        holds_beyond=beyond,
        reason=why,
    )


def _how_far(
    name: str, before: JsonValue, after: JsonValue
) -> Generator[Question, Any, tuple[JsonValue, bool]]:
    """Many rules end somewhere, such as at the amount from which on somebody else decides."""
    assert isinstance(before, int | float) and isinstance(after, int | float)
    larger = after > before
    way, last = ("larger", "largest") if larger else ("smaller", "smallest")
    always = yield _which(
        (YES, NO, NOT_SURE),
        f"Is that so for every “{name}” that is {way} than {written(after)}?",
        help="Everything else stays as it was.",
    )
    if always != NO:
        return None, always == YES
    until = yield Question(
        f"What is the {last} “{name}” for which it is so?",
        Ask.NUMBER,
        help=f"It starts at {written(after)}.",
        beyond=(float(before), float(after)),
    )
    return until, False


def _opening(setup: Setup) -> Generator[Question, Any, dict[str, JsonValue]]:
    filled = "\n".join(f"{name}: {_line(value)}" for name, value in setup.known.items())
    known = yield Question(
        "What did you know at that moment?",
        Ask.FACTS,
        help="One fact on each line, as a name, a colon and a value. For example: amount: 120. "
        "Leave out what came out only later.",
        filled=filled,
    )
    return dict(known)


def _line(value: JsonValue) -> str:
    return " ".join(written(value).split())


def about_a_decision(setup: Setup, author: str) -> Conversation:
    notes, found = _Notes(setup, author), list[Expertise]()
    if setup.task_id is None:
        case = yield Question(
            "Think of one real case that you decided. What was it about?",
            help="One or two sentences. A case that was not easy teaches the most.",
        )
    else:
        case = ""
    known = yield from _opening(setup)
    decision = yield _decided(setup, "What did you decide?")
    settled = yield Question("Which of these facts settled it?", Ask.SEVERAL, tuple(known))
    reason = yield Question("Why was that the right decision?")
    changed, unclear = yield from _with_changed_facts(setup, known, settled, decision)
    other = yield Question(
        "What else could somebody reasonably have done?", optional=True, help="Or leave it empty."
    )
    against = (yield Question("Why did you not do that?")) if other else ""
    wrong = yield Question(
        "What would somebody new to this work easily get wrong here?",
        optional=True,
        help="Or leave it empty.",
    )
    because, repair = "", ""
    if wrong:
        because = yield Question("Why is that wrong?")
        repair = yield Question("What should they do instead?")
    rule = yield Question("Which rule did you follow? Say it in one sentence.", optional=True)
    exceptions = (
        (yield Question("When does this rule not hold?", Ask.LINES, optional=True)) if rule else []
    )
    looked_up = yield Question(
        "Did you need something that changes from time to time, such as a price or a contact?",
        Ask.FACTS,
        optional=True,
        help="One on each line, as a name, a colon and a value. Or leave it empty.",
    )
    notes.about = yield from _standing(setup)
    later = yield Question(
        "Did something come out later that you could not know then?",
        optional=True,
        help="It is kept apart, and never used to teach. Or leave it empty.",
    )

    first = notes.item(
        Form.DECISION,
        decision,
        evidence=tuple(settled),
        reason=reason,
        rejected=other,
        changed=tuple(changed),
        case=case,
        known=known,
    )
    found.append(first)
    here = {"sources": _came_from(first), "known": first.known}
    if other:
        found.append(notes.item(Form.COMPARISON, decision, rejected=other, reason=against, **here))
    if wrong:
        found.append(notes.item(Form.MISTAKE, repair, rejected=wrong, reason=because, **here))
    sources = {"sources": _came_from(first)}
    if rule:
        general = notes.item(
            Form.RULE, rule, reason=reason, exceptions=tuple(exceptions), **sources
        )
        found.append(general)
        found += [
            notes.item(Form.EXCEPTION, one, reason=rule, sources=_came_from(general))
            for one in exceptions
        ]
    found += [
        notes.item(Form.FACT, f"{name}: {written(value)}", known={name: value}, **sources)
        for name, value in looked_up.items()
    ]
    found += [
        notes.item(Form.OPEN_QUESTION, f"Does “{name}” change the decision?", **here)
        for name in unclear
    ]
    hindsight = None
    if later:
        hindsight = Hindsight(
            record_id=notes.name(0),
            scope_id=setup.scope_id,
            provenance=LIBRARY,
            expertise_id=first.record_id,
            author=author,
            result=later,
        )
    return Gathered(tuple(found), hindsight)


def second_opinion(setup: Setup, author: str) -> Conversation:
    """Another expert decides the same case, and only then sees what the first one decided."""
    assert setup.first is not None
    item, _, theirs = setup.first
    notes = _Notes(setup, author)
    shown = tuple((name, _line(value)) for name, value in setup.known.items())
    decision = yield _decided(setup, "This is all that was known. What would you do?", shown=shown)
    settled = yield Question("Which of these facts settle it?", Ask.SEVERAL, tuple(setup.known))
    reason = yield Question("Why is that the right decision?")
    alike = yield _which(
        (SAME, BOTH_FINE, ONE_RIGHT),
        "Another expert decided this case too. How do the two decisions compare?",
        shown=(("Your decision", decision), ("The other decision", theirs)),
    )
    notes.about = yield from _standing(setup)
    mine = notes.item(
        Form.DECISION, decision, evidence=tuple(settled), reason=reason, known=setup.known
    )
    if alike != ONE_RIGHT:
        return Gathered((mine,))
    question = notes.item(
        Form.OPEN_QUESTION,
        f"Which holds: “{theirs}” or “{decision}”?",
        known=setup.known,
        sources=_came_from(item, mine),
    )
    return Gathered((mine, question), disputed=(item, mine.record_id))


def comparison(setup: Setup, author: str) -> Conversation:
    """Which of two answers is better, and why."""
    assert setup.answers is not None
    notes, (one, two) = _Notes(setup, author), setup.answers
    shown = tuple((name, _line(value)) for name, value in setup.known.items())
    better = yield _which(
        (FIRST, SECOND, BOTH_GOOD, BOTH_WRONG),
        "Which answer is better?",
        shown=(*shown, (FIRST, one), (SECOND, two)),
    )
    if better == BOTH_GOOD:
        return Gathered(())
    if better == BOTH_WRONG:
        reason = yield Question("What is wrong with them?")
        right = yield Question("What is the right answer?")
        pairs = [(Form.MISTAKE, right, one), (Form.MISTAKE, right, two)]
    else:
        reason = yield Question("What makes it better?", help="Name what matters for the work.")
        pairs = [(Form.COMPARISON, *((one, two) if better == FIRST else (two, one)))]
    notes.about = yield from _standing(setup)
    return Gathered(
        tuple(
            notes.item(form, right, rejected=wrong, reason=reason, known=setup.known)
            for form, right, wrong in pairs
        )
    )


def one_case(setup: Setup, author: str) -> Conversation:
    """A short one: what would you do here? Nothing says that it may have been asked before."""
    shown = tuple((name, _line(value)) for name, value in setup.known.items())
    decision = yield _decided(setup, "What would you do here?", shown=shown)
    settled = yield Question("Which of these facts settle it?", Ask.SEVERAL, tuple(setup.known))
    reason = yield Question("Why?", optional=True)
    sure = yield _which(list(_CONFIDENCE), "How sure are you?")
    notes = _Notes(setup, author)
    return Gathered(
        (
            notes.item(
                Form.DECISION,
                decision,
                evidence=tuple(settled),
                reason=reason,
                known=setup.known,
                confidence=_CONFIDENCE[sure],
            ),
        )
    )


_TALKS: dict[Talk, Callable[[Setup, str], Conversation]] = {
    Talk.DECISION: about_a_decision,
    Talk.SECOND_OPINION: second_opinion,
    Talk.COMPARISON: comparison,
    Talk.CASE: one_case,
}


def replay(
    setup: Setup, author: str, answers: Sequence[JsonValue]
) -> tuple[Question | None, Gathered | None]:
    """The next question after these answers, or what the whole conversation led to."""
    talk = _TALKS[setup.talk](setup, author)
    try:
        question = next(talk)
        for answer in answers:
            question = talk.send(answer)
    except StopIteration as done:
        return None, done.value
    return question, None
