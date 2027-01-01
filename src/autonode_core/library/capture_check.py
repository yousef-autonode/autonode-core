"""Whether the library predicts what an expert decides next.

Some decisions are kept apart for tests, split by situation. A system that has only the records
decides the same cases. The share it gets right is compared with the same system without the
records, and with how often the expert gives the same answer twice. A person judges separately if
the hidden decisions are sound: only approved ones count here.
"""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from pydantic import JsonValue

from autonode_core.contracts.base import digest_of
from autonode_core.contracts.expertise import (
    Basis,
    Confidence,
    Expertise,
    Form,
    Link,
    Purpose,
    Status,
)
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.library.interview import written
from autonode_core.library.interviews import same_case
from autonode_core.library.recall import (
    Contradiction,
    Recaller,
    Records,
    Said,
    contradictions,
    same_words,
)
from autonode_core.library.shelf import LIBRARY, declare, items, usable
from autonode_core.models import Decoding, Engine
from autonode_core.policy.access import Role
from autonode_core.store import Session

# From records to something that decides with their help.
System = Callable[[Sequence[Expertise]], Recaller]
Same = Callable[[str, str], bool]


@dataclass(frozen=True)
class Missed:
    """A hidden decision that the records do not lead to."""

    item: str
    expert_said: str
    # None if the records left it open.
    records_said: str | None
    # What settled it for the expert, so that the next interview can ask about these.
    settled_by: tuple[str, ...]


@dataclass(frozen=True)
class Tally:
    right: int = 0
    wrong: int = 0
    left_open: int = 0

    @property
    def share_right(self) -> float | None:
        total = self.right + self.wrong + self.left_open
        return self.right / total if total else None


@dataclass(frozen=True)
class CaptureReport:
    with_records: Tally
    without_records: Tally
    # How often a person gave the same answer to the same case again, and how often two people
    # gave the same one, each with the number of pairs. No system can be expected to do better.
    with_themselves: tuple[float, int] | None
    between_people: tuple[float, int] | None
    # Rare decisions are where a library is worth most, and an overall share hides them.
    by_decision: Mapping[str, Tally]
    missed: tuple[Missed, ...]
    contradictions: tuple[Contradiction, ...]
    # Hidden cases that were left out: also in what is taught, or experts do not agree on them.
    repeated: int = 0
    disagreed: int = 0
    # Missed cases by the facts that settled them.
    ask_about: Mapping[str, int] = field(default_factory=dict)


def check_capture(
    session: Session, task_family: str, system: System = Records, same: Same = same_words
) -> CaptureReport:
    """session has to be an evaluator's, since nobody else may see the hidden decisions."""
    if session.identity.role is not Role.EVALUATOR:
        raise PolicyViolation("role_denied", "only an evaluator sees hidden decisions")
    taught = {
        one.record_id: one.expertise
        for purpose in (Purpose.TRAIN, Purpose.LOOK_UP)
        for one in usable(session, purpose, task_family)
    }
    hidden: dict[str, list[Expertise]] = {}
    for kept in usable(session, Purpose.TEST, task_family):
        decided = kept.expertise
        if decided.form is Form.DECISION:
            hidden.setdefault(decided.situation or decided.record_id, []).append(decided)
    if not hidden:
        raise ContractError("no_hidden_decisions", "keep some situations apart for this test")

    cases, repeated, disagreed = list[Expertise](), 0, 0
    for answers in hidden.values():
        firsts = {answer.author: answer for answer in reversed(answers)}
        first, *others = firsts.values()
        if any(same_case(one.known, first.known) for one in taught.values()):
            repeated += 1
        elif not all(same(first.statement, other.statement) for other in others):
            disagreed += 1
        else:
            cases.append(first)
    records = list(taught.values())
    told = [system(records).decide(one.known) for one in cases]
    plain = [system(()).decide(one.known) for one in cases]
    missed = tuple(
        Missed(one.record_id, one.statement, said.decision, one.evidence)
        for one, said in zip(cases, told, strict=True)
        if said.decision is None or not same(said.decision, one.statement)
    )
    pairs = [pair for answers in hidden.values() for pair in combinations(answers, 2)]
    by_decision: dict[str, list[int]] = {}
    for number, one in enumerate(cases):
        wording = next((known for known in by_decision if same(known, one.statement)), None)
        by_decision.setdefault(wording or one.statement, []).append(number)
    return CaptureReport(
        with_records=_tally(cases, told, same),
        without_records=_tally(cases, plain, same),
        with_themselves=_agreement([p for p in pairs if p[0].author == p[1].author], same),
        between_people=_agreement([p for p in pairs if p[0].author != p[1].author], same),
        by_decision={
            decision: _tally([cases[n] for n in which], [told[n] for n in which], same)
            for decision, which in by_decision.items()
        },
        missed=missed,
        contradictions=tuple(contradictions(records, same)),
        repeated=repeated,
        disagreed=disagreed,
        ask_about=dict(Counter(f for one in missed for f in one.settled_by).most_common()),
    )


def _tally(cases: Sequence[Expertise], told: Sequence[Said], same: Same) -> Tally:
    right = wrong = 0
    for one, said in zip(cases, told, strict=True):
        if said.decision is not None:
            fits = same(said.decision, one.statement)
            right, wrong = right + fits, wrong + (not fits)
    return Tally(right, wrong, len(cases) - right - wrong)


def _agreement(
    pairs: Sequence[tuple[Expertise, Expertise]], same: Same
) -> tuple[float, int] | None:
    if not pairs:
        return None
    return sum(same(a.statement, b.statement) for a, b in pairs) / len(pairs), len(pairs)


def raise_questions(session: Session, found: Sequence[Contradiction]) -> list[Expertise]:
    """Makes an open question of each contradiction, for an approver to settle. Until then neither
    side teaches anything. Safe to repeat."""
    shelf, asked = items(session), []
    for one in found:
        if any(name not in shelf for name in one.items):
            raise ContractError("not_found", f"one of {', '.join(one.items)}")
        if any(shelf[name].status in (Status.SUPERSEDED, Status.WITHDRAWN) for name in one.items):
            continue
        name = digest_of(["contradiction", sorted(one.items)])[7:39]
        if name not in shelf:
            about = shelf[one.items[1]].expertise
            question = Expertise(
                record_id=name,
                scope_id=session.policy.scope_id,
                provenance=LIBRARY,
                author="capture_check",
                given_at=about.given_at,
                task_family=about.task_family,
                situation=about.situation,
                form=Form.OPEN_QUESTION,
                basis=Basis.JUDGEMENT,
                confidence=Confidence.UNSURE,
                statement=f"Which holds: “{one.decisions[0]}” or “{one.decisions[1]}”?",
                known=one.known,
                sources=tuple(Link(record_type="expertise", record_id=n) for n in one.items),
            )
            session.append(question)
            asked.append(question)
        elif shelf[name].status is not Status.CAPTURED:
            # It was settled before.
            continue
        for side in one.items:
            if items(session)[side].status is not Status.DISPUTED:
                declare(session, side, Status.DISPUTED, "it contradicts another decision")
    return asked


_TASK = (
    "You decide cases the way the experts of one company do. "
    "{records}Answer only with JSON: "
    '{{"decision": one of {decisions}, or "unknown" if you cannot tell, "why": a short reason}}.'
)


def with_model(
    engine: Engine, decisions: Sequence[str], decoding: Decoding | None = None
) -> System:
    """The system is a model that reads the records. Without records it is the baseline."""

    def system(records: Sequence[Expertise]) -> Recaller:
        told = json.dumps([_spoken(one) for one in records], ensure_ascii=False)
        about = f"This is what the experts said:\n{told}\n" if records else ""
        opening = _TASK.format(records=about, decisions=json.dumps(list(decisions)))
        return _Model(engine, opening, tuple(decisions), decoding or Decoding(max_tokens=300))

    return system


@dataclass(frozen=True)
class _Model:
    engine: Engine
    opening: str
    decisions: tuple[str, ...]
    decoding: Decoding

    def decide(self, known: Mapping[str, JsonValue]) -> Said:
        facts = "\n".join(f"{name}: {written(value)}" for name, value in known.items())
        asked = [
            {"role": "system", "content": self.opening},
            {"role": "user", "content": facts},
        ]
        text = self.engine.generate(asked, [], self.decoding).text
        try:
            told: Any = json.loads(text[text.index("{") : text.rindex("}") + 1])
            decision, why = str(told["decision"]), str(told.get("why", ""))
        except (ValueError, KeyError, TypeError):
            return Said(None, "the answer could not be read")
        found = next((one for one in self.decisions if same_words(one, decision)), None)
        return Said(found, why)


def _spoken(one: Expertise) -> dict[str, Any]:
    """What a model is told of an item: what was said, and not by whom."""
    told = one.model_dump(
        mode="json",
        include={
            "form",
            "statement",
            "case",
            "known",
            "evidence",
            "reason",
            "rejected",
            "exceptions",
        },
    )
    told["changed"] = [
        {
            "fact": c.fact,
            "then": c.after,
            "decision": c.decision,
            **({"from there on": True} if c.holds_beyond else {}),
            **({"up to": c.until} if c.until is not None else {}),
        }
        if c.changes_the_decision
        else {"fact": c.fact, "decision": "the same"}
        for c in one.changed
    ]
    return {name: value for name, value in told.items() if value}
