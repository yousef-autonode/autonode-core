"""Conversations with experts that can stop and go on, until their records are in the library."""

import json
import os
import re
import secrets
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from autonode_core.contracts.base import Contract, Identifier, digest_of, utc_now
from autonode_core.contracts.expertise import Change, Form, Purpose, Status
from autonode_core.contracts.records import Revocation, Task
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.library.interview import Ask, Gathered, Question, Setup, Talk, replay, written
from autonode_core.library.shelf import declare, items
from autonode_core.models import Decoding, Engine, EngineError
from autonode_core.policy.access import Role
from autonode_core.store import Session
from autonode_core.store.standing import Item, asked_about

# From the known facts and the decision to other values that might change it.
Suggest = Callable[[Mapping[str, str], str], Sequence[tuple[str, JsonValue]]]
# Whether any of these texts shows a sealed test.
Sealed = Callable[[Iterable[str]], bool]


class Draft(Contract):
    setup: Setup
    # Nobody has taken it yet if this is None.
    author: Identifier | None = None
    answers: tuple[JsonValue, ...] = ()


class Interviews:
    def __init__(
        self,
        reader: Session,
        folder: Path,
        task_family: str,
        decisions: Sequence[str] = (),
        suggest: Suggest | None = None,
        sealed: Sealed = lambda texts: False,
        held_out: float = 0.0,
        changed_facts: int = 5,
    ) -> None:
        """held_out is the share of situations that are kept for tests. Which ones follows from
        the situation, and is noted when a situation is first talked about, so everything about one
        case is on the same side even if the share changes later."""
        self._reader, self._folder, self._family = reader, folder, task_family
        self._decisions, self._suggest, self._sealed = tuple(decisions), suggest, sealed
        self._held_out, self._changed_facts = held_out, changed_facts
        # One for each conversation. A model that suggests facts is slow, and only the person who
        # waits for it should wait.
        self._locks: dict[str, threading.RLock] = {}
        self._lock = threading.RLock()
        self.remove_withdrawn()

    # Opening a conversation

    def about_a_decision(self, author: str, source_ref: str | None = None) -> str:
        """source_ref is the number of a request in the customer's system that Core captured."""
        if source_ref is None:
            return self._open(author, Talk.DECISION, digest_of(["talk", secrets.token_hex(16)]))
        about = self._request(source_ref)
        return self._open(author, Talk.DECISION, self._situation(about["known"], about), **about)

    def _request(self, source_ref: str) -> dict[str, Any]:
        """What was captured of a request, and where each fact comes from."""
        for task in self._reader.all(Task):
            if task.source_ref == source_ref and task.task_family == self._family:
                if task.record_id in self._revoked():
                    break
                known = {name: value for name, value in task.inputs.items() if value is not None}
                return {
                    "task_id": task.record_id,
                    "known": known,
                    "taken_from": {name: f"input.{name}" for name in known},
                }
        raise ContractError("unknown_request", f"There is no request {source_ref}.")

    def _revoked(self) -> set[str]:
        return {one.task_id for one in self._reader.all(Revocation)}

    def _situation(self, known: Mapping[str, JsonValue], about: Mapping[str, Any]) -> str:
        """One case has one name, in whichever kind of conversation it comes up."""
        task_id = about.get("task_id")
        return digest_of(["task", task_id] if task_id else ["known", dict(known)])

    def second_opinion(self, author: str, item_id: str) -> str:
        first = items(self._reader).get(item_id)
        if first is None or first not in self.for_second_opinion(author):
            raise ContractError("not_open", "This decision needs no second opinion from you.")
        one = first.expertise
        task_id = next((s.record_id for s in one.sources if s.record_type == "task"), None)
        return self._open(
            author,
            Talk.SECOND_OPINION,
            one.situation or digest_of(["item", item_id]),
            purpose=Purpose.TRAIN,
            known=one.known,
            taken_from=one.taken_from,
            task_id=task_id,
            first=(item_id, one.author, one.statement),
        )

    def offer_comparison(
        self,
        known: Mapping[str, JsonValue],
        answers: tuple[str, str],
        source_ref: str | None = None,
    ) -> str:
        """Two answers to one request, for the next expert who has time. Returns the talk's name.

        They are shown in an order that says nothing, and without where they come from."""
        about = self._request(source_ref) if source_ref else {"known": dict(known)}
        if int(digest_of(sorted(answers))[-1], 16) % 2:
            answers = answers[1], answers[0]
        situation = self._situation(known, about)
        return self._open(None, Talk.COMPARISON, situation, answers=answers, **about)

    def offer_case(
        self,
        known: Mapping[str, JsonValue],
        purpose: Purpose,
        author: str | None = None,
        source_ref: str | None = None,
    ) -> str:
        """A case to decide, without the long conversation. Given to the same author twice, it
        shows how often a person agrees with themselves. Given to two, whether they agree.

        With the number of a captured request, its facts are used instead of known."""
        about = self._request(source_ref) if source_ref else {"known": dict(known)}
        if purpose is Purpose.TEST and any(
            Purpose.TEST not in one.expertise.uses
            and same_case(one.expertise.known, about["known"])
            for one in items(self._reader).values()
            if one.status is not Status.WITHDRAWN
        ):
            raise ContractError("taught_already", "This case, or nearly, is in the library.")
        situation = self._situation(known, about)
        return self._open(author, Talk.CASE, situation, purpose=purpose, **about)

    def _open(self, author: str | None, talk: Talk, situation: str, **about: object) -> str:
        kept_for = self._side(situation, about.get("purpose"))
        setup = Setup.model_validate(
            {
                "talk": talk,
                "talk_id": secrets.token_hex(16),
                "scope_id": self._reader.policy.scope_id,
                "task_family": self._family,
                "opened_at": utc_now(),
                "situation": situation,
                "decisions": self._decisions,
                "changed_facts": self._changed_facts,
                **about,
                "purpose": kept_for,
            }
        )
        texts = [*map(written, setup.known.values()), *(setup.answers or ())]
        if self._sealed(texts):
            raise PolicyViolation("sealed", "This case is kept for a test and cannot be discussed.")
        self._save(Draft(setup=setup, author=author))
        return setup.talk_id

    def _side(self, situation: str, wanted: Any = None) -> Purpose:
        """Whether a situation is for tests. Settled once, and kept without the situation itself."""
        with self._lock:
            path = self._folder / "sides" / "sides.json"
            known = json.loads(path.read_text()) if path.exists() else {}
            if situation not in known:
                share = int(situation[7:23], 16) / 16**16
                drawn = Purpose.TEST if share < self._held_out else Purpose.TRAIN
                known[situation] = str(wanted or drawn)
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                unfinished = path.with_suffix(".part")
                unfinished.write_text(json.dumps(known))
                unfinished.replace(path)
            side = Purpose(known[situation])
            if wanted is not None and wanted is not side:
                raise ContractError(
                    "test_and_practice", "This case is kept for the other use already."
                )
            return side

    def remove_withdrawn(self) -> None:
        """Deletes unfinished conversations about requests, or items, that lost permission."""
        revoked, shelf = self._revoked(), items(self._reader)
        for path in self._folder.glob("*.json"):
            try:
                setup = Draft.model_validate_json(path.read_text(encoding="utf-8")).setup
            except FileNotFoundError:
                continue
            first = shelf.get(setup.first[0]) if setup.first else None
            if setup.task_id in revoked or (first and first.status is Status.WITHDRAWN):
                path.unlink(missing_ok=True)

    # Going on with one

    def _turn(self, talk_id: str) -> threading.RLock:
        with self._lock:
            return self._locks.setdefault(talk_id, threading.RLock())

    def ask(self, talk_id: str, author: str) -> Question | None:
        """The next question, or None once the records only wait to be confirmed."""
        with self._turn(talk_id):
            return self._next(self._load(talk_id, author))[0]

    def answer(self, talk_id: str, author: str, answer: JsonValue, number: int) -> None:
        """number is how many answers came before, so a page that is sent twice does no harm.
        Whoever answers first has the conversation from then on."""
        with self._turn(talk_id):
            draft = self._load(talk_id, author)
            question, _ = self._next(draft)
            if question is None or number != len(draft.answers):
                return
            self._save(
                draft.model_copy(update={"answers": (*draft.answers, question.read(answer))})
            )

    def back(self, talk_id: str, author: str) -> None:
        """Takes the last answer back. What a model suggested is asked for again."""
        with self._turn(talk_id):
            draft = self._load(talk_id, author)
            kept = draft.answers
            while kept and self._asks(draft, kept[:-1]) is Ask.SUGGESTION:
                kept = kept[:-1]
            self._save(draft.model_copy(update={"answers": kept[:-1]}))

    def _asks(self, draft: Draft, answers: Sequence[JsonValue]) -> Ask | None:
        question, _ = replay(draft.setup, draft.author or "", answers)
        return question.ask if question else None

    def number(self, talk_id: str, author: str) -> int:
        return len(self._load(talk_id, author).answers)

    def gathered(self, talk_id: str, author: str) -> Gathered | None:
        """The records as they will be saved, once every question has an answer."""
        with self._turn(talk_id):
            return self._next(self._load(talk_id, author))[1]

    def finish(self, talk_id: str, author: str) -> Gathered:
        """The expert confirms. Safe to repeat after a crash, until it has worked."""
        with self._turn(talk_id):
            draft = self._load(talk_id, author)
            _, found = self._next(draft)
            if found is None:
                raise ContractError("unfinished", "There are still questions to answer.")
            for record in found.expertise:
                self._reader.append(record)
            if found.hindsight:
                self._reader.append(found.hindsight)
            shelf = items(self._reader)
            for name in found.disputed:
                if shelf[name].status not in (Status.DISPUTED, Status.SUPERSEDED, Status.WITHDRAWN):
                    declare(self._reader, name, Status.DISPUTED, f"{author} decided otherwise")
            self._path(talk_id).unlink()
            return found

    def drop(self, talk_id: str, author: str) -> None:
        with self._turn(talk_id):
            if author != self._stored(talk_id).author:
                raise PolicyViolation("not_yours", "You have not begun this one.")
            self._path(talk_id).unlink()

    def _next(self, draft: Draft) -> tuple[Question | None, Gathered | None]:
        assert draft.author is not None
        question, found = replay(draft.setup, draft.author, draft.answers)
        if question is None or question.ask is not Ask.SUGGESTION:
            return question, found
        wanted = self._suggested(dict(question.shown), question.text)
        draft = draft.model_copy(update={"answers": (*draft.answers, wanted)})
        # Kept, because the questions that follow depend on it.
        self._save(draft)
        return self._next(draft)

    def _suggested(self, known: Mapping[str, str], decision: str) -> JsonValue:
        if self._suggest is None:
            return []
        found = list(self._suggest(known, decision))[: self._changed_facts]
        if self._sealed(f"{name}: {written(value)}" for name, value in found):
            return []
        return [[name, value] for name, value in found]

    # What there is to do

    def open_talks(self, author: str) -> dict[str, Draft]:
        """Those this person began, and those that wait for anybody."""
        self.remove_withdrawn()
        found = (
            Draft.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self._folder.glob("*.json"))
        )
        return {
            one.setup.talk_id: one
            for one in found
            if one.author in (None, author) and one.setup.task_family == self._family
        }

    def for_second_opinion(self, author: str) -> list[Item]:
        """Decisions by others that nobody else has looked at. Tests are not among them."""
        shelf = [one for one in items(self._reader).values() if self._decision(one)]
        authors: dict[str | None, set[str]] = {}
        for one in shelf:
            authors.setdefault(one.expertise.situation, set()).add(one.expertise.author)
        return [
            one
            for one in shelf
            if one.status in (Status.CAPTURED, Status.VERIFIED, Status.APPROVED)
            and authors[one.expertise.situation] == {one.expertise.author} != {author}
        ]

    def _decision(self, item: Item) -> bool:
        one = item.expertise
        return one.form is Form.DECISION and one.task_family == self._family

    def _path(self, talk_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", talk_id):
            raise ContractError("unknown_talk", "There is no such conversation.")
        return self._folder / f"{talk_id}.json"

    def _stored(self, talk_id: str) -> Draft:
        self.remove_withdrawn()
        path = self._path(talk_id)
        if not path.is_file():
            raise ContractError("unknown_talk", "There is no such conversation, or it is finished.")
        return Draft.model_validate_json(path.read_text(encoding="utf-8"))

    def _load(self, talk_id: str, author: str) -> Draft:
        """Looking at one does not take it. Only an answer is saved with the author."""
        draft = self._stored(talk_id)
        if draft.author is None:
            draft = draft.model_copy(update={"author": author})
        if draft.author != author:
            raise PolicyViolation("not_yours", "Somebody else is answering this one.")
        return draft

    def _save(self, draft: Draft) -> None:
        """Answers can hold customer data, so nobody else on this machine may read them."""
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self._path(draft.setup.talk_id)
        unfinished = path.with_suffix(".part")
        with os.fdopen(
            os.open(unfinished, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8"
        ) as file:
            file.write(draft.model_dump_json())
        unfinished.replace(path)


def same_case(one: Mapping[str, JsonValue], other: Mapping[str, JsonValue]) -> bool:
    """Whether one of them only says a little more about the case than the other. An item about a
    single fact is about many cases."""
    fewer, more = sorted(
        ({n: written(v).casefold() for n, v in k.items()} for k in (one, other)), key=len
    )
    return 2 * len(fewer) > len(more) and fewer.items() <= more.items()


def open_questions(session: Session) -> list[tuple[Item, list[Item]]]:
    """What experts disagree on, with the items on either side, until somebody settles it."""
    shelf, found = items(session), []
    for one in shelf.values():
        sides = [
            shelf[link.record_id]
            for link in one.expertise.sources
            if link.record_type == "expertise" and link.record_id in shelf
        ]
        if one.expertise.form is Form.OPEN_QUESTION and one.status is Status.CAPTURED:
            found.append((one, sides if len(sides) > 1 else []))
    return found


SUGGESTING = (
    "You help to find out what an expert's decision depends on. You get the facts of one case and "
    "the decision. Change one fact at a time to another realistic value that might lead to another "
    'decision. Answer only with a JSON list of at most {count} pairs, such as [["amount", 900]].'
)


def suggest_with(engine: Engine, count: int = 3) -> Suggest:
    """A model only proposes what to ask. The expert answers every question."""

    def suggest(known: Mapping[str, str], decision: str) -> Sequence[tuple[str, JsonValue]]:
        facts = "\n".join(f"{name}: {value}" for name, value in known.items())
        asked = [
            {"role": "system", "content": SUGGESTING.format(count=count)},
            {"role": "user", "content": f"Facts:\n{facts}\n\nDecision: {decision}"},
        ]
        try:
            text = engine.generate(asked, [], Decoding(max_tokens=300)).text
            told = json.loads(text[text.index("[") : text.rindex("]") + 1])
        except (EngineError, ValueError):
            return []
        return [
            (one[0], one[1])
            for one in told
            if isinstance(one, list)
            and len(one) == 2
            and isinstance(one[0], str)
            and one[0].strip()
            and isinstance(one[1], str | int | float)
        ][:count]

    return suggest


def settle(session: Session, question_id: str, holds: Iterable[str], reason: str) -> None:
    """An approver who is on neither side says which of the disputed items hold: one, or both if
    they belong to different situations. What holds here but is part of another open question
    waits for that one too. Safe to repeat."""
    if session.identity.role is not Role.APPROVER:
        raise PolicyViolation("role_denied", "only an approver settles a question")
    asked = next((one for one in open_questions(session) if one[0].record_id == question_id), None)
    if asked is None:
        raise ContractError("not_open", "This question is settled already.")
    question, sides = asked
    holds = set(holds)
    if holds - {one.record_id for one in sides} or (sides and not holds):
        raise ContractError("unreadable_answer", "Please say which of the two holds.")
    if session.identity.name in {one.expertise.author for one in sides}:
        raise PolicyViolation("own_word", "Somebody who took no side has to settle this.")
    elsewhere = asked_about(items(session), but=question_id)
    for one in sides:
        if one.status in (Status.SUPERSEDED, Status.WITHDRAWN):
            continue
        if one.record_id in holds:
            if one.status is Status.DISPUTED and one.record_id not in elsewhere:
                declare(session, one.record_id, Status.VERIFIED, reason)
        else:
            declare(session, one.record_id, Status.WITHDRAWN, reason, Change.WRONG)
    declare(session, question.record_id, Status.VERIFIED, reason)
