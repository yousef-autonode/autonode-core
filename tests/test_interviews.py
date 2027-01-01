"""From a decision to library records, without an engineer."""

import re
import threading
from collections.abc import Callable, Iterator
from datetime import timedelta
from html import unescape
from http.client import HTTPConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from conftest import identity
from test_library import People as Sessions

from autonode_core.cli import main
from autonode_core.contracts import (
    Basis,
    Change,
    Confidence,
    Expertise,
    Form,
    Hindsight,
    Purpose,
    Revocation,
    Status,
    Task,
)
from autonode_core.contracts.base import utc_now
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.library import (
    Ask,
    Interviews,
    People,
    Website,
    declare,
    items,
    open_questions,
    settle,
    suggest_with,
    usable,
)
from autonode_core.library.shelf import LIBRARY
from autonode_core.models import EngineError, Generation
from autonode_core.policy import AccessPolicy, Use
from autonode_core.store import Ledger
from autonode_testbench.full_cycle import Desk

FAMILY = "helpdesk_request"
# The start of each question, and what this expert says to it.
SAID: dict[str, Any] = {
    "Think of one real case": "Somebody asked for a new laptop.",
    "What did you know": "age of laptop: 2\nmanager agreed: yes\nphone: 0123",
    "What did you decide": "refuse",
    "Which of these facts": ["age of laptop"],
    "Why was that": "Laptops last four years.",
    "If “age of laptop”": "No",
    "From which “age of laptop”": "5",
    "Suppose “age of laptop”": "order one",
    "Is that so for every “age of laptop” that is larger": "Yes",
    "Is that another decision": "Yes",
    "Why?": "It is due.",
    "If “manager agreed”": "Yes",
    "If “phone”": "I am not sure",
    "What else could": "Order one anyway.",
    "Why did you not": "The budget is for old ones.",
    "What would somebody new": "Asking the manager again.",
    "Why is that wrong": "It changes nothing.",
    "What should they": "Explain the four years.",
    "Which rule": "A laptop is replaced after four years.",
    "When does this rule": "It is broken.\nIt was stolen.",
    "Did you need": "price of a laptop: 900",
    "Why is it done": "A written policy says so",
    "Which policy": "hardware policy 2026",
    "Who may decide": "service desk",
    "How sure": "Fairly sure",
    "What may be done": ["Teach the assistant", "Let the assistant look it up"],
    "Did something come out": "The laptop broke a week later.",
}


def say(told: dict[str, Any], text: str) -> Any:
    [found] = [answer for start, answer in told.items() if text.startswith(start)]
    return found


def talk_through(talks: Interviews, talk: str, who: str, told: dict[str, Any]) -> list[str]:
    asked = []
    while (question := talks.ask(talk, who)) is not None:
        asked.append(question.text)
        talks.answer(talk, who, say(told, question.text), talks.number(talk, who))
    return asked


@pytest.fixture
def people(ledger: Ledger, policy: AccessPolicy) -> Sessions:
    return Sessions(ledger, policy)


@pytest.fixture
def talks(people: Sessions, tmp_path: Path) -> Interviews:
    return Interviews(people.reader, tmp_path / "talks", FAMILY)


def test_one_decision_gives_a_record_for_everything_that_was_said(
    people: Sessions, talks: Interviews
) -> None:
    talk = talks.about_a_decision("sara")
    asked = talk_through(talks, talk, "sara", SAID)
    assert len(asked) == len(SAID) == len(set(asked))
    assert not people.reader.all(Expertise)
    talks.finish(talk, "sara")
    found = people.evaluator.all(Expertise)
    by_form: dict[Form, list[Expertise]] = {}
    for one in found:
        by_form.setdefault(one.form, []).append(one)
        assert one.author == "sara" and one.policy_version == "hardware_policy_2026"
        assert (one.basis, one.confidence) == (Basis.POLICY, Confidence.FAIRLY_SURE)
    [decision] = by_form[Form.DECISION]
    assert decision.statement == "refuse" and decision.evidence == ("age of laptop",)
    assert decision.known["age of laptop"] == 2 and decision.known["manager agreed"] is True
    # A number that starts with zero is a code.
    assert decision.known["phone"] == "0123"
    first, second = decision.changed
    assert first.holds_beyond and first.until is None
    assert (first.before, first.after, first.decision, first.reason) == (
        2,
        5,
        "order one",
        "It is due.",
    )
    assert first.changes_the_decision and not second.changes_the_decision
    [rule] = by_form[Form.RULE]
    assert [one.statement for one in by_form[Form.EXCEPTION]] == list(rule.exceptions)
    assert by_form[Form.COMPARISON][0].rejected == "Order one anyway."
    assert by_form[Form.MISTAKE][0].statement == "Explain the four years."
    [fact] = by_form[Form.FACT]
    assert fact.uses == {Purpose.LOOK_UP} and fact.known == {"price of a laptop": 900}
    # What the expert was not sure of is asked, not guessed.
    [question] = by_form[Form.OPEN_QUESTION]
    assert "phone" in question.statement and not question.uses
    [later] = people.evaluator.all(Hindsight)
    assert later.expertise_id == decision.record_id and "broke" in later.result
    assert "week later" not in "".join(one.model_dump_json() for one in found)
    assert {one.situation for one in found} == {decision.situation}
    with pytest.raises(ContractError, match="unknown_talk"):
        talks.ask(talk, "sara")


def test_a_conversation_stops_and_goes_on_and_is_saved_once(
    people: Sessions, talks: Interviews, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    talk = talks.about_a_decision("sara")
    talks.answer(talk, "sara", "A case.", 0)
    # The same page sent twice, and an answer that cannot be read.
    talks.answer(talk, "sara", "A case.", 0)
    with pytest.raises(ContractError, match="a colon"):
        talks.answer(talk, "sara", "no facts", 1)
    with pytest.raises(ContractError, match="answer this question"):
        talks.answer(talk, "sara", "", 1)
    with pytest.raises(PolicyViolation, match="not_yours"):
        talks.ask(talk, "omar")
    with pytest.raises(ContractError, match="unfinished"):
        talks.finish(talk, "sara")
    assert talks.number(talk, "sara") == 1
    talks.back(talk, "sara")
    # After a restart.
    talks = Interviews(people.reader, tmp_path / "talks", FAMILY)
    assert list(talks.open_talks("sara")) == [talk] and not talks.open_talks("omar")
    talk_through(talks, talk, "sara", SAID)
    [kept] = (tmp_path / "talks").glob("*.json")
    assert kept.stat().st_mode & 0o077 == 0
    # A crash halfway through saving.
    append, calls = type(people.reader).append, []

    def breaks(self: Any, record: Any) -> Any:
        calls.append(record)
        if len(calls) == 4:
            raise OSError("no more space")
        return append(self, record)

    with monkeypatch.context() as patch:
        patch.setattr(type(people.reader), "append", breaks)
        with pytest.raises(OSError):
            talks.finish(talk, "sara")
    saved = talks.finish(talk, "sara")
    assert len(people.evaluator.all(Expertise)) == len(saved.expertise)
    for wrong in ("../people", "x", ""):
        with pytest.raises(ContractError, match="unknown_talk"):
            talks.ask(wrong, "sara")


class Model:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def generate(self, messages: Any, tools: Any, decoding: Any) -> Generation:
        if self.text is None:
            raise EngineError("down", "no server")
        assert "age of laptop: 2" in messages[1]["content"]
        return Generation(self.text, (), "stop", 1, 1, 1.0)


def test_a_model_may_suggest_changes_but_only_the_expert_answers(
    people: Sessions, tmp_path: Path
) -> None:
    extra = {"Suppose “manager agreed”": "ask the manager"}
    for text, expected in (
        ('Sure: [["manager agreed", "no"], ["x"], 3]', True),
        ("I cannot do that", False),
        (None, False),
    ):
        talks = Interviews(
            people.reader, tmp_path / "talks", FAMILY, suggest=suggest_with(Model(text))
        )
        talk = talks.about_a_decision("sara")
        asked = talk_through(talks, talk, "sara", SAID | extra)
        assert ("Suppose “manager agreed” had been “no”. What would you have done?" in asked) is (
            expected
        )
        talks.finish(talk, "sara")
    [one, *_] = people.evaluator.all(Expertise)
    assert one.changed[-1].decision == "ask the manager"
    # Going back over a suggestion asks for it again.
    talks = Interviews(
        people.reader,
        tmp_path / "talks",
        FAMILY,
        suggest=suggest_with(Model('[["manager agreed", "no"]]')),
    )
    talk = talks.about_a_decision("sara")
    while not (question := talks.ask(talk, "sara")).text.startswith("Suppose “manager"):  # type: ignore[union-attr]
        answer = say(SAID, question.text)  # type: ignore[union-attr]
        talks.answer(talk, "sara", answer, talks.number(talk, "sara"))
    talks.back(talk, "sara")
    again = talks.ask(talk, "sara")
    assert again is not None and again.ask is Ask.ONE and "phone" in again.text


OTHER = {
    "This is all that was known": "order one",
    "Which of these facts": ["manager agreed"],
    "Why is that": "The manager pays.",
    "Another expert": "They differ, and only one can be right",
    "Why is it done": "Everybody here does it this way",
    "Who may decide": "",
    "How sure": "Sure",
    "What may be done": ["Teach the assistant"],
}


def test_experts_who_disagree_make_a_question_that_a_third_person_settles(
    people: Sessions, talks: Interviews
) -> None:
    talk = talks.about_a_decision("sara")
    talk_through(talks, talk, "sara", SAID)
    [first, *more] = talks.finish(talk, "sara").expertise
    for one in (first, *more):
        if one.form is not Form.OPEN_QUESTION:
            declare(people.lead, one.record_id, Status.VERIFIED, "seen")
            declare(people.head, one.record_id, Status.APPROVED, "yes")
    assert len(usable(people.curator, Purpose.TRAIN)) == 6
    assert not talks.for_second_opinion("sara")
    [waiting] = talks.for_second_opinion("omar")
    talk = talks.second_opinion("omar", waiting.record_id)
    question = talks.ask(talk, "omar")
    # The other decision is shown only after their own.
    assert question is not None and "refuse" not in repr(question)
    talk_through(talks, talk, "omar", OTHER)
    mine, asked = talks.finish(talk, "omar").expertise
    shelf = items(people.evaluator)
    assert shelf[first.record_id].status is shelf[mine.record_id].status is Status.DISPUTED
    # Until it is settled, nothing that came from the disputed decision teaches either.
    assert not usable(people.curator, Purpose.TRAIN) and not talks.for_second_opinion("ali")
    found = {one.record_id: sides for one, sides in open_questions(people.head)}
    assert [one.record_id for one in found[asked.record_id]] == [first.record_id, mine.record_id]
    with pytest.raises(PolicyViolation, match="role_denied"):
        settle(people.reader, asked.record_id, [mine.record_id], "x")
    with pytest.raises(ContractError, match="which of the two"):
        settle(people.head, asked.record_id, [], "x")
    settle(people.head, asked.record_id, [mine.record_id], "Policy changed last year.")
    shelf = items(people.evaluator)
    assert shelf[first.record_id].ended is Change.WRONG
    assert shelf[mine.record_id].status is Status.VERIFIED
    assert asked.record_id not in {one.record_id for one, _ in open_questions(people.head)}
    declare(people.head, mine.record_id, Status.APPROVED, "yes")
    assert [one.expertise for one in usable(people.curator, Purpose.TRAIN)] == [mine]


def test_nobody_settles_their_own_dispute(people: Sessions, talks: Interviews) -> None:
    talk = talks.about_a_decision("team_lead")
    talk_through(talks, talk, "team_lead", SAID)
    [first, *_] = talks.finish(talk, "team_lead").expertise
    talk = talks.second_opinion("omar", first.record_id)
    talk_through(talks, talk, "omar", OTHER)
    *_, asked = talks.finish(talk, "omar").expertise
    with pytest.raises(PolicyViolation, match="own_word"):
        settle(people.lead, asked.record_id, [first.record_id], "I am right")


def test_two_answers_are_compared_without_saying_whose_they_are(
    people: Sessions, talks: Interviews
) -> None:
    told = {
        "What makes it": "It gives the reason.",
        "What is wrong": "No reason.",
        "What is the right": "Explain.",
        **OTHER,
    }
    orders = set()
    for number in range(12):
        pair = f"Refused {number}.", f"Refused {number}, it is too new."
        talk = talks.offer_comparison({"request": f"laptop {number}"}, pair)
        assert talks.open_talks("sara").keys() == {talk}
        question = talks.ask(talk, "sara")
        # Looking at it does not take it, and nobody can delete it for the others.
        assert question is not None and talks.open_talks("omar").keys() == {talk}
        with pytest.raises(PolicyViolation, match="not_yours"):
            talks.drop(talk, "omar")
        shown = dict(question.shown)
        better = next(name for name, text in shown.items() if "new" in text)
        orders.add(better)
        verdict = {0: "Both are good", 1: "Both are wrong"}.get(number, better)
        talks.answer(talk, "sara", verdict, 0)
        assert not talks.open_talks("omar")
        talk_through(talks, talk, "sara", told)
        made = talks.finish(talk, "sara").expertise
        if number > 1:
            assert made[0].statement == pair[1] and made[0].rejected == pair[0]
        assert len(made) == {0: 0, 1: 2}.get(number, 1)
    assert orders == {"Answer 1", "Answer 2"}


def test_a_case_of_a_sealed_test_is_never_discussed(people: Sessions, tmp_path: Path) -> None:
    def sealed(texts: Any) -> bool:
        return any("secret" in text for text in texts)

    def suggests(known: Any, decision: str) -> list[tuple[str, Any]]:
        return [("age of laptop", "secret")]

    talks = Interviews(
        people.reader, tmp_path / "talks", FAMILY, suggest=suggests, sealed=sealed, held_out=1.0
    )
    with pytest.raises(PolicyViolation, match="sealed"):
        talks.offer_comparison({}, ("a", "secret"))
    talk = talks.about_a_decision("sara")
    asked = talk_through(talks, talk, "sara", SAID)
    assert not any("secret" in one or "may be done" in one for one in asked)
    # Every situation is held out here, so all of it is for tests and for nobody else to see.
    talks.finish(talk, "sara")
    found = people.evaluator.all(Expertise)
    assert {one.uses for one in found} == {frozenset({Purpose.TEST})}
    assert not people.reader.all(Expertise) and not people.curator.all(Expertise)


class Browser:
    """Reads the forms on a page and sends them back, like a person's browser."""

    def __init__(self, website: Website) -> None:
        self._address = website.server_address
        self.cookie, self.page, self.status = "", "", 0
        self.headers: dict[str, str] = {}

    def go(self, path: str, form: dict[str, Any] | None = None) -> str:
        link = HTTPConnection(str(self._address[0]), int(self._address[1]), timeout=10)
        body = None if form is None else urlencode(form, doseq=True)
        link.request("GET" if form is None else "POST", path, body, {"Cookie": self.cookie})
        reply = link.getresponse()
        self.page, self.status = reply.read().decode(), reply.status
        self.headers = dict(reply.getheaders())
        link.close()
        if "Set-Cookie" in self.headers:
            self.cookie = self.headers["Set-Cookie"].split(";")[0]
        if self.status == 303:
            return self.go(self.headers["Location"])
        return self.page

    def send(self, path: str, **given: Any) -> str:
        """Sends the form on this page that goes to path."""
        [inside] = re.findall(f'<form method="post" action="{path}">(.*?)</form>', self.page)
        hidden = dict(re.findall(r'type="hidden" name="(\w+)" value="([^"]*)"', inside))
        return self.go(path, {**hidden, **given})


@pytest.fixture
def website(
    people: Sessions, policy: AccessPolicy, ledger: Ledger, talks: Interviews, tmp_path: Path
) -> Iterator[Website]:
    def approver(name: str) -> Any:
        return ledger.session(policy, identity(policy, name))

    site = Website(("127.0.0.1", 0), talks, People(tmp_path / "people.json"), approver, False)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    yield site
    site.shutdown()
    site.server_close()


def test_a_person_goes_from_a_decision_to_approved_records_in_a_browser(
    website: Website, people: Sessions, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def code(*more: str) -> str:
        assert main(["person", *more, "--file", str(tmp_path / "people.json")]) == 0
        return capsys.readouterr().out.split()[-1]

    sara, head = Browser(website), Browser(website)
    sara.go("/", None)
    assert "Your code" in sara.page
    sara.go("/enter", {"code": code("sara")})
    sara.send("/new", request="")
    [path] = re.findall(r'action="(/talk/\w+)"', sara.page)
    for _ in range(60):
        if "Is this what you meant?" in sara.page:
            break
        text = unescape(re.findall(r"<h2>(.*?)</h2>", sara.page)[0])
        answer = say(SAID, text)
        if text.startswith("Why was"):
            # What a person types is shown as text, whatever it is.
            answer = "<script>alert(1)</script>"
        sara.send(path, answer=answer)
    assert "<script>" not in sara.page and "&lt;script&gt;" in sara.page
    sara.send(f"{path}/finish")
    assert "Your answers are saved" in sara.page
    # An expert cannot approve anything.
    sara.go("/library")
    assert sara.status == 409

    head.go("/enter", {"code": code("head_of_helpdesk", "--approves")})
    for step in ("It is correct", "Approve it for use"):
        head.go("/library")
        for waiting in re.findall(r'action="(/library/\w+)"', head.page):
            head.go("/library")
            head.send(waiting, step=step, reason="I checked it")
    head.go("/library")
    assert "Nothing is waiting" not in head.page  # The open question is.
    [asked] = re.findall(r'action="(/settle/\w+)"', head.page)
    head.send(asked, reason="The phone does not matter")
    assert "Nothing is waiting" in head.page
    found = usable(people.curator, Purpose.TRAIN)
    assert len(found) == 6 and {one.history[-1].by for one in found} == {"head_of_helpdesk"}


def test_the_pages_are_closed_to_everybody_else(
    website: Website, tmp_path: Path, people: Sessions
) -> None:
    known = People(tmp_path / "people.json")
    sara, stranger = Browser(website), Browser(website)
    stranger.go("/enter", {"code": "guess"})
    assert stranger.status == 409 and "not known" in stranger.page
    stranger.go("/library")
    assert stranger.status == 403
    code = known.add("sara")
    assert code not in (tmp_path / "people.json").read_text()
    sara.go("/enter", {"code": code})
    assert "default-src 'none'" in sara.headers["Content-Security-Policy"]
    # Another website does not know the token.
    sara.go("/new", {"request": ""})
    assert sara.status == 403 and not website.interviews.open_talks("sara")
    sara.go("/")
    sara.send("/new", request="unheard-of")
    assert "There is no request" in sara.page
    sara.go("/nowhere")
    assert sara.status == 404
    known.remove("sara")
    sara.go("/")
    assert "Your code" in sara.page
    with pytest.raises(ContractError, match="unknown_person"):
        known.remove("sara")


def test_a_deployment_shows_nothing_of_its_sealed_tests(make: Callable[..., Desk]) -> None:
    desk = make()
    talks = desk.interviews()
    texts = [
        text
        for case in next(iter(desk.exams.validation.sets.values()))
        for text in case.inputs.values()
        if isinstance(text, str) and len(text) > 40
    ]
    with pytest.raises(PolicyViolation, match="sealed"):
        talks.offer_comparison({"message": texts[0]}, ("a", "b"))
    site = desk.website(("127.0.0.1", 0), talks, secure=False)
    try:
        assert site.approver("team_lead").identity.role == "approver"
        with pytest.raises(PolicyViolation, match="unknown_identity"):
            site.approver("sara")
    finally:
        site.server_close()


class Requests(Sessions):
    """Two captured requests, one of them about a laptop."""

    def __init__(self, ledger: Ledger, policy: AccessPolicy) -> None:
        super().__init__(ledger, policy)
        self.ids = {}
        for number in ("R1", "R2"):
            task = Task(
                scope_id=policy.scope_id,
                provenance=LIBRARY,
                task_family=FAMILY,
                spec_version=1,
                source_ref=number,
                inputs={"request_id": number, "message": f"{number} wants a laptop for Lina"},
                decision_at=utc_now(),
                outcome_due_at=utc_now() + timedelta(days=1),
            )
            self.reader.append(task)
            self.ids[number] = task.record_id

    def revokes(self, number: str) -> None:
        self.reader.append(
            Revocation(
                scope_id=self.reader.policy.scope_id,
                provenance=LIBRARY,
                task_id=self.ids[number],
                reason="asked to",
            )
        )


ABOUT = {
    **SAID,
    "What did you know": "what they wrote: R1 wants a laptop for Lina\nage of laptop: 2",
    "If “what they wrote”": "Yes",
}


def test_a_fact_keeps_the_permission_of_the_field_it_came_from(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    only_kept = frozenset({Use.COLLECT, Use.STORE})
    strict = policy.model_copy(update={"grants": {**policy.grants, "input.message": only_kept}})
    people = Requests(ledger, strict)
    talks = Interviews(people.reader, tmp_path / "talks", FAMILY)
    talk = talks.about_a_decision("sara", "R1")
    talk_through(talks, talk, "sara", ABOUT)
    [decision, *_] = talks.finish(talk, "sara").expertise
    # The expert called it something else.
    assert decision.taken_from == {"what they wrote": "input.message"}
    for one in people.curator.all(Expertise):
        told = strict.fields_for(people.curator.identity, one, Use.TRAIN)
        assert "Lina" not in repr(told) and "Lina" not in repr(
            one.only(lambda field: strict.allows(field, Use.TRAIN))
        )
        if one.form is Form.DECISION:
            assert told["expertise.known"] == {"age of laptop": 2}


def test_a_request_that_lost_its_permission_is_gone_from_the_pages(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    people = Requests(ledger, policy)
    talks = Interviews(people.reader, tmp_path / "talks", FAMILY)
    begun = talks.about_a_decision("sara", "R1")
    other = talks.about_a_decision("sara", "R2")
    people.revokes("R1")
    with pytest.raises(ContractError, match="unknown_request"):
        talks.about_a_decision("sara", "R1")
    with pytest.raises(ContractError, match="unknown_talk"):
        talks.ask(begun, "sara")
    assert list(talks.open_talks("sara")) == [other]
    assert not any("R1 wants" in path.read_text() for path in (tmp_path / "talks").glob("*.json"))


def test_an_item_in_two_disputes_waits_for_both(people: Sessions, talks: Interviews) -> None:
    talk = talks.about_a_decision("sara")
    talk_through(talks, talk, "sara", SAID)
    [first, *_] = talks.finish(talk, "sara").expertise
    asked, others = [], []
    begun = [talks.second_opinion(who, first.record_id) for who in ("omar", "ali")]
    for who, talk in zip(("omar", "ali"), begun, strict=True):
        talk_through(talks, talk, who, OTHER)
        mine, question = talks.finish(talk, who).expertise
        asked.append(question.record_id)
        others.append(mine.record_id)
    settle(people.head, asked[0], [first.record_id], "x")
    assert items(people.head)[first.record_id].status is Status.DISPUTED
    settle(people.head, asked[1], [others[1]], "x")
    shelf = items(people.head)
    assert shelf[first.record_id].status is shelf[others[0]].status is Status.WITHDRAWN
    assert shelf[others[1]].status is Status.VERIFIED


def test_one_case_is_never_both_taught_and_a_test(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    people = Requests(ledger, policy)
    talks = Interviews(people.reader, tmp_path / "talks", FAMILY)
    talk = talks.offer_case({}, Purpose.TEST, "sara", source_ref="R1")
    told = {"What would you do": "refuse", "Which of": ["message"], "Why?": "", "How sure": "Sure"}
    talk_through(talks, talk, "sara", told)
    talks.finish(talk, "sara")
    # Whatever is said about that request later is for tests as well, also with another share.
    talk = talks.about_a_decision("omar", "R1")
    talk_through(talks, talk, "omar", ABOUT)
    talks.finish(talk, "omar")
    assert all(one.uses == {Purpose.TEST} for one in people.evaluator.all(Expertise))
    talks.about_a_decision("omar", "R2")
    later = Interviews(people.reader, tmp_path / "talks", FAMILY, held_out=1.0)
    with pytest.raises(ContractError, match="test_and_practice"):
        later.offer_case({}, Purpose.TEST, "sara", source_ref="R2")


def test_a_boundary_has_to_make_sense(people: Sessions, talks: Interviews) -> None:
    talk = talks.about_a_decision("sara")
    while not (question := talks.ask(talk, "sara")).text.startswith("From which"):  # type: ignore[union-attr]
        talks.answer(talk, "sara", say(SAID, question.text), talks.number(talk, "sara"))  # type: ignore[union-attr]

    def answers(*given: str) -> None:
        for one in given:
            talks.answer(talk, "sara", one, talks.number(talk, "sara"))

    with pytest.raises(ContractError, match="cannot be 2"):
        answers("2")
    answers("5", "order one", "Yes", "It is due.", "No")
    with pytest.raises(ContractError, match="cannot be 4"):
        answers("4")
    answers("9")
    talk_through(talks, talk, "sara", SAID)
    [decision, *_] = talks.finish(talk, "sara").expertise
    assert (decision.changed[0].after, decision.changed[0].until) == (5, 9)


def test_others_do_not_wait_for_a_slow_model(people: Sessions, tmp_path: Path) -> None:
    started, go_on = threading.Event(), threading.Event()

    def slow(known: Any, decision: str) -> list[tuple[str, Any]]:
        started.set()
        assert go_on.wait(20)
        return []

    talks = Interviews(people.reader, tmp_path / "talks", FAMILY, suggest=slow)
    mine, theirs = talks.about_a_decision("sara"), talks.about_a_decision("omar")
    working = threading.Thread(target=talk_through, args=(talks, mine, "sara", SAID))
    working.start()
    assert started.wait(20)
    assert talks.ask(theirs, "omar") is not None
    go_on.set()
    working.join(20)
    assert not working.is_alive()
