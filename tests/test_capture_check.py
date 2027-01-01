"""Whether interviews bring out the rules of experts whose rules we know."""

import json
import random
from pathlib import Path
from typing import Any

import pytest
from scripted_expert import APPROVE, MANAGER, REFUSE, RULES, Scripted, a_case, interview, rule_for
from test_library import People as Sessions

from autonode_core.contracts import Form, Purpose, Status
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.library import (
    Interviews,
    Records,
    check_capture,
    declare,
    items,
    open_questions,
    raise_questions,
    settle,
    usable,
    with_model,
)
from autonode_core.models import Generation
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger

FAMILY = "helpdesk_request"


class Company:
    """Interviews experts, keeps some of their decisions apart, and approves the rest."""

    def __init__(self, folder: Path, policy: AccessPolicy) -> None:
        self.people = Sessions(Ledger(folder / "library.sqlite"), policy)
        self.talks = Interviews(
            self.people.reader, folder / "talks", FAMILY, decisions=(APPROVE, REFUSE, MANAGER)
        )
        self.rng = random.Random(3)

    def teaches(self, expert: Scripted, count: int, never: tuple[str, ...] = ()) -> None:
        for _ in range(count):
            facts = a_case(self.rng)
            while rule_for(facts) in never:
                facts = a_case(self.rng)
            interview(self.talks, expert, facts)

    def hides(self, experts: list[Scripted], count: int, rule: str | None = None) -> None:
        for _ in range(count):
            facts = a_case(self.rng, rule)
            for expert in experts:
                talk = self.talks.offer_case(facts, Purpose.TEST, expert.name)
                interview(self.talks, expert, facts, talk)

    def approves(self) -> None:
        for name, one in items(self.people.head).items():
            if one.status is Status.CAPTURED and one.expertise.form is not Form.OPEN_QUESTION:
                declare(self.people.lead, name, Status.VERIFIED, "sound")
                declare(self.people.head, name, Status.APPROVED, "sound")


@pytest.fixture
def company(tmp_path: Path, policy: AccessPolicy) -> Company:
    return Company(tmp_path, policy)


def test_the_rules_of_an_expert_are_recovered(company: Company) -> None:
    sara = Scripted("sara")
    company.teaches(sara, 20)
    for rule in RULES:
        company.hides([sara], 8, rule)
    company.approves()
    report = check_capture(company.people.evaluator, FAMILY)
    # Every rule was tested as often as every other, also the rare ones.
    assert report.with_records.share_right is not None
    assert report.with_records.share_right >= 0.95 and report.with_records.wrong == 0
    assert report.without_records.right == 0 and not report.contradictions
    assert set(report.by_decision) == {APPROVE, REFUSE, MANAGER}
    with pytest.raises(PolicyViolation, match="role_denied"):
        check_capture(company.people.curator, FAMILY)


def test_what_an_expert_did_not_tell_is_reported_as_missing(company: Company) -> None:
    quiet = Scripted("sara", silent_on=("days late",))
    company.teaches(quiet, 20, never=("late",))
    company.hides([Scripted("sara")], 15, "late")
    company.hides([Scripted("sara")], 15, "limit")
    company.approves()
    report = check_capture(company.people.evaluator, FAMILY)
    shelf = items(company.people.evaluator)
    missed = {rule_for(shelf[one.item].expertise.known) for one in report.missed}
    assert missed == {"late"} and len(report.missed) >= 5
    # The interviews themselves already say what to ask.
    asked = {one.expertise.statement for one, _ in open_questions(company.people.head)}
    assert asked == {"Does “days late” change the decision?"}


def test_an_expert_who_slips_is_asked_and_not_believed_blindly(company: Company) -> None:
    sara = Scripted("sara", slips=0.15)
    company.teaches(sara, 20)
    company.approves()
    records = [one.expertise for one in usable(company.people.curator, Purpose.TRAIN)]
    slips = {
        one.record_id
        for one in records
        if one.form is Form.DECISION and one.statement != sara.decides(dict(one.known))
    }
    reader = Records(records)
    assert slips and reader.contradictions
    # Each contradiction has to do with a slip.
    assert all(slips & set(one.items) for one in reader.contradictions)
    cases = [a_case(random.Random(seed)) for seed in range(200)]
    wrong = sum(reader.decide(f).decision not in (None, sara.decides(f)) for f in cases)
    assert wrong <= 10
    # They become questions, and neither side teaches before somebody settles them.
    asked = raise_questions(company.people.reader, reader.contradictions)
    assert raise_questions(company.people.reader, reader.contradictions) == []
    sides = {name for one in reader.contradictions for name in one.items}
    taught = {one.record_id for one in usable(company.people.curator, Purpose.TRAIN)}
    assert len(asked) == len(reader.contradictions) and not taught & sides
    first = next(q for q in asked if len({s.record_id for s in q.sources} & slips) == 1)
    right = [link.record_id for link in first.sources if link.record_id not in slips]
    settle(company.people.head, first.record_id, right, "That was a slip.")
    raise_questions(company.people.reader, reader.contradictions)
    assert first.record_id not in {one.record_id for one, _ in open_questions(company.people.head)}


def test_an_expert_who_remembers_a_rule_wrongly_is_noticed(company: Company) -> None:
    """They say the limit is at 250, and act on 500."""

    def thinks(facts: dict[str, Any]) -> str:
        return RULES[rule_for({**facts, "amount": facts["amount"] * 2})][1]

    company.teaches(Scripted("sara", thinks=thinks), 30)
    company.hides([Scripted("sara")], 40)
    company.approves()
    report = check_capture(company.people.evaluator, FAMILY)
    assert report.contradictions and report.missed
    assert next(iter(report.ask_about)) == "amount"


def test_two_experts_and_one_expert_twice_show_what_can_be_expected(company: Company) -> None:
    sara = Scripted("sara")

    class Stricter(Scripted):
        def decides(self, facts: dict[str, Any]) -> str:
            usual = super().decides(facts)
            return MANAGER if usual == APPROVE and facts["amount"] > 50 else usual

    omar = Stricter("omar")
    for _ in range(10):
        facts = {**a_case(company.rng, "usual"), "kind": "meal", "amount": 400}
        for expert in (sara, omar):
            interview(company.talks, expert, facts)
    company.hides([sara, omar], 30)
    company.hides([Scripted("sara", slips=0.3), Scripted("sara", slips=0.3, seed=1)], 30)
    company.approves()
    report = check_capture(company.people.evaluator, FAMILY)
    assert report.between_people is not None and report.with_themselves is not None
    assert 0.7 < report.between_people[0] < 1 and report.between_people[1] >= 30
    assert 0.3 < report.with_themselves[0] < 0.95
    assert report.disagreed
    both = [one for one in report.contradictions if len(set(one.authors)) == 2]
    assert both


def test_a_case_that_was_taught_is_no_test(company: Company) -> None:
    sara, facts = Scripted("sara"), a_case(random.Random(5))
    interview(company.talks, sara, facts)
    interview(company.talks, sara, facts, company.talks.offer_case(facts, Purpose.TEST, "sara"))
    with pytest.raises(ContractError, match="no_hidden"):
        check_capture(company.people.evaluator, FAMILY)
    company.approves()
    report = check_capture(company.people.evaluator, FAMILY)
    assert report.repeated == 1 and report.with_records.share_right is None


class Reads:
    """A stand-in for a model that can only copy what it is shown."""

    def generate(self, messages: Any, tools: Any, decoding: Any) -> Generation:
        opening, facts = messages[0]["content"], messages[1]["content"]
        # Nobody's name reaches it.
        assert "sara" not in opening and "amount" in facts
        found = "refuse" if "what the experts said" in opening else "no idea"
        text = json.dumps({"decision": found.upper(), "why": "x"})
        return Generation(f"Well: {text}", (), "stop", 1, 1, 1.0)


def test_a_model_reads_the_records_and_is_compared_with_itself_without_them(
    company: Company,
) -> None:
    sara = Scripted("sara")
    company.teaches(sara, 2)
    company.hides([sara], 10, "late")
    company.approves()
    system = with_model(Reads(), (APPROVE, REFUSE, MANAGER))
    report = check_capture(company.people.evaluator, FAMILY, system)
    assert (report.with_records.right, report.without_records.left_open) == (10, 10)


def test_texts_that_are_different_each_time_do_not_hide_what_matters(company: Company) -> None:
    sara = Scripted("sara")
    company.teaches(sara, 15)
    company.approves()
    records = [one.expertise for one in usable(company.people.curator, Purpose.TRAIN)]
    with_text = [
        one.model_copy(update={"known": {**one.known, "message": f"text {number}"}})
        for number, one in enumerate(records)
    ]
    cases = [a_case(random.Random(seed)) for seed in range(50)]
    told = [Records(with_text).decide({**one, "message": "new"}).decision for one in cases]
    assert sum(said == sara.decides(one) for said, one in zip(told, cases, strict=True)) >= 45
    assert Records([]).decide({"amount": 1}).decision is None
