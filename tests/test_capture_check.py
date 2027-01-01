"""Whether interviews bring out the rules of experts whose rules we know."""

import json
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from scripted_expert import APPROVE, MANAGER, REFUSE, RULES, Scripted, a_case, interview, rule_for
from test_library import People as Sessions
from test_library import said

from autonode_core.contracts import (
    Basis,
    ChangedFact,
    Confidence,
    Expertise,
    Form,
    Purpose,
    Status,
)
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.library import (
    Interviews,
    Records,
    check_capture,
    contradictions,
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
    company.teaches(sara, 30)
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
    test = company.talks.offer_case(facts, Purpose.TEST, "sara")
    # The same case with one more fact is still the same.
    interview(company.talks, sara, {**facts, "remark": "none"})
    interview(company.talks, sara, facts, test)
    with pytest.raises(ContractError, match="taught_already"):
        company.talks.offer_case(facts, Purpose.TEST, "omar")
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


def _decided(
    statement: str, known: dict[str, Any], *changed: ChangedFact, **more: Any
) -> Expertise:
    told = {"form": Form.DECISION, "statement": statement, "known": known, "changed": changed}
    return said(**{**told, **more})


def _other(fact: str, before: Any, after: Any, decision: str, **more: Any) -> ChangedFact:
    told = {"fact": fact, "before": before, "after": after, "decision": decision}
    return ChangedFact(**{**told, "changes_the_decision": True, **more})


def test_what_nobody_spoke_about_stays_open() -> None:
    meals = [
        _decided(
            "approve",
            {"amount": amount, "kind": "meal", "city": "here"},
            _other("kind", "meal", "gift", "refuse"),
            ChangedFact(fact="city", decision="approve", changes_the_decision=False),
        )
        for amount in (10, 30)
    ]
    records = Records(meals)
    usual = {"amount": 20, "kind": "meal", "city": "here"}
    assert records.decide(usual).decision == "approve"
    assert records.decide({**usual, "kind": "gift"}).decision == "refuse"
    # The expert said that the city does not matter.
    assert records.decide({**usual, "city": "elsewhere"}).decision == "approve"
    for unknown in (
        {**usual, "amount": 1_000_000},
        {**usual, "kind": "weapon"},
        {**usual, "fraud alert": True},
        {"amount": 20, "city": "here"},
        {},
    ):
        assert records.decide(unknown).decision is None, unknown
    unsure = _decided("approve", {"amount": 30}, confidence=Confidence.UNSURE)
    assert Records([unsure]).decide({"amount": 30}).decision is None


def test_a_rule_may_end_somewhere() -> None:
    claim = _decided("approve", {"amount": 50}, _other("amount", 50, 129, "manager", boundary=True))
    for more, contradicts, expected in (
        ({}, 0, None),
        ({"until": 992}, 0, None),
        ({"holds_beyond": True}, 1, "manager"),
    ):
        change = claim.changed[0].model_copy(update=more)
        told = claim.model_copy(update={"changed": (change,)})
        above = _decided("director", {"amount": 1500})
        assert len(contradictions([told, above])) == contradicts
        assert Records([told]).decide({"amount": 1500}).decision == expected
    with pytest.raises(ValueError, match="far side"):
        _other("amount", 50, 129, "manager", boundary=True, until=60)
    with pytest.raises(ValueError, match="not the case itself"):
        _other("amount", 50, 50, "manager", boundary=True)


def test_a_new_version_of_a_policy_contradicts_nobody() -> None:
    early, late = datetime(2025, 3, 1, tzinfo=UTC), datetime(2026, 3, 1, tzinfo=UTC)
    old, new = (
        _decided(
            decision,
            {"amount": 30},
            basis=Basis.POLICY,
            policy_version=version,
            given_at=when,
        )
        for decision, version, when in (("approve", "2025", early), ("refuse", "2026", late))
    )
    assert not contradictions([old, new])
    assert Records([old, new]).decide({"amount": 30}).decision == "refuse"


@pytest.mark.parametrize("ranges", [False, True])
def test_experts_who_never_slip_are_never_accused(ranges: bool) -> None:
    """Random rules, some of which hold only between two amounts."""
    wrong = asked = 0
    for seed in range(12):
        rng = random.Random(f"{seed}/{ranges}")
        decides = _random_rules(rng, ranges)
        records = [_perfect(decides, _random_case(rng)) for _ in range(30)]
        reader = Records(records)
        assert not reader.contradictions, seed
        for _ in range(40):
            facts = _random_case(rng)
            found = reader.decide(facts).decision
            asked += found is not None
            wrong += found not in (None, decides(facts))
    print("wrong with confidence", wrong, "of", asked, "decided, of", 12 * 40)
    assert asked > 240 and wrong <= 0.02 * asked


def _random_case(rng: random.Random) -> dict[str, Any]:
    return {
        "amount": rng.randint(0, 1000),
        "age": rng.randint(0, 99),
        "kind": rng.choice("abcd"),
        "urgent": rng.random() < 0.5,
    }


_MOST = {"amount": 1000, "age": 99}


def _random_rules(rng: random.Random, ranges: bool) -> Callable[[dict[str, Any]], str]:
    rules: list[tuple[Callable[[dict[str, Any]], bool], str]] = []
    for _ in range(4):
        decision = rng.choice(["approve", "refuse", "manager"])
        name = rng.choice(["amount", "age", "kind", "urgent"])
        if name in _MOST:
            low = rng.randint(0, _MOST[name])
            high = low + _MOST[name] // 4 if ranges else _MOST[name]
            rules.append((lambda f, n=name, a=low, b=high: a <= f[n] <= b, decision))
        else:
            value = rng.choice("abcd") if name == "kind" else True
            rules.append((lambda f, n=name, v=value: f[n] == v, decision))
    return lambda facts: next((d for holds, d in rules if holds(facts)), "approve")


def _perfect(decides: Callable[[dict[str, Any]], str], facts: dict[str, Any]) -> Expertise:
    now, changed = decides(facts), []
    for name, value in facts.items():
        others: list[Any] = [*("abcd" if name == "kind" else (True, False))]
        if name in _MOST:
            others = sorted(range(_MOST[name] + 1), key=lambda one, v=value: abs(one - v))  # type: ignore[misc]
        after = next((one for one in others if decides({**facts, name: one}) != now), None)
        if after is None:
            changed.append(ChangedFact(fact=name, decision=now, changes_the_decision=False))
            continue
        then, more = decides({**facts, name: after}), {}
        if name in _MOST:
            way, last = (1 if after > value else -1), after
            while 0 <= last + way <= _MOST[name] and decides({**facts, name: last + way}) == then:
                last += way
            ends = last not in (0, _MOST[name])
            more = {"boundary": True, "until": last if ends else None, "holds_beyond": not ends}
        changed.append(_other(name, value, after, then, **more))
    return _decided(now, facts, *changed)
