"""The expertise library: who said what, where it stands, and what depends on it."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES, identity
from laptop import Laptop, made, ready_made, skilled
from pydantic import ValidationError

from autonode_core.cli import main
from autonode_core.continual import Ending
from autonode_core.contracts import (
    Basis,
    Change,
    ChangedFact,
    Confidence,
    Correction,
    DatasetVersion,
    Expertise,
    Form,
    Hindsight,
    Link,
    Made,
    MadeKind,
    Method,
    Purpose,
    Revocation,
    Split,
    Status,
    StatusChange,
    Task,
    Trial,
)
from autonode_core.contracts.base import digest_of
from autonode_core.data import affected_by
from autonode_core.environments import Case
from autonode_core.errors import ConflictError, ContractError, PolicyViolation
from autonode_core.library import (
    LIBRARY,
    declare,
    impact_of,
    items,
    note_made,
    response,
    under_policy,
    usable,
)
from autonode_core.loop import CaseSets, Service, Steps
from autonode_core.loop.exams import leaks, too_short_to_check
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_testbench.full_cycle import Desk

AT = datetime(2026, 12, 1, tzinfo=UTC)
ABOUT: dict[str, Any] = {"scope_id": "demo_customer", "provenance": LIBRARY}


def said(**about: Any) -> Expertise:
    told = {
        "author": "sara",
        "given_at": AT,
        "task_family": "helpdesk_request",
        "form": Form.RULE,
        "basis": Basis.PRACTICE,
        "confidence": Confidence.SURE,
        "statement": "Nobody changes the phone number of somebody else.",
        "uses": {Purpose.TRAIN},
        **about,
    }
    return Expertise(**ABOUT, **told)


class People:
    """The sessions of everyone who works with one library."""

    def __init__(self, ledger: Ledger, policy: AccessPolicy) -> None:
        def session(name: str) -> Any:
            return ledger.session(policy, identity(policy, name))

        self.reader, self.curator = session("capture"), session("curator")
        self.trainer, self.evaluator = session("trainer"), session("evaluator")
        self.lead, self.head = session("team_lead"), session("head_of_helpdesk")

    def approved(self, **about: Any) -> Expertise:
        item = said(**about)
        self.reader.append(item)
        declare(self.lead, item.record_id, Status.VERIFIED, "matches the handbook")
        declare(self.head, item.record_id, Status.APPROVED, "this is how we work")
        return item

    def trained(self, item: Expertise, model: str, parent: str = "base") -> DatasetVersion:
        snapshot = self.curator.take_snapshot([], LIBRARY)
        data = DatasetVersion(
            **ABOUT,
            snapshot_id=snapshot.record_id,
            split=Split.TRAIN,
            content=digest_of(model),
            row_count=1,
            source_expertise_ids=(item.record_id,),
        )
        self.curator.append(data)
        trial = Trial(
            **ABOUT,
            method=Method.SFT,
            parent_model=parent,
            dataset_id=data.record_id,
            seed=0,
            status="completed",
            candidate_model=model,
        )
        self.trainer.append(trial)
        return data


@pytest.fixture
def people(ledger: Ledger, policy: AccessPolicy) -> People:
    return People(ledger, policy)


def test_only_what_a_named_person_approved_may_teach(people: People) -> None:
    item = said()
    people.reader.append(item)
    name = item.record_id

    def where() -> tuple[Status, int]:
        return items(people.curator)[name].status, len(usable(people.curator, Purpose.TRAIN))

    assert where() == (Status.CAPTURED, 0)
    with pytest.raises(ContractError, match="wrong_step"):
        declare(people.head, name, Status.APPROVED, "skipping the check")
    # Whoever records it cannot approve it, and nobody can in somebody else's name.
    with pytest.raises(PolicyViolation, match="role_denied"):
        declare(people.reader, name, Status.VERIFIED, "looks fine")
    declare(people.lead, name, Status.VERIFIED, "matches the handbook")
    assert where() == (Status.VERIFIED, 0)
    said_so = declare(people.head, name, Status.APPROVED, "this is how we work")
    assert said_so.by == "head_of_helpdesk" and where() == (Status.APPROVED, 1)
    forged = said_so.model_copy(update={"record_id": "x", "number": 3, "by": "team_lead"})
    with pytest.raises(PolicyViolation, match="wrong_name"):
        people.head.append(forged)
    # It was given for training, not to be looked up.
    assert not usable(people.curator, Purpose.LOOK_UP)
    assert not usable(people.curator, Purpose.TRAIN, "another_family")
    declare(people.reader, name, Status.DISPUTED, "the second expert does it differently")
    assert where() == (Status.DISPUTED, 0)
    history = [change.status for change in items(people.evaluator)[name].history]
    assert history == [Status.VERIFIED, Status.APPROVED, Status.DISPUTED]


def test_two_people_cannot_move_an_item_from_the_same_place(people: People) -> None:
    item = said()
    people.reader.append(item)
    first = declare(people.lead, item.record_id, Status.VERIFIED, "fine")
    other = first.model_copy(
        update={"record_id": "y", "by": "head_of_helpdesk", "status": Status.DISPUTED}
    )
    with pytest.raises(ConflictError, match="retry_conflict"):
        people.head.append(other)


def test_nobody_turns_their_own_preference_into_a_company_rule(people: People) -> None:
    for basis, fine in ((Basis.PRACTICE, False), (Basis.JUDGEMENT, True)):
        item = said(author="team_lead", basis=basis)
        people.reader.append(item)
        declare(people.lead, item.record_id, Status.VERIFIED, "I do it this way")
        if fine:
            declare(people.lead, item.record_id, Status.APPROVED, "as my own judgement")
        else:
            with pytest.raises(PolicyViolation, match="own_word"):
                declare(people.lead, item.record_id, Status.APPROVED, "everybody should")


def test_what_came_out_later_never_reaches_training(people: People, policy: AccessPolicy) -> None:
    item = people.approved(form=Form.DECISION, known={"balance": 12})
    later = Hindsight(
        **ABOUT,
        expertise_id=item.record_id,
        author="sara",
        facts={"fraud": True},
        result="The money was lost.",
        review="Sound with what was known.",
    )
    people.reader.append(later)
    assert people.evaluator.all(Hindsight) == [later] == people.head.all(Hindsight)
    assert people.curator.all(Hindsight) == people.trainer.all(Hindsight) == []
    with pytest.raises(PolicyViolation, match="role_denied"):
        people.curator.get(later.record_id)
    grants = policy.model_dump(mode="json")
    grants["grants"]["hindsight.result"] = ["train"]
    with pytest.raises(ValidationError, match="cannot be granted for training"):
        AccessPolicy.model_validate(grants)


def test_what_tests_are_made_of_is_out_of_reach_everywhere_else(people: People) -> None:
    with pytest.raises(ContractError, match="not_found"):
        # Whoever records it cannot even read it back, and an approver can.
        sealed = said(uses={Purpose.TEST}, situation="lost_phone", author="omar")
        people.reader.append(sealed)
        declare(people.reader, sealed.record_id, Status.DISPUTED, "x")
    declare(people.lead, sealed.record_id, Status.VERIFIED, "fine")
    declare(people.head, sealed.record_id, Status.APPROVED, "fine")
    for session in (people.reader, people.curator, people.trainer):
        assert sealed.record_id not in items(session)
        with pytest.raises(PolicyViolation, match="role_denied"):
            session.get(sealed.record_id)
    [one] = usable(people.evaluator, Purpose.TEST)
    assert one.expertise == sealed
    test = note_made(people.evaluator, MadeKind.TEST, digest_of("t"), "test-1", [sealed.record_id])
    with pytest.raises(PolicyViolation, match="role_denied"):
        people.curator.get(test.record_id)
    # Nothing that may be practised shares its situation, or comes from it.
    for shared in (
        {"situation": "lost_phone"},
        {"sources": (Link(record_type="expertise", record_id=sealed.record_id),)},
        {"supersedes": sealed.record_id, "revision": 2, "change": Change.WRONG},
    ):
        with pytest.raises(PolicyViolation, match="test_and_practice"):
            people.reader.append(said(**shared))
    other = people.approved(situation="new_phone")
    with pytest.raises(PolicyViolation, match="wrong_use"):
        note_made(people.evaluator, MadeKind.TEST, digest_of("u"), "test-2", [other.record_id])


def test_changing_one_rule_lists_everything_that_depends_on_it(people: People) -> None:
    rule = people.approved(basis=Basis.POLICY, policy_version="2026-1")
    source = Link(record_type="expertise", record_id=rule.record_id)
    exception = people.approved(form=Form.EXCEPTION, sources=(source,), statement="Except leavers.")
    unrelated = people.approved(statement="Lunch is at noon.", form=Form.RULE)

    def make(kind: MadeKind, label: str, behind: Expertise) -> None:
        note_made(people.curator, kind, digest_of(label), label, [behind.record_id])

    make(MadeKind.EXAMPLE, "example-1", rule)
    make(MadeKind.RUBRIC, "rubric-1", exception)
    make(MadeKind.PERMISSION, "phones", rule)
    make(MadeKind.EXAMPLE, "example-2", unrelated)
    data = people.trained(exception, "m1")
    people.trained(unrelated, "m2", parent="m1")
    people.trained(unrelated, "clean")
    assert [one.record_id for one in under_policy(people.curator, "2026-1")] == [rule.record_id]

    revised = said(
        basis=Basis.POLICY,
        policy_version="2026-2",
        statement="The team lead may change it after a call.",
        supersedes=rule.record_id,
        revision=2,
        change=Change.NEW_POLICY,
    )
    people.reader.append(revised)
    shelf = items(people.evaluator)
    assert shelf[rule.record_id].status is Status.SUPERSEDED
    assert shelf[revised.record_id].status is Status.CAPTURED
    left = {one.record_id for one in usable(people.curator, Purpose.TRAIN)}
    assert left == {exception.record_id, unrelated.record_id}
    # Asked about either revision, the older work is found.
    for asked in (rule, revised):
        found = impact_of(people.evaluator, asked.record_id, in_use=["m2", "clean"])
        assert {rule.record_id, exception.record_id} <= set(found.items)
        assert unrelated.record_id not in found.items
        assert found.labels(MadeKind.EXAMPLE) == ("example-1",)
        assert found.labels(MadeKind.RUBRIC) == ("rubric-1",)
        assert found.built.datasets == (data.record_id,)
        # m2 learned only from other things, but it goes on from m1.
        assert found.built.models == ("m1", "m2") and found.in_use == ("m2",)
    todo = [one.what for one in response(Change.NEW_POLICY, found)]
    assert todo == [
        "bring permissions and step checks up to date",
        "stop training on this material",
        "test these models again",
    ]
    assert response(Change.SAFETY, found)[0].about == ("phones",)
    assert [one.what for one in response(Change.NEW_FACT, found)] == ["refresh what is looked up"]
    with pytest.raises(PolicyViolation, match="role_denied"):
        impact_of(people.curator, rule.record_id)
    with pytest.raises(PolicyViolation, match="not_approved"):
        make(MadeKind.EXAMPLE, "example-3", rule)


def test_what_was_wrong_takes_everything_that_came_from_it_along(people: People) -> None:
    rule = people.approved()
    link = Link(record_type="expertise", record_id=rule.record_id)
    child = people.approved(form=Form.EXCEPTION, sources=(link,))
    assert len(usable(people.curator, Purpose.TRAIN)) == 2
    declare(people.head, rule.record_id, Status.WITHDRAWN, "never true", Change.WRONG)
    assert usable(people.curator, Purpose.TRAIN) == []
    assert items(people.curator)[child.record_id].status is Status.APPROVED
    with pytest.raises(ContractError, match="wrong_step"):
        declare(people.head, rule.record_id, Status.VERIFIED, "after all")


def test_an_item_ends_with_the_permission_for_its_request(people: People, spec: Any) -> None:
    task = request(people, spec)
    first = people.approved(sources=(Link(record_type="task", record_id=task.record_id),))
    # A later revision that does not say again where it comes from.
    later = people.approved(supersedes=first.record_id, revision=2, change=Change.NEW_POLICY)
    people.trained(later, "m1")
    assert usable(people.curator, Purpose.TRAIN)
    people.reader.append(Revocation(**ABOUT, task_id=task.record_id, reason="asked"))
    assert not usable(people.curator, Purpose.TRAIN)
    assert items(people.curator)[later.record_id].ended is Change.PERMISSION_WITHDRAWN
    assert affected_by(people.evaluator, task.record_id).models == ("m1",)


def test_the_ledger_itself_holds_the_rules(people: People) -> None:
    """Whoever goes around the functions of the library gets no further."""
    own = said(author="team_lead")
    people.reader.append(own)

    def move(item: Expertise, number: int, status: Status, **about: Any) -> StatusChange:
        told = {"by": "team_lead", "reason": "x", **about}
        return StatusChange(
            **ABOUT, expertise_id=item.record_id, number=number, status=status, **told
        )

    with pytest.raises(ContractError, match="wrong_step"):
        people.lead.append(move(own, 1, Status.APPROVED))
    people.lead.append(move(own, 1, Status.VERIFIED))
    with pytest.raises(PolicyViolation, match="own_word"):
        people.lead.append(move(own, 2, Status.APPROVED))
    with pytest.raises(ConflictError, match="retry_conflict"):
        people.lead.append(move(own, 7, Status.DISPUTED))
    people.lead.append(move(own, 2, Status.WITHDRAWN, change=Change.WRONG))
    with pytest.raises(ContractError, match="wrong_step"):
        people.head.append(move(own, 3, Status.APPROVED, by="head_of_helpdesk"))

    sealed = said(uses={Purpose.TEST}, author="omar")
    people.reader.append(sealed)
    with pytest.raises(ContractError, match="wrong_mark"):
        people.lead.append(move(sealed, 1, Status.VERIFIED))
    for status in (Status.VERIFIED, Status.APPROVED):
        declare(people.lead, sealed.record_id, status, "because the answer is no")
    for session in (people.reader, people.curator):
        assert "the answer is no" not in repr(session.all(StatusChange))
    fact = people.approved(form=Form.FACT, uses={Purpose.LOOK_UP})
    snapshot = people.curator.take_snapshot([], LIBRARY)
    for item in (own, sealed, fact):
        with pytest.raises(PolicyViolation, match=r"not_approved|wrong_use"):
            people.curator.append(
                DatasetVersion(
                    **ABOUT,
                    snapshot_id=snapshot.record_id,
                    split=Split.TRAIN,
                    content=digest_of("x"),
                    row_count=1,
                    source_expertise_ids=(item.record_id,),
                )
            )
        made = Made(
            **ABOUT,
            kind=MadeKind.EXAMPLE,
            content=digest_of("x"),
            label="x",
            expertise_ids=(item.record_id,),
        )
        with pytest.raises(PolicyViolation, match=r"not_approved|wrong_use"):
            people.curator.append(made)


def request(people: People, spec: Any) -> Task:
    task = Task(
        **ABOUT,
        task_family=spec.task_family,
        spec_version=1,
        source_ref="R1",
        inputs={"request_id": "R1", "message": "x"},
        decision_at=AT,
        outcome_due_at=AT.replace(day=2),
    )
    people.reader.append(task)
    return task


def test_a_test_and_practice_never_come_from_one_request(people: People, spec: Any) -> None:
    task = request(people, spec)
    fix = Correction(**ABOUT, task_id=task.record_id, author="sara", message="no")
    people.reader.append(fix)
    people.reader.append(said(sources=(Link(record_type="task", record_id=task.record_id),)))
    by_way_of = Link(record_type="correction", record_id=fix.record_id)
    with pytest.raises(PolicyViolation, match="test_and_practice"):
        people.reader.append(said(uses={Purpose.TEST}, sources=(by_way_of,)))


def test_items_that_contradict_themselves_are_refused() -> None:
    for wrong, about in {
        "may not be used for anything else": {"uses": {Purpose.TEST, Purpose.TRAIN}},
        "looked up and not trained": {"form": Form.FACT},
        "before it is settled": {"form": Form.OPEN_QUESTION},
        "version of the policy": {"basis": Basis.POLICY},
        "what was rejected": {"form": Form.COMPARISON},
        "a later revision says why": {"change": Change.WRONG},
    }.items():
        with pytest.raises(ValidationError, match=wrong):
            said(**about)
    changed = ChangedFact(
        fact="sender",
        before="colleague",
        after="manager",
        decision="ask",
        changes_the_decision=True,
    )
    item = said(changed=(changed,))
    assert Expertise.model_validate_json(item.model_dump_json()) == item


def test_words_of_a_sealed_test_are_found_wherever_they_turn_up() -> None:
    def case(name: str, text: str) -> Case:
        inputs = {"message": text, "who": "P7"}
        return Case(case_id=name, family=name, inputs=inputs, initial_state={}, expected_state={})

    hello = case("case-0001", "Hello. Please move my desk to the third floor on Monday!")
    exam = CaseSets(
        written_by="x", sets={"new": (hello, case("case-0002", "Hi."))}, unfamiliar=("new",)
    )
    assert leaks(exam, ["Hi, P7. Move my phone."]) == ()
    assert leaks(exam, ["He wrote: please move my desk to the THIRD floor, on Monday"]) == (
        "case-0001",
    )
    assert leaks(exam, ["Look at case-0001 first"]) == ("case-0001",)
    # Short sentences count if they are there as they are, in any spelling of the letters.
    short = (
        case("case-0003", "Reset my password now."),
        case("case-0004", "أعد تعيين كلمة المرور الآن من فضلك"),
    )
    exam = CaseSets(written_by="x", sets={"new": (*short, case("c5", "Hi."))}, unfamiliar=("new",))
    assert leaks(exam, ["Hello! Reset my password now."]) == ("case-0003",)
    assert leaks(exam, ["أَعِدْ تعيين كلمةِ المـــرور الآن من فضلك"]) == ("case-0004",)
    assert not leaks(exam, ["He said hi."]) and too_short_to_check(exam) == ("c5",)


def test_a_model_that_learned_something_wrong_is_not_released_and_one_in_use_is_reported(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    people = People(desk.ledger, desk.access)
    item = people.approved(task_family=desk.spec.task_family)
    for name in ("good", "late"):
        people.trained(item, made(name).digest())
    ended = ready_made(desk, gpu, "good", skilled)
    assert ended.ending is Ending.PROMOTE
    service = Service(desk, Steps(desk))
    service._check_withdrawals()
    assert not service.notices() and not desk.withdrawn()
    declare(people.head, item.record_id, Status.WITHDRAWN, "it never was so", Change.WRONG)
    assert desk.withdrawn() == {item.record_id}
    service._check_withdrawals()
    [notice] = service.notices()
    assert "no longer holds (wrong_expertise)" in notice.text and "until they pass" in notice.text
    desk.live([703, 704])
    refused = ready_made(desk, gpu, "late", skilled)
    assert refused.ending is not Ending.PROMOTE and "permission was withdrawn" in refused.reason


def test_the_command_line_lists_what_depends_on_an_item(
    policy: AccessPolicy, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ledger.db"
    with Ledger(path) as ledger:
        people = People(ledger, policy)
        item = people.approved()
        label = MadeKind.EXAMPLE, digest_of("a"), "example-1", [item.record_id]
        note_made(people.curator, *label)
        people.trained(item, "m1")
    command = ["affected", str(path), item.record_id, "--identity", "evaluator", "--policy"]
    assert main([*command, str(EXAMPLES / "access_policy.json")]) == 0
    told = capsys.readouterr().out
    assert "example: example-1" in told and "models: m1" in told and "rubric: none" in told
