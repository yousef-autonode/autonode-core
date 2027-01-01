"""What the library holds, where each item stands, and what has to happen when one changes."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from autonode_core.contracts.expertise import (
    Basis,
    Change,
    Expertise,
    Form,
    Made,
    MadeKind,
    Purpose,
    Status,
    StatusChange,
)
from autonode_core.contracts.records import Correction, Event, Provenance, Revocation
from autonode_core.data.lineage import Affected, built_on
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.policy.access import Role
from autonode_core.store.ledger import Session

LIBRARY = Provenance(source="expertise_library", producer="people")

# From where a person may move an item. Nothing comes back from withdrawn: a new item is made.
_MOVES = {
    Status.CAPTURED: {Status.VERIFIED, Status.DISPUTED, Status.WITHDRAWN},
    Status.VERIFIED: {Status.APPROVED, Status.DISPUTED, Status.WITHDRAWN},
    Status.APPROVED: {Status.DISPUTED, Status.WITHDRAWN},
    Status.DISPUTED: {Status.VERIFIED, Status.WITHDRAWN},
    Status.SUPERSEDED: {Status.WITHDRAWN},
    Status.WITHDRAWN: set[Status](),
}
# After these, nothing that was built on the item may go on as if nothing had happened.
_STOPS = {Change.WRONG, Change.PERMISSION_WITHDRAWN, Change.SAFETY}


@dataclass(frozen=True)
class Item:
    expertise: Expertise
    status: Status
    history: tuple[StatusChange, ...] = ()
    # Why it no longer holds: taken back, or replaced by a later revision.
    ended: Change | None = None

    @property
    def record_id(self) -> str:
        return self.expertise.record_id


def items(session: Session) -> dict[str, Item]:
    """Everything this identity may see, earlier revisions included, oldest first."""
    found = {one.record_id: one for one in session.all(Expertise)}
    replaced = {one.supersedes: one.change for one in found.values() if one.supersedes}
    changes: dict[str, list[StatusChange]] = {}
    for change in session.all(StatusChange):
        changes.setdefault(change.expertise_id, []).append(change)
    shelf = {}
    for name, one in found.items():
        history = tuple(changes.get(name, ()))
        status = history[-1].status if history else Status.CAPTURED
        ended = history[-1].change if history else None
        if name in replaced and status is not Status.WITHDRAWN:
            status, ended = Status.SUPERSEDED, replaced[name]
        shelf[name] = Item(one, status, history, ended)
    return shelf


def usable(session: Session, purpose: Purpose, task_family: str | None = None) -> list[Item]:
    """Only what a named person approved, and only for what it was given for. What came from a
    disputed item waits until that is settled."""
    shelf = items(session)
    open_still = {name for name, one in shelf.items() if one.status is Status.DISPUTED}
    ended = stopped(session) | _with_descendants(shelf, open_still)
    return [
        one
        for name, one in shelf.items()
        if one.status is Status.APPROVED
        and one.expertise.form is not Form.OPEN_QUESTION
        and name not in ended
        and purpose in one.expertise.uses
        and task_family in (None, one.expertise.task_family)
    ]


def declare(
    session: Session, record_id: str, status: Status, reason: str, change: Change | None = None
) -> StatusChange:
    """Say where an item stands, under the name of whoever holds the session."""
    item = items(session).get(record_id)
    if item is None:
        raise ContractError("not_found", record_id)
    if status not in _MOVES[item.status]:
        raise ContractError("wrong_step", f"{record_id} is {item.status} and cannot be {status}")
    who = session.identity.name
    if (
        status is Status.APPROVED
        and who == item.expertise.author
        and item.expertise.basis is not Basis.JUDGEMENT
    ):
        raise PolicyViolation(
            "own_word", f"{who} cannot approve their own account of what the company does"
        )
    said = StatusChange(
        scope_id=session.policy.scope_id,
        provenance=LIBRARY,
        expertise_id=record_id,
        number=len(item.history) + 1,
        status=status,
        by=who,
        reason=reason,
        change=change,
    )
    session.append(said)
    return said


def note_made(
    session: Session, kind: MadeKind, content: str, label: str, behind: Iterable[str]
) -> Made:
    """Remember what an example, rubric or test was made from. Only approved items count, and a
    test shares none with anything else."""
    shelf, behind = items(session), tuple(behind)
    purpose = Purpose.TEST if kind is MadeKind.TEST else Purpose.TRAIN
    for name in behind:
        item = shelf.get(name)
        if item is None or item.status is not Status.APPROVED:
            raise PolicyViolation("not_approved", f"{name} may not be used yet, or no longer")
        if purpose not in item.expertise.uses:
            raise PolicyViolation("wrong_use", f"{name} was not given for this")
    made = Made(
        scope_id=session.policy.scope_id,
        provenance=LIBRARY,
        kind=kind,
        content=content,
        label=label,
        expertise_ids=behind,
    )
    stored = session.append(made).record
    assert isinstance(stored, Made)
    return stored


@dataclass(frozen=True)
class Impact:
    """Everything that depends on an item."""

    # The item with its earlier revisions, and the items that came from any of them.
    items: tuple[str, ...]
    made: tuple[Made, ...]
    built: Affected
    # Affected models that handle work now.
    in_use: tuple[str, ...] = ()

    def labels(self, kind: MadeKind) -> tuple[str, ...]:
        return tuple(sorted(one.label for one in self.made if one.kind is kind))


@dataclass(frozen=True)
class Todo:
    what: str
    about: tuple[str, ...] = field(default=())


def impact_of(session: Session, record_id: str, in_use: Iterable[str] = ()) -> Impact:
    """in_use names the models that handle work, by their digests."""
    if session.identity.role is not Role.EVALUATOR:
        raise PolicyViolation("role_denied", "only an evaluator sees everything built on an item")
    shelf = items(session)
    if record_id not in shelf:
        raise ContractError("not_found", record_id)
    behind = _with_earlier(shelf, record_id)
    behind = _with_descendants(shelf, behind)
    made = tuple(one for one in session.all(Made) if behind & set(one.expertise_ids))
    built = built_on(session, behind)
    return Impact(
        tuple(name for name in shelf if name in behind),
        made,
        built,
        tuple(sorted(set(in_use) & set(built.models))),
    )


def response(change: Change, impact: Impact) -> tuple[Todo, ...]:
    """What a change calls for, in this order. Steps without a target are left out."""
    learned = (MadeKind.EXAMPLE, MadeKind.PREFERENCE, MadeKind.PRACTICE_TASK, MadeKind.RUBRIC)
    material = tuple(label for kind in learned for label in impact.labels(kind))
    tests, models = impact.labels(MadeKind.TEST), impact.built.models
    guard = impact.labels(MadeKind.PERMISSION) + impact.labels(MadeKind.STEP_CHECK)
    steps = {
        Change.NEW_FACT: [
            Todo("refresh what is looked up", impact.items),
            Todo("run these tests again", tests),
        ],
        Change.NEW_POLICY: [
            Todo("bring permissions and step checks up to date", guard),
            Todo("stop training on this material", material),
            Todo("write these tests again", tests),
            Todo("test these models again", models),
        ],
        Change.WRONG: [
            Todo("stop using everything made from it", material + tests + guard),
            Todo("keep these models from work until they pass a new test", models),
        ],
        Change.PERMISSION_WITHDRAWN: [
            Todo("stop using everything made from it", material + tests + guard),
            Todo("keep these models from work, and decide whether to train again", models),
        ],
        Change.SAFETY: [
            Todo("bring permissions and step checks up to date first", guard or impact.items),
            Todo("keep these models from work until they pass a new test", models),
            Todo("stop training on this material", material),
            Todo("write these tests again", tests),
        ],
    }
    return tuple(todo for todo in steps[change] if todo.about)


def stopped(session: Session) -> frozenset[str]:
    """Items whose end puts a stop to what was built on them, with all that came from them. An
    item also ends with the permission for the request that it came from."""
    shelf = items(session)
    gone = {one.task_id for one in session.all(Revocation)}
    gone |= {one.record_id for one in session.all(Correction) if one.task_id in gone}
    gone |= {one.record_id for one in session.all(Event) if one.task_id in gone} if gone else set()
    found = {
        name
        for name, item in shelf.items()
        if gone & {link.record_id for link in item.expertise.sources}
    }
    for name, item in shelf.items():
        if item.ended in _STOPS:
            found |= _with_earlier(shelf, name)
    return frozenset(_with_descendants(shelf, found))


def under_policy(session: Session, policy_version: str) -> list[Item]:
    """The items that rest on this version of the customer's policy."""
    return [
        one
        for one in items(session).values()
        if one.expertise.policy_version == policy_version
        and one.status not in (Status.SUPERSEDED, Status.WITHDRAWN)
    ]


def _with_earlier(shelf: dict[str, Item], name: str) -> set[str]:
    found, current = set[str](), shelf.get(name)
    while current is not None:
        found.add(current.record_id)
        current = shelf.get(current.expertise.supersedes or "")
    return found


def _with_descendants(shelf: dict[str, Item], names: set[str]) -> set[str]:
    found = set(names)
    # An item can only name older ones, so one pass in order reaches every generation.
    for name, item in shelf.items():
        if found & {link.record_id for link in item.expertise.sources}:
            found.add(name)
    return found
