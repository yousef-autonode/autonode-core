"""What the library holds, where each item stands, and what has to happen when one changes."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from autonode_core.contracts.expertise import (
    Change,
    Expertise,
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
from autonode_core.store.standing import (
    Item,
    Shelf,
    shelf_of,
    stopped_in,
    usable_in,
    with_descendants,
    with_earlier,
)

LIBRARY = Provenance(source="expertise_library", producer="people")


def items(session: Session) -> Shelf:
    """Everything this identity may see, earlier revisions included, oldest first."""
    gone = {one.task_id for one in session.all(Revocation)}
    if gone:
        about: list[Correction | Event] = [*session.all(Correction), *session.all(Event)]
        gone |= {one.record_id for one in about if one.task_id in gone}
    return shelf_of(session.all(Expertise), session.all(StatusChange), gone)


def usable(session: Session, purpose: Purpose, task_family: str | None = None) -> list[Item]:
    """Only what a named person approved, and only for what it was given for."""
    return [
        one
        for one in usable_in(items(session), purpose).values()
        if task_family in (None, one.expertise.task_family)
    ]


def declare(
    session: Session, record_id: str, status: Status, reason: str, change: Change | None = None
) -> StatusChange:
    """Say where an item stands, under the name of whoever holds the session."""
    item = items(session).get(record_id)
    if item is None:
        raise ContractError("not_found", record_id)
    said = StatusChange(
        scope_id=session.policy.scope_id,
        provenance=LIBRARY,
        expertise_id=record_id,
        number=len(item.history) + 1,
        status=status,
        by=session.identity.name,
        about_test=Purpose.TEST in item.expertise.uses,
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
    made = Made(
        scope_id=session.policy.scope_id,
        provenance=LIBRARY,
        kind=kind,
        content=content,
        label=label,
        expertise_ids=tuple(behind),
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
    behind = with_earlier(shelf, record_id)
    behind = with_descendants(shelf, behind)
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
    return stopped_in(items(session))


def under_policy(session: Session, policy_version: str) -> list[Item]:
    """The items that rest on this version of the customer's policy."""
    return [
        one
        for one in items(session).values()
        if one.expertise.policy_version == policy_version
        and one.status not in (Status.SUPERSEDED, Status.WITHDRAWN)
    ]
