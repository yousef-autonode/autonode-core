"""Where each library item stands, worked out from the records, and what that allows.

The ledger checks every write against this, and the library reads it. It knows no session, so
whoever calls it decides which records it sees.
"""

from collections.abc import Iterable, Set
from dataclasses import dataclass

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
from autonode_core.contracts.records import DatasetVersion, Split
from autonode_core.errors import ConflictError, ContractError, PolicyViolation

# From where a person may move an item. Nothing comes back from withdrawn: a new item is made.
MOVES = {
    Status.CAPTURED: {Status.VERIFIED, Status.DISPUTED, Status.WITHDRAWN},
    Status.VERIFIED: {Status.APPROVED, Status.DISPUTED, Status.WITHDRAWN},
    Status.APPROVED: {Status.DISPUTED, Status.WITHDRAWN},
    Status.DISPUTED: {Status.VERIFIED, Status.WITHDRAWN},
    Status.SUPERSEDED: {Status.WITHDRAWN},
    Status.WITHDRAWN: set[Status](),
}
# After these, nothing that was built on the item may go on as if nothing had happened.
STOPS = {Change.WRONG, Change.PERMISSION_WITHDRAWN, Change.SAFETY}


@dataclass(frozen=True)
class Item:
    expertise: Expertise
    status: Status
    history: tuple[StatusChange, ...] = ()
    # Why it no longer holds: taken back, replaced by a later revision, or without permission.
    ended: Change | None = None

    @property
    def record_id(self) -> str:
        return self.expertise.record_id


Shelf = dict[str, Item]


def shelf_of(
    expertise: Iterable[Expertise], changes: Iterable[StatusChange], revoked: Set[str]
) -> Shelf:
    """revoked holds the requests without permission, and everything recorded about them."""
    found = {one.record_id: one for one in expertise}
    replaced = {one.supersedes: one.change for one in found.values() if one.supersedes}
    by_item: dict[str, list[StatusChange]] = {}
    for change in changes:
        by_item.setdefault(change.expertise_id, []).append(change)
    shelf: Shelf = {}
    for name, one in found.items():
        history = tuple(by_item.get(name, ()))
        status = history[-1].status if history else Status.CAPTURED
        ended = history[-1].change if history else None
        if name in replaced and status is not Status.WITHDRAWN:
            status, ended = Status.SUPERSEDED, replaced[name]
        shelf[name] = Item(one, status, history, ended)
    without = {name for name, one in shelf.items() if one.ended is Change.PERMISSION_WITHDRAWN}
    for name in derived(found.values(), revoked | without) & shelf.keys():
        one_item = shelf[name]
        shelf[name] = Item(
            one_item.expertise, Status.WITHDRAWN, one_item.history, Change.PERMISSION_WITHDRAWN
        )
    return shelf


def derived(expertise: Iterable[Expertise], sources: Set[str]) -> set[str]:
    """The sources with every item that came from them, also through a later revision."""
    found = set(sources)
    # An item can only name older ones, so one pass in order reaches every generation.
    for one in expertise:
        if one.supersedes in found or found & {link.record_id for link in one.sources}:
            found.add(one.record_id)
    return found


def with_earlier(shelf: Shelf, name: str) -> set[str]:
    found, current = set[str](), shelf.get(name)
    while current is not None:
        found.add(current.record_id)
        current = shelf.get(current.expertise.supersedes or "")
    return found


def with_descendants(shelf: Shelf, names: Set[str]) -> set[str]:
    """Items that name these as their source. A later revision stands for itself."""
    found = set(names)
    for name, item in shelf.items():
        if found & {link.record_id for link in item.expertise.sources}:
            found.add(name)
    return found


def stopped_in(shelf: Shelf) -> frozenset[str]:
    """Items whose end puts a stop to what was built on them, with all that came from them."""
    found = set[str]()
    for name, item in shelf.items():
        if item.ended in STOPS:
            found |= with_earlier(shelf, name)
    return frozenset(with_descendants(shelf, found))


def asked_about(shelf: Shelf, but: str | None = None) -> set[str]:
    """Items on a side of a question between experts that nobody has settled yet."""
    found = set[str]()
    for name, one in shelf.items():
        if (
            name != but
            and one.expertise.form is Form.OPEN_QUESTION
            and one.status is Status.CAPTURED
        ):
            sides = {
                link.record_id
                for link in one.expertise.sources
                if link.record_type == "expertise" and link.record_id in shelf
            }
            # With a single source it only asks for more about that item.
            found |= sides if len(sides) > 1 else set()
    return found


def usable_in(shelf: Shelf, purpose: Purpose) -> dict[str, Item]:
    """Only what a named person approved, and only for what it was given for. What is in dispute,
    or came from it, waits until every question about it is settled."""
    open_still = {name for name, one in shelf.items() if one.status is Status.DISPUTED}
    open_still |= asked_about(shelf)
    out = stopped_in(shelf) | with_descendants(shelf, open_still)
    return {
        name: one
        for name, one in shelf.items()
        if one.status is Status.APPROVED
        and one.expertise.form is not Form.OPEN_QUESTION
        and name not in out
        and purpose in one.expertise.uses
    }


def check_change(shelf: Shelf, change: StatusChange) -> None:
    item = shelf[change.expertise_id]
    if change.status not in MOVES[item.status]:
        raise ContractError(
            "wrong_step", f"{item.record_id} is {item.status} and cannot be {change.status}"
        )
    if change.number != len(item.history) + 1:
        raise ConflictError("retry_conflict", "somebody else moved this item in the meantime")
    if change.about_test != (Purpose.TEST in item.expertise.uses):
        raise ContractError("wrong_mark", "about_test has to say if the item is kept for tests")
    if change.status is Status.APPROVED and item.record_id in asked_about(shelf):
        raise ContractError("still_open", "experts disagree about it, and nobody has settled that")
    if (
        change.status is Status.APPROVED
        and change.by == item.expertise.author
        and item.expertise.basis is not Basis.JUDGEMENT
    ):
        raise PolicyViolation(
            "own_word", f"{change.by} cannot approve their own account of what the company does"
        )


def check_behind(shelf: Shelf, made: Made | DatasetVersion) -> None:
    """Only approved items count, and a test shares none with anything else."""
    if isinstance(made, Made):
        names, for_test = made.expertise_ids, made.kind is MadeKind.TEST
    else:
        names = made.source_expertise_ids
        for_test = made.split not in (Split.TRAIN, Split.VALIDATION)
    purpose = Purpose.TEST if for_test else Purpose.TRAIN
    fine = usable_in(shelf, purpose)
    for name in names:
        if name in fine:
            continue
        if purpose not in shelf[name].expertise.uses:
            raise PolicyViolation("wrong_use", f"{name} was not given for this")
        raise PolicyViolation("not_approved", f"{name} may not be used yet, or no longer")
