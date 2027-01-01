"""What the records themselves say about a new case, without any model.

An expert's words about one case say more than the decision: which facts do not matter, and from
which value on the decision is another. Each of these is a case of its own. Many small decision
trees that fit all of them then look at the new case. Where they agree, the records settle it.
Where they do not, the records leave it open, and nothing is guessed.
"""

import random
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

from pydantic import JsonValue

from autonode_core.contracts.expertise import ChangedFact, Expertise, Form

Known = Mapping[str, JsonValue]


@dataclass(frozen=True)
class Said:
    """None if the records leave it open."""

    decision: str | None
    why: str = ""


class Recaller(Protocol):
    def decide(self, known: Known) -> Said: ...


@dataclass(frozen=True)
class Contradiction:
    """Two items that cannot both hold for this case."""

    items: tuple[str, str]
    authors: tuple[str, str]
    known: dict[str, JsonValue]
    decisions: tuple[str, str]


def same_words(one: str, other: str) -> bool:
    return " ".join(one.casefold().split()).strip(".") == " ".join(other.casefold().split()).strip(
        "."
    )


def contradictions(
    records: Sequence[Expertise], same: Callable[[str, str], bool] = same_words
) -> list[Contradiction]:
    """An expert can only speak about one change at a time. So where two facts matter together,
    a different decision is no contradiction, and is not reported as one."""
    decisions = [one for one in records if one.form is Form.DECISION]
    found, seen = [], set[frozenset[str]]()
    for claim in decisions:
        for case in decisions:
            pair = frozenset((claim.record_id, case.record_id))
            if claim is case or pair in seen:
                continue
            said = _carried_over(claim, case.known)
            if said is None or same(said, case.statement):
                continue
            if _apart(case, claim.known) > 1:
                continue
            seen.add(pair)
            found.append(
                Contradiction(
                    (claim.record_id, case.record_id),
                    (claim.author, case.author),
                    case.known,
                    (said, case.statement),
                )
            )
    return found


def _carried_over(claim: Expertise, known: Known) -> str | None:
    """What this item says about another case. Nothing if more than one thing is different."""
    moved = []
    told = _told(claim)
    for name in claim.known.keys() | known.keys():
        before, now = claim.known.get(name), known.get(name)
        if before == now and type(before) is type(now):
            continue
        changes = told.get(name, [])
        if any(_within(one, now) for one in changes):
            continue
        if changes and all(not one.changes_the_decision for one in changes):
            moved.append(claim.statement)
        elif hit := [one for one in changes if one.changes_the_decision and _reached(one, now)]:
            moved.append(hit[0].decision)
        else:
            return None
    return None if len(moved) > 1 else moved[0] if moved else claim.statement


def _apart(one: Expertise, known: Known) -> int:
    """How many facts of another case would change this decision, or might."""
    told, count = _told(one), 0
    for name in one.known.keys() | known.keys():
        before, now = one.known.get(name), known.get(name)
        if before == now and type(before) is type(now):
            continue
        changes = told.get(name)
        if changes is None:
            count += 1
        elif any(c.changes_the_decision for c in changes):
            count += not any(_within(c, now) for c in changes)
    return count


def _told(one: Expertise) -> dict[str, list[ChangedFact]]:
    found: dict[str, list[ChangedFact]] = {}
    for change in one.changed:
        found.setdefault(change.fact, []).append(change)
    return found


def _number(value: JsonValue) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _reached(change: ChangedFact, now: JsonValue) -> bool:
    if change.boundary and _number(now):
        before, after, value = _floats(change.before, change.after, now)
        return value >= after if after > before else value <= after
    return change.after == now and type(change.after) is type(now)


def _within(change: ChangedFact, now: JsonValue) -> bool:
    """Between the case itself and the boundary, where the decision stays as it was."""
    if not (change.boundary and _number(now)) or _reached(change, now):
        return False
    before, after, value = _floats(change.before, change.after, now)
    return before <= value < after if after > before else after < value <= before


def _floats(*values: JsonValue) -> list[float]:
    return [float(one) for one in values if isinstance(one, int | float)]


@dataclass(frozen=True)
class _Point:
    known: dict[str, JsonValue]
    decision: str
    item: str


def _points(records: Sequence[Expertise]) -> list[_Point]:
    """Every case that the records describe."""
    decisions = [one for one in records if one.form is Form.DECISION and one.known]
    values: dict[str, dict[str, JsonValue]] = {}
    for one in decisions:
        for name, value in one.known.items():
            values.setdefault(name, {})[repr(value)] = value
        for change in one.changed:
            if change.after is not None:
                values.setdefault(change.fact, {})[repr(change.after)] = change.after
    found = []
    for one in decisions:
        found.append(_Point(one.known, one.statement, one.record_id))
        for change in one.changed:
            others = list(values[change.fact].values())
            if not change.changes_the_decision and change.after is None:
                stays, moves = others, []
            elif change.boundary:
                stays = [_just_before(change), *(v for v in others if _within(change, v))]
                moves = [change.after, *(v for v in others if _reached(change, v))]
            else:
                stays, moves = [], [change.after]
            for decision, among in ((one.statement, stays), (change.decision, moves)):
                found += [
                    _Point({**one.known, change.fact: value}, decision, one.record_id)
                    for value in among
                ]
    return found


def _just_before(change: ChangedFact) -> JsonValue:
    before, after = change.before, change.after
    assert isinstance(before, int | float) and isinstance(after, int | float)
    step = 1 if isinstance(before, int) and isinstance(after, int) else 1e-6 * max(1, abs(after))
    return after - step if after > before else after + step


@dataclass(frozen=True)
class _Split:
    fact: str
    # A number splits below and from there on. Anything else splits into equal and not.
    value: JsonValue
    ordered: bool
    yes: "_Split | str | None"
    no: "_Split | str | None"


class Records:
    """Decides only what the decisions in the library settle."""

    def __init__(
        self,
        records: Sequence[Expertise],
        trees: int = 40,
        agreed: float = 0.9,
        seed: int = 0,
        same: Callable[[str, str], bool] = same_words,
    ) -> None:
        """agreed is the share of trees that have to say the same."""
        self.contradictions = contradictions(records, same)
        self._agreed = agreed
        points = [
            _Point(one.known, _one_of(one.decision, records, same), one.item)
            for one in _points(records)
        ]
        # Values that only one case has, such as its text, say nothing about others, unless the
        # expert named them.
        seen: dict[tuple[str, str], set[str]] = {}
        for one in records:
            for name, value in one.known.items():
                seen.setdefault((name, repr(value)), set()).add(one.record_id)
        telling = {key for key, by in seen.items() if len(by) > 1}
        for one in records:
            for change in one.changed:
                if change.changes_the_decision:
                    telling |= {(change.fact, repr(v)) for v in (change.before, change.after)}
        self._trees = []
        for number in range(trees if points else 0):
            rng = random.Random(f"{seed}/{number}")
            # Either side of a contradiction could be right, so each tree believes one.
            doubted = {rng.choice(one.items) for one in self.contradictions}
            self._trees.append(_grow([p for p in points if p.item not in doubted], telling, rng))

    def decide(self, known: Known) -> Said:
        votes = Counter(_follow(tree, known) for tree in self._trees)
        if not votes:
            return Said(None, "there are no decisions in the library yet")
        decision, count = votes.most_common(1)[0]
        if decision is None or count < self._agreed * len(self._trees):
            return Said(None, "the records leave this open")
        return Said(decision, f"{count} of {len(self._trees)} readings of the records agree")


def _one_of(decision: str, records: Sequence[Expertise], same: Callable[[str, str], bool]) -> str:
    """The first wording of a decision stands for all that mean the same."""
    for one in records:
        if one.form is Form.DECISION and same(one.statement, decision):
            return one.statement
    return decision


def _grow(
    points: list[_Point], telling: Set[tuple[str, str]], rng: random.Random
) -> _Split | str | None:
    if not points:
        return None
    if len({one.decision for one in points}) == 1:
        return points[0].decision
    best: tuple[float, str, JsonValue, bool] | None = None
    for name in sorted({name for one in points for name in one.known}):
        for mixed, value, ordered in _cuts(points, name, telling):
            # Nearly as good counts as good, so trees differ wherever the records allow it.
            mixed *= rng.uniform(1, 1.3)
            if best is None or mixed < best[0]:
                best = mixed, name, value, ordered
    if best is None:
        # The same case with two decisions.
        return None
    _, name, value, ordered = best
    if isinstance(value, list):
        # Anywhere between two cases is possible, so each tree picks a place.
        low, high = _floats(*value)
        value = low + (high - low) * rng.uniform(0.001, 1)
    sides: tuple[list[_Point], list[_Point]] = [], []
    for one in points:
        sides[not _goes(one.known, name, value, ordered)].append(one)
    return _Split(
        name, value, ordered, _grow(sides[0], telling, rng), _grow(sides[1], telling, rng)
    )


def _cuts(
    points: Sequence[_Point], name: str, telling: Set[tuple[str, str]]
) -> Iterator[tuple[float, JsonValue, bool]]:
    """Every way to split by this fact, and how mixed the decisions are on both sides. For numbers
    it gives the two neighbours between which the split is."""
    everything = Counter(one.decision for one in points)
    numbers: dict[float, Counter[str]] = {}
    others: dict[str, tuple[JsonValue, Counter[str]]] = {}
    for one in points:
        value = one.known.get(name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            numbers.setdefault(float(value), Counter())[one.decision] += 1
        else:
            others.setdefault(repr(value), (value, Counter()))[1][one.decision] += 1
    above = sum(numbers.values(), Counter[str]())
    for low, high in pairwise(sorted(numbers)):
        above -= numbers[low]
        yield _mixed(above) + _mixed(everything - above), [low, high], True
    if len(others) + bool(numbers) > 1:
        for key, (value, counted) in others.items():
            if (name, key) in telling:
                yield _mixed(counted) + _mixed(everything - counted), value, False


def _goes(known: Known, name: str, value: JsonValue, ordered: bool) -> bool:
    now = known.get(name)
    if ordered:
        return isinstance(now, int | float) and _number(now) and now >= float(value)  # type: ignore[arg-type]
    return now == value and type(now) is type(value)


def _mixed(counted: Counter[str]) -> float:
    """Gini impurity times size: zero if all decisions are the same."""
    total = counted.total()
    return total - sum(n * n for n in counted.values()) / total


def _follow(tree: _Split | str | None, known: Known) -> str | None:
    while isinstance(tree, _Split):
        tree = tree.yes if _goes(known, tree.fact, tree.value, tree.ordered) else tree.no
    return tree
