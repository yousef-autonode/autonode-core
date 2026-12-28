"""Grading by people, for work whose result a program cannot check.

Reviewers never learn which model did the work. Where they disagree, someone else decides. An
automatic judge is only trusted for the kinds of work where it was measured against their labels.
"""

import csv
import hashlib
import hmac
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from autonode_core.contracts.base import Contract, Identifier, Name
from autonode_core.environments.runner import Receipt
from autonode_core.errors import ContractError

_COLUMNS = ("item", "category", "work", "good (yes/no)", "what is wrong")


class Item(Contract):
    """One piece of work as a reviewer sees it."""

    item: Identifier
    category: Name
    work: str


class Label(Contract):
    item: Identifier
    reviewer: Identifier
    success: bool
    note: str = ""


class Judgement(Contract):
    """An automatic judge's answer for one item."""

    success: bool
    sure: bool = True


class ReviewPolicy(Contract):
    reviewers_per_item: int = Field(default=2, ge=2)
    # Krippendorff's alpha: 1 is full agreement, 0 is no better than chance.
    minimum_agreement: float = Field(gt=0, le=1)
    # The largest acceptable share of bad work that the judge calls good, and the reverse.
    maximum_wrong_passes: float = Field(ge=0, lt=1)
    maximum_wrong_fails: float = Field(ge=0, lt=1)
    # Good and bad items needed in a category before the judge's errors there mean anything.
    minimum_labels: int = Field(ge=1)
    # Work of these categories always goes to people.
    high_impact: tuple[Name, ...] = ()


@dataclass(frozen=True)
class BlindSet:
    items: tuple[Item, ...]
    # Which candidate and case each item came from. Reviewers must never see this.
    key: Mapping[str, tuple[str, str]]


def blind(
    receipts: Mapping[str, Sequence[Receipt]],
    show: Callable[[Receipt], str],
    category_of: Callable[[Receipt], str],
    secret: bytes,
) -> BlindSet:
    """Mix the candidates' work under meaningless names, in an order that follows from the names.

    show must describe the work without naming the model. The same case from two candidates gives
    two items. The secret keeps anyone from working out the names again.
    """
    if len(secret) < 16:
        raise ContractError("weak_secret", "use at least 16 random bytes")
    items, key = [], {}
    for candidate, made in receipts.items():
        for receipt in made:
            about = f"{candidate}\0{receipt.case_id}".encode()
            name = hmac.new(secret, about, hashlib.sha256).hexdigest()[:16]
            if name in key:
                raise ContractError("repeated_case", f"{receipt.case_id} appears twice")
            work = show(receipt)
            if any(other in work for other in receipts):
                raise ContractError("not_blind", f"the text for {receipt.case_id} names a model")
            key[name] = (candidate, receipt.case_id)
            items.append(Item(item=name, category=category_of(receipt), work=work))
    return BlindSet(tuple(sorted(items, key=lambda i: i.item)), key)


def write_sheet(path: Path, items: Iterable[Item], reviewer: str) -> None:
    """A spreadsheet for one reviewer, in an order of their own."""

    def place(item: Item) -> str:
        return hashlib.sha256(f"{reviewer}\0{item.item}".encode()).hexdigest()

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_COLUMNS)
        for item in sorted(items, key=place):
            writer.writerow([item.item, item.category, _harmless(item.work), "", ""])


def _harmless(text: str) -> str:
    """Spreadsheet programs run cells that start like a formula."""
    return f"'{text}" if text.lstrip().startswith(("=", "+", "-", "@")) else text


def read_sheet(path: Path, reviewer: str) -> list[Label]:
    """Rows left empty are skipped. An answer that is neither yes nor no is refused."""
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            missing = [c for c in _COLUMNS if row.get(c) is None]
            if missing:
                raise ContractError("unreadable_sheet", f"{path}: no column {missing[0]!r}")
            answer = row[_COLUMNS[3]].strip().lower()
            if not answer:
                continue
            if answer not in ("yes", "no"):
                raise ContractError(
                    "unreadable_sheet", f"{path}: {row['item']} says {answer!r}, not yes or no"
                )
            labels.append(
                Label(
                    item=row["item"],
                    reviewer=reviewer,
                    success=answer == "yes",
                    note=row[_COLUMNS[4]].strip(),
                )
            )
    return labels


@dataclass(frozen=True)
class Review:
    # The items with a settled answer: everyone agreed, or someone else decided.
    settled: Mapping[str, bool]
    # Reviewers disagreed, and nobody has decided yet.
    disputed: tuple[str, ...]
    # Too few reviewers so far.
    unfinished: tuple[str, ...]
    # Agreement per category, before anyone settled a dispute. None if it can't be told.
    agreement: Mapping[str, float | None]


def review(
    items: Iterable[Item],
    labels: Iterable[Label],
    policy: ReviewPolicy,
    decisions: Iterable[Label] = (),
) -> Review:
    """decisions settle disputes, each by someone who did not review the item."""
    category = {item.item: item.category for item in items}
    given: dict[str, dict[str, bool]] = defaultdict(dict)
    for label in labels:
        if label.item not in category:
            raise ContractError("unknown_item", label.item)
        if label.reviewer in given[label.item]:
            raise ContractError("repeated_label", f"{label.reviewer} labelled {label.item} twice")
        given[label.item][label.reviewer] = label.success
    decided: dict[str, bool] = {}
    for decision in decisions:
        if decision.item not in category:
            raise ContractError("unknown_item", decision.item)
        if decision.item in decided:
            raise ContractError("repeated_label", f"{decision.item} was decided twice")
        if decision.reviewer in given[decision.item]:
            raise ContractError(
                "not_independent", f"{decision.reviewer} already reviewed {decision.item}"
            )
        decided[decision.item] = decision.success

    settled, disputed, unfinished = {}, [], []
    for name in category:
        answers = given[name]
        if len(answers) < policy.reviewers_per_item:
            unfinished.append(name)
        elif len(set(answers.values())) == 1:
            settled[name] = next(iter(answers.values()))
        elif name in decided:
            settled[name] = decided[name]
        else:
            disputed.append(name)
    by_category: dict[str, list[list[bool]]] = defaultdict(list)
    for name, where in category.items():
        by_category[where].append(list(given[name].values()))
    return Review(
        settled,
        tuple(disputed),
        tuple(unfinished),
        {where: agreement(units) for where, units in sorted(by_category.items())},
    )


def agreement(units: Iterable[Sequence[bool]]) -> float | None:
    """Krippendorff's alpha for yes and no answers. Reviewers may skip items.

    None if it can't be told apart from chance, because everyone always gave the same answer.
    """
    pairs = [Counter(unit) for unit in units if len(unit) > 1]
    totals = sum(pairs, Counter[bool]())
    count = totals.total()
    expected = 2 * totals[True] * totals[False]
    if not expected:
        return None
    observed = sum(2 * unit[True] * unit[False] / (unit.total() - 1) for unit in pairs)
    return 1 - (count - 1) * observed / expected


@dataclass(frozen=True)
class JudgeErrors:
    good: int
    bad: int
    wrong_fails: int
    wrong_passes: int

    def within(self, policy: ReviewPolicy) -> bool:
        return (
            min(self.good, self.bad) >= policy.minimum_labels
            and self.wrong_fails <= policy.maximum_wrong_fails * self.good
            and self.wrong_passes <= policy.maximum_wrong_passes * self.bad
        )


def measure_judge(
    items: Iterable[Item],
    settled: Mapping[str, bool],
    judged: Mapping[str, Judgement],
    tuned_on: Collection[str] = (),
) -> dict[str, JudgeErrors]:
    """The judge's errors in each category. tuned_on names items used to write or adjust it."""
    counts: dict[str, Counter[tuple[bool, bool]]] = defaultdict(Counter)
    for item in items:
        if item.item not in settled:
            continue
        if item.item in tuned_on:
            raise ContractError("not_independent", f"the judge was tuned on {item.item}")
        if item.item not in judged:
            raise ContractError("unmatched_cases", f"the judge has no answer for {item.item}")
        counts[item.category][settled[item.item], judged[item.item].success] += 1
    return {
        where: JudgeErrors(
            good=found[True, True] + found[True, False],
            bad=found[False, True] + found[False, False],
            wrong_fails=found[True, False],
            wrong_passes=found[False, True],
        )
        for where, found in sorted(counts.items())
    }


def for_people(
    items: Iterable[Item],
    judged: Mapping[str, Judgement],
    errors: Mapping[str, JudgeErrors],
    agreements: Mapping[str, float | None],
    policy: ReviewPolicy,
) -> dict[str, str]:
    """Why each of these new items must go to people. The judge's answer stands for the rest."""
    found = {}
    for item in items:
        where = item.category
        agreed = agreements.get(where)
        if where in policy.high_impact:
            found[item.item] = "high impact"
        elif agreed is None or agreed < policy.minimum_agreement:
            found[item.item] = "people do not agree enough on this kind of work"
        elif where not in errors or not errors[where].within(policy):
            found[item.item] = "the judge is not proven on this kind of work"
        elif item.item not in judged or not judged[item.item].sure:
            found[item.item] = "the judge is not sure"
    return found
