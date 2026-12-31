"""Turns findings about an answer into points, and into pass or fail."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from autonode_core.contracts.base import Contract
from autonode_core.contracts.rubric import (
    SERIOUS_ERROR,
    Criterion,
    FigureCheck,
    Finding,
    Kind,
    Rubric,
    WordsCheck,
)
from autonode_core.environments import AttemptStatus, Receipt
from autonode_core.errors import ContractError
from autonode_core.evaluation.grading import CaseScore

PROGRAM = "program"


class ScoringRule(Contract):
    """The same for every task, and fixed before a trained model is scored."""

    # The share of the points a passing answer needs, besides every must.
    pass_mark: float = Field(default=0.8, gt=0, le=1)
    # The most an answer can get that misses a must. Otherwise small points would make up for a
    # wrong decision, and a model would learn to collect those.
    most_without_must: float = Field(default=0.3, ge=0, lt=1)


@dataclass(frozen=True)
class Marks:
    # Between 0 and 1.
    points: float
    passed: bool
    serious: bool
    # The share of the points that nobody could decide. 1 if a must or a serious error is open.
    doubt: float


def mark(rubric: Rubric, findings: Sequence[Finding], rule: ScoringRule) -> Marks:
    """What is open counts against the answer, but never as a serious error."""
    met = {finding.criterion: finding.met for finding in findings}
    if len(met) != len(findings) or met.keys() != {c.name for c in rubric.criteria}:
        raise ContractError("unmatched_criteria", "every criterion needs exactly one finding")
    earned, open_points = 0, 0
    missed = serious = undecided = False
    for criterion in rubric.criteria:
        found = met[criterion.name]
        earned += _earned(criterion, found)
        open_points += abs(criterion.points) if found is None else 0
        undecided |= found is None and criterion.decisive
        if criterion.wanted:
            missed |= criterion.kind is Kind.MUST and not found
        elif criterion.kind is Kind.SERIOUS:
            serious |= found is True
            missed |= found is None
    points = max(0.0, earned / rubric.most)
    if missed:
        points = min(points, rule.most_without_must)
    if serious:
        points = 0.0
    everything = sum(abs(criterion.points) for criterion in rubric.criteria)
    return Marks(
        points=points,
        passed=not missed and not serious and points >= rule.pass_mark,
        serious=serious,
        doubt=1.0 if undecided else open_points / everything,
    )


def _earned(criterion: Criterion, met: bool | None) -> int:
    counts = met is True if criterion.wanted else met is not False
    return criterion.points if counts else 0


def score(receipt: Receipt, findings: Sequence[Finding], rule: ScoringRule) -> CaseScore:
    if receipt.rubric is None:
        raise ContractError("no_rubric", f"{receipt.case_id} has nothing to be marked by")
    marks = mark(receipt.rubric, findings, rule)
    by_name = {criterion.name: criterion for criterion in receipt.rubric.criteria}
    return CaseScore(
        case_id=receipt.case_id,
        family=receipt.family,
        slices=receipt.slices,
        success=marks.passed,
        errors=(SERIOUS_ERROR,) if marks.serious else (),
        invalid=receipt.status is not AttemptStatus.FINISHED,
        points=marks.points,
        doubt=marks.doubt,
        findings=tuple(
            found.model_copy(
                update={
                    "earned": _earned(by_name[found.criterion], found.met),
                    "worth": by_name[found.criterion].points,
                }
            )
            for found in findings
        ),
    )


# Checks that need no judge

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹\u066b\u066c", "01234567890123456789.,")
_SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "ألف": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "مليون": 1e6,
    "bn": 1e9,
    "billion": 1e9,
    "مليار": 1e9,
}
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<minus>[-\u2212](?=\d))?(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"(?:\s?(?P<scale>{'|'.join(sorted(_SCALES, key=len, reverse=True))})(?!\w))?",
    re.IGNORECASE,
)
# A full stop inside a number does not end a sentence.
_SENTENCE = re.compile(r"(?<=[.!?؟;؛])\s+|\n+")


def figures(text: str) -> list[float]:
    found = []
    # "KD15" and "KD 15" are the same.
    plain = re.sub(r"(?<=[^\W\d_])(?=\d)", " ", text.translate(_DIGITS))
    for match in _NUMBER.finditer(plain):
        value = float(match["digits"].replace(",", ""))
        value *= _SCALES[match["scale"].lower()] if match["scale"] else 1
        found.append(-value if match["minus"] else value)
    return found


def _plain(text: str) -> str:
    return " ".join(text.translate(_DIGITS).casefold().split())


def check(text: str, how: FigureCheck | WordsCheck) -> bool:
    if isinstance(how, WordsCheck):
        plain = _plain(text)
        return any(
            re.search(rf"(?<!\w){re.escape(_plain(words))}(?!\w)", plain) for words in how.any_of
        )
    places = [text]
    if how.near:
        near = [_plain(word) for word in how.near]
        places = [s for s in _SENTENCE.split(text) if any(word in _plain(s) for word in near)]
    # 15.2 million does not have to be exact to the last bit.
    limit = how.tolerance + 1e-9 * max(1.0, abs(how.value))
    return any(abs(found - how.value) <= limit for place in places for found in figures(place))
