"""Scoring attempts from their receipts, so anyone holding the receipts can repeat the score."""

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from autonode_core.contracts.base import Contract, Identifier, Name
from autonode_core.environments.runner import AttemptStatus, Receipt


class CaseScore(Contract):
    case_id: Identifier
    family: Identifier
    slices: tuple[Name, ...] = ()
    success: bool
    errors: tuple[Name, ...] = ()
    invalid: bool = False


class Grader(Protocol):
    # Changes whenever scoring changes. Scores from different versions are not comparable.
    version: str

    def grade(self, receipt: Receipt) -> CaseScore: ...


def grade_all(grader: Grader, receipts: Iterable[Receipt]) -> list[CaseScore]:
    scores = []
    for receipt in receipts:
        score = grader.grade(receipt)
        if receipt.status is not AttemptStatus.FINISHED:
            # An attempt that never finished cannot count as a success, whatever state it left.
            score = score.model_copy(update={"success": False, "invalid": True})
        scores.append(score)
    return scores


def save_receipts(path: Path, receipts: Iterable[Receipt]) -> None:
    path.write_text("".join(r.model_dump_json() + "\n" for r in receipts), encoding="utf-8")


def load_receipts(path: Path) -> list[Receipt]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Receipt.model_validate_json(line) for line in lines]


def regrade(grader: Grader, receipts_path: Path) -> list[CaseScore]:
    """Repeat a score from stored receipts alone."""
    return grade_all(grader, load_receipts(receipts_path))
