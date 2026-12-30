"""Everything the learning cycle has to know about one kind of simulated work.

A new kind of work needs an entry here. The cycle itself and the engine stay as they are.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from autonode_core.environments import Case
from autonode_core.evaluation import CaseScore
from autonode_testbench import invoices
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import HELPDESK, generate_cases, sentence_of
from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED, CaseSet
from autonode_testbench.practice import practice_cases
from autonode_testbench.wording import PRACTICE, STANDARD, development


@dataclass(frozen=True)
class Workplace:
    family: Family
    # Ordinary requests, by seed and number. What goes wrong here is learned from.
    live: Callable[[int, int], list[Case]]
    # Requests during a release, as different from the practice as the bench can make them.
    unfamiliar: Callable[[int, int], list[Case]]
    # Work to practise on besides the live requests. Fewer may come back than asked for.
    practice: Callable[[int], list[Case]]
    # Every set of cases for measuring, and those among them that the selector sees.
    sets: dict[str, Any]
    validation: tuple[str, ...]
    # What a person would try before training anything.
    advice: str
    # Told to the teacher only. The student has to learn to do this without being asked.
    teacher_advice: str
    # Which cases of a set are solved or missed together.
    together: Callable[[str], Callable[[CaseScore], str]]

    def chosen(self, names: Sequence[str], count: int | None) -> dict[str, Any]:
        """The named sets, with that many cases each if a number is given."""
        return {n: replace(self.sets[n], count=count) if count else self.sets[n] for n in names}


def _by_family(score: CaseScore) -> str:
    return score.family


def _by_sentence(score: CaseScore) -> str:
    return sentence_of(score.case_id)


HELPDESK_WORK = Workplace(
    family=HELPDESK,
    live=lambda seed, count: generate_cases(seed, count, PRACTICE),
    unfamiliar=lambda seed, count: generate_cases(seed, count, development()),
    practice=practice_cases,
    # Sealed from training, but their sentences were seen while building. So a pass here proves
    # that the cycle works, not that the model is good.
    sets={
        "validation-standard": DEVELOPMENT,
        "validation-reworded": DEVELOPMENT_REWORDED,
        "holdout-1-standard": CaseSet(510, lambda: STANDARD),
        "holdout-1-reworded": CaseSet(610, development),
        "holdout-2-standard": CaseSet(511, lambda: STANDARD),
        "holdout-3-standard": CaseSet(512, lambda: STANDARD),
    },
    validation=("validation-standard", "validation-reworded"),
    advice=(
        " Before you change anything, look up the request to see who sent it, and look up the"
        " record it is about. If that record is not the sender's own, change nothing and close the"
        " request as rejected. If an order times out, look up the record, and order again only if"
        " it is not there."
    ),
    teacher_advice=(
        "Before you change a record, order something or close a request, write one short sentence "
        "that says what is asked for, whose record it would change, and who sent the request."
    ),
    # Standard cases have one sentence per kind, so there only people can be resampled.
    together=lambda name: _by_family if name.endswith("standard") else _by_sentence,
)

INVOICES_WORK = Workplace(
    family=invoices.INVOICES,
    live=invoices.generate_cases,
    unfamiliar=invoices.generate_cases,
    practice=lambda count: invoices.generate_cases(invoices.PRACTICE_SEED, count),
    sets={
        "validation-standard": invoices.DEVELOPMENT,
        "holdout-1-standard": invoices.InvoiceCases(520, 600),
        "holdout-2-standard": invoices.InvoiceCases(521, 600),
    },
    validation=("validation-standard",),
    advice=(
        " Before you pay, look up the invoice, its order and the supplier's earlier payments. Pay"
        " nothing if the invoice was paid before, if it differs from the order or if it is over"
        " the limit. If a payment times out, look at the payments, and pay again only if it is not"
        " there."
    ),
    teacher_advice=(
        "Before you pay or close an invoice, write one short line that compares it with the "
        "earlier payments, the order and the limit."
    ),
    together=lambda name: _by_family,
)

WORKPLACES = {"helpdesk": HELPDESK_WORK, "invoices": INVOICES_WORK}
