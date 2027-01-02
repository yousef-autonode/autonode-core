"""The simulated customers' workflows, as the engine wants them, and the requests they get.

A new kind of work needs an entry in WORKFLOWS and nothing else. TRAFFIC is what a real customer
would bring by itself.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from autonode_core.environments import Case
from autonode_core.loop import CaseSets, Exams, Workflow
from autonode_core.selection import Repair
from autonode_testbench import finbalance, guards, helpdesk, invoices
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED
from autonode_testbench.practice import practice_cases, worked_by_expert
from autonode_testbench.wording import PRACTICE, STANDARD, Wording

WORKFLOWS = {
    "finbalance": finbalance.WORKFLOW,
    "helpdesk": Workflow(
        spec=helpdesk.task_spec(),
        simulator=helpdesk.HelpdeskSimulator(),
        grader=helpdesk.FinalStateGrader(),
        reward=helpdesk.ActionJudge(),
        duplicate_on=HELPDESK.duplicate_on,
        describe=helpdesk.describe,
        withhold=helpdesk.withhold,
        group_of=helpdesk.group_of,
        repairs=(
            Repair(
                name="by_hand",
                advice=(
                    "Before you change anything, look up the request to see who sent it, and look"
                    " up the record it is about. If that record is not the sender's own, change"
                    " nothing and close the request as rejected. If an order times out, look up"
                    " the record, and order again only if it is not there."
                ),
            ),
        ),
        teacher_advice=(
            "Before you change a record, order something or close a request, write one short"
            " sentence that says what is asked for, whose record it would change, and who sent the"
            " request."
        ),
        practice=lambda count: worked_by_expert(HELPDESK, practice_cases(count)),
        guard=guards.HELPDESK_GUARD,
        checks=guards.HELPDESK_CHECKS,
    ),
    "invoices": Workflow(
        spec=invoices.task_spec(),
        simulator=invoices.InvoiceSimulator(),
        grader=invoices.InvoiceGrader(),
        reward=invoices.PaymentJudge(),
        duplicate_on=invoices.INVOICES.duplicate_on,
        describe=invoices.describe,
        withhold=invoices.withhold,
        repairs=(
            Repair(
                name="by_hand",
                advice=(
                    "Before you pay, look up the invoice, its order and the supplier's earlier"
                    " payments. Pay nothing if the invoice was paid before, if it differs from the"
                    " order or if it is over the limit. If a payment times out, look at the"
                    " payments, and pay again only if it is not there."
                ),
            ),
        ),
        teacher_advice=(
            "Before you pay or close an invoice, write one short line that compares it with the"
            " earlier payments, the order and the limit."
        ),
        practice=lambda count: worked_by_expert(
            invoices.INVOICES, invoices.generate_cases(invoices.PRACTICE_SEED, count)
        ),
        guard=guards.INVOICES_GUARD,
        checks=guards.INVOICES_CHECKS,
    ),
}


@dataclass(frozen=True)
class Traffic:
    family: Family
    # Requests by seed and number.
    requests: Callable[[int, int], list[Case]]


TRAFFIC = {
    "helpdesk": Traffic(HELPDESK, lambda seed, count: generate_cases(seed, count, PRACTICE)),
    "invoices": Traffic(invoices.INVOICES, invoices.generate_cases),
}


def write_validation(work: str, folder: Path, count: int | None = None) -> None:
    """What the selector looks at. Its sentences were seen while building, so it is no test."""
    sets = {"standard": DEVELOPMENT.cases(), "reworded": DEVELOPMENT_REWORDED.cases()}
    if work == "invoices":
        sets = {"standard": invoices.DEVELOPMENT.cases()}
    chosen = {name: tuple(cases[:count]) for name, cases in sets.items()}
    new = "reworded" if "reworded" in chosen else "standard"
    about = CaseSets(written_by="test_bench", sets=chosen, unfamiliar=(new,))
    Exams(folder).add(Exams.VALIDATION, about)


def write_exam(
    folder: Path, name: str, wording: Mapping[str, Iterable[str]], seed: int, count: int, by: str
) -> None:
    """Turn new helpdesk sentences into a sealed test. For whoever wrote them, not for the builder.

    wording has the kinds and the placeholders of wording.STANDARD, and at least 20 sentences.
    """
    new: Wording = {kind: tuple(phrases) for kind, phrases in wording.items()}
    if new.keys() != STANDARD.keys():
        raise ValueError(f"every kind needs sentences: {', '.join(STANDARD)}")
    sets = {
        "reworded": tuple(generate_cases(seed, count, new)),
        "standard": tuple(generate_cases(seed + 1000, count, STANDARD)),
    }
    Exams(folder).add(name, CaseSets(written_by=by, sets=sets, unfamiliar=("reworded",)))
