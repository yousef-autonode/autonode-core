"""Makes demonstrations by sending attempts through the whole data path."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from autonode_core.contracts import Provenance
from autonode_core.data import near_key
from autonode_core.environments import Case, Receipt, run_attempt
from autonode_core.loop import Examples, Worked, opening, record_examples
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.measure import reserved_requests
from autonode_testbench.wording import PRACTICE

# Never used for measuring anything.
PRACTICE_SEED = 1
PROVENANCE = Provenance(source="simulator", producer="expert")


def practice_cases(count: int) -> list[Case]:
    reserved = reserved_requests()
    cases = generate_cases(PRACTICE_SEED, count, PRACTICE)
    return [case for case in cases if near_key(case.inputs["message"]) not in reserved]


def notes_for(cases: Iterable[Case], family: Family = HELPDESK) -> dict[str, str]:
    """The reviewer's note for each case, keyed by the opening message the model is shown."""
    return {opening(case): family.correction(case) for case in cases}


def expert_answers(family: Family, cases: Iterable[Case]) -> Iterator[tuple[Case, Receipt]]:
    spec, simulator = family.spec(), family.simulator()
    for case in cases:
        yield case, run_attempt(spec, simulator, case, family.expert(case)).receipt


def worked_by_expert(family: Family, cases: Iterable[Case]) -> list[Worked]:
    """Requests with the scripted expert's answer and note, as a customer's experts would give."""
    return [
        Worked(case, receipt, family.correction(case), why=family.explain(case))
        for case, receipt in expert_answers(family, cases)
    ]


def make_demonstrations(
    ledger: Ledger,
    policy: AccessPolicy,
    rows: Path,
    count: int,
    attempts: Mapping[str, Receipt] | None = None,
    provenance: Provenance = PROVENANCE,
    family: Family = HELPDESK,
    cases: Sequence[Case] | None = None,
    tag: str = "",
) -> Examples:
    """The scripted expert's attempts, or those given by case. Only correct ones become examples.

    Without cases, that many helpdesk requests are made up.
    """
    chosen = practice_cases(count) if cases is None else cases
    if attempts is None:
        taken = list(expert_answers(family, chosen))
    else:
        taken = [(case, attempts[case.case_id]) for case in chosen if case.case_id in attempts]
    work = family.spec(), family.simulator(), family.reward()
    made = record_examples(ledger, policy, rows, work, family.duplicate_on, taken, provenance, tag)
    if len(taken) < len(chosen):
        made.rejected["not_attempted"] += len(chosen) - len(taken)
    return made
