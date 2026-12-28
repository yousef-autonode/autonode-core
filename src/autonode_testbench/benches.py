"""The kinds of work the jobs can train and measure on, by name."""

from collections.abc import Callable
from dataclasses import dataclass

from autonode_core.environments import Case
from autonode_testbench import invoices
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import HELPDESK
from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED, Cases
from autonode_testbench.practice import practice_cases


@dataclass(frozen=True)
class Bench:
    family: Family
    # How many to make up. Fewer may come back, without those kept for measuring.
    practice: Callable[[int], list[Case]]
    development: dict[str, Cases]


BENCHES = {
    "helpdesk": Bench(
        HELPDESK,
        practice_cases,
        {"standard": DEVELOPMENT, "reworded": DEVELOPMENT_REWORDED},
    ),
    "invoices": Bench(
        invoices.INVOICES,
        lambda count: invoices.generate_cases(invoices.PRACTICE_SEED, count),
        {"standard": invoices.DEVELOPMENT},
    ),
}
