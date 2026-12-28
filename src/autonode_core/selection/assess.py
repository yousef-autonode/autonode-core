"""Does the selector choose well? Compared with simpler ways to choose, on workflows new to it."""

from collections.abc import Sequence

from pydantic import Field

from autonode_core.contracts.base import Contract, Name
from autonode_core.errors import ContractError


class Truth(Contract):
    """What a fully trained recipe turned out to be worth on cases nobody chose with."""

    gain: float
    # Whether it met every requirement there.
    acceptable: bool


class Choice(Contract):
    # None keeps the incumbent.
    recipe: Name | None
    compute: float = Field(ge=0)


class Workflow(Contract):
    """One workflow on which every recipe was trained, and what each way of choosing picked."""

    name: Name
    truth: dict[Name, Truth]
    # By strategy, such as "selector", "always_sft", "fixed_rule" and "exhaustive".
    choices: dict[Name, Choice]


class StrategyReport(Contract):
    # Averages over workflows. An unacceptable choice is worth nothing: it would be rejected.
    gain: float
    missed_gain: float
    compute: float
    unacceptable: int
    abstained: int
    # Kept the incumbent although an acceptable improvement existed.
    abstained_wrongly: int


def assess(workflows: Sequence[Workflow]) -> dict[str, StrategyReport]:
    if not workflows:
        raise ContractError("no_workflows", "there is nothing to assess")
    strategies = workflows[0].choices.keys()
    if any(w.choices.keys() != strategies for w in workflows):
        raise ContractError("unmatched_strategies", "every strategy must face every workflow")
    return {name: _report([(w, w.choices[name]) for w in workflows]) for name in strategies}


def _report(faced: list[tuple[Workflow, Choice]]) -> StrategyReport:
    gains, missed, unacceptable, abstained, wrongly = 0.0, 0.0, 0, 0, 0
    for workflow, choice in faced:
        best = max([0.0, *(t.gain for t in workflow.truth.values() if t.acceptable)])
        gain = 0.0
        if choice.recipe is None:
            abstained += 1
            wrongly += best > 0
        elif choice.recipe not in workflow.truth:
            raise ContractError("unknown_recipe", f"{choice.recipe} on {workflow.name}")
        elif workflow.truth[choice.recipe].acceptable:
            gain = workflow.truth[choice.recipe].gain
        else:
            unacceptable += 1
        gains += gain
        missed += best - gain
    return StrategyReport(
        gain=gains / len(faced),
        missed_gain=missed / len(faced),
        compute=sum(choice.compute for _, choice in faced) / len(faced),
        unacceptable=unacceptable,
        abstained=abstained,
        abstained_wrongly=wrongly,
    )
