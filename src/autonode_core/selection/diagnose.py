"""Why did these cases fail, and would training help? Asked before any training is planned."""

from collections import Counter
from collections.abc import Sequence
from enum import StrEnum

from pydantic import Field

from autonode_core.contracts.base import Contract, Identifier
from autonode_core.errors import ContractError


class Cause(StrEnum):
    """In order of precedence: a case with a broken tool says nothing about the model."""

    TOOL_FAILURE = "tool_failure"
    MISSING_CONTEXT = "missing_context"
    POLICY_CONFLICT = "policy_conflict"
    POOR_LABEL = "poor_label"
    MODEL_BEHAVIOUR = "model_behaviour"


class Failure(Contract):
    """One failed case, with what the checks found."""

    case_id: Identifier
    # Causes outside the model that someone or something confirmed.
    found: frozenset[Cause] = frozenset()
    # Whether a trusted agent solved the same case from the same start. None if nobody tried.
    solvable: bool | None = None
    # Whether a simple change of instructions or tools solved it. None if nobody tried.
    repaired: bool | None = None


class NextStep(StrEnum):
    NOTHING = "nothing"
    INVESTIGATE = "investigate"
    FIX_OUTSIDE = "fix_outside"
    REPAIR = "repair"
    TRAIN = "train"


class DiagnosisPolicy(Contract):
    minimum_failures: int = Field(ge=1)
    # With a larger share of failures caused outside the model, fix those first.
    maximum_outside_share: float = Field(ge=0, lt=1)
    # A repair that solves at least this share of the model's failures is used instead of training.
    enough_repaired: float = Field(gt=0, le=1)


class Diagnosis(Contract):
    next_step: NextStep
    reason: str
    causes: dict[Cause, int]
    unexplained: int
    # The failures that training could address.
    trainable: tuple[Identifier, ...]


def cause_of(failure: Failure) -> Cause | None:
    """None means unexplained: nobody showed that the case can be solved at all."""
    for cause in Cause:
        if cause in failure.found:
            return cause
    return Cause.MODEL_BEHAVIOUR if failure.solvable else None


def diagnose(failures: Sequence[Failure], policy: DiagnosisPolicy) -> Diagnosis:
    if len({f.case_id for f in failures}) != len(failures):
        raise ContractError("repeated_case", "each failed case must be listed once")
    causes = [cause_of(failure) for failure in failures]
    counts = Counter(cause for cause in causes if cause is not None)
    unexplained = causes.count(None)
    ours = [f for f, c in zip(failures, causes, strict=True) if c is Cause.MODEL_BEHAVIOUR]
    outside = len(failures) - len(ours) - unexplained
    tried = [f for f in ours if f.repaired is not None]
    repaired = sum(bool(f.repaired) for f in tried)

    if len(failures) < policy.minimum_failures:
        step, reason = NextStep.NOTHING, f"only {len(failures)} failures"
    elif outside > policy.maximum_outside_share * len(failures):
        step, reason = NextStep.FIX_OUTSIDE, f"{outside} of {len(failures)} not the model's doing"
    elif len(ours) < policy.minimum_failures:
        step = NextStep.INVESTIGATE
        reason = f"only {len(ours)} failures are known to be the model's, {unexplained} unexplained"
    elif not tried:
        step, reason = NextStep.INVESTIGATE, "no simple repair has been tried yet"
    elif repaired >= policy.enough_repaired * len(tried):
        step, reason = NextStep.REPAIR, f"a simple repair solved {repaired} of {len(tried)}"
    else:
        step, reason = NextStep.TRAIN, f"a simple repair solved only {repaired} of {len(tried)}"
    return Diagnosis(
        next_step=step,
        reason=reason,
        causes=dict(counts),
        unexplained=unexplained,
        trainable=tuple(f.case_id for f in ours),
    )
