"""What a candidate must prove, fixed before anyone sees its results."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from autonode_core.contracts.base import SORTED, Contract, Identifier, Name
from autonode_core.contracts.records import Split
from autonode_core.errors import PolicyViolation


class Automation(StrEnum):
    PROMOTE = "promote"
    ROLLBACK = "rollback"


class AcceptancePolicy(Contract):
    """Evaluations and releases record this policy's digest, so changing it is visible."""

    scope_id: Identifier
    task_family: Name
    version: int = Field(ge=1)
    incumbent: Identifier
    minimum_gain: float = Field(gt=0, lt=1, description="As a fraction of cases")
    confidence: float = Field(ge=0.8, lt=1)
    minimum_cases: int = Field(ge=1)
    unacceptable_errors: tuple[Name, ...]
    # Blocks a candidate that merely repeats the incumbent's serious errors. It holds for all cases
    # and within each kind, because most kinds cannot go wrong this way and would hide the error.
    maximum_unacceptable_rate: float = Field(ge=0, le=1)
    # The most any kind of case may fall below the incumbent. Averages can hide such a loss.
    maximum_slice_loss: float | None = Field(default=None, ge=0, le=1)
    retention_checks: tuple[Name, ...] = ()
    maximum_latency_ms: int = Field(gt=0)
    maximum_invalid_output_rate: float = Field(ge=0, le=1)
    allowed_automation: Annotated[frozenset[Automation], SORTED] = frozenset()
    automatic_release_evidence: Annotated[frozenset[Split], SORTED] = frozenset()
    approved_by: Identifier | None = None

    @model_validator(mode="after")
    def _automatic_promotion_needs_private_evidence(self) -> Self:
        if Split.TRAIN in self.automatic_release_evidence:
            raise ValueError("training data cannot authorise a release")
        if (
            Automation.PROMOTE in self.allowed_automation
            and Split.RELEASE not in self.automatic_release_evidence
        ):
            raise ValueError("automatic promotion must require release evidence")
        return self

    def require_automatic(self, action: Automation, evidence: frozenset[Split]) -> None:
        if self.approved_by is None:
            raise PolicyViolation("policy_not_approved", "nobody has approved this policy")
        if action not in self.allowed_automation:
            raise PolicyViolation("automation_not_allowed", action)
        missing = self.automatic_release_evidence - evidence
        if action is Automation.PROMOTE and missing:
            raise PolicyViolation("missing_evidence", ", ".join(sorted(missing)))
