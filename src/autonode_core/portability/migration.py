"""Moving to a newer foundation model, only if that loses nothing."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from autonode_core.evaluation import CaseScore, compare, judge
from autonode_core.policy.acceptance import AcceptancePolicy


class Move(StrEnum):
    KEEP = "keep"
    # The newer model is good enough without any training.
    NEW_BASE = "new_base"
    NEW_CANDIDATE = "new_candidate"


@dataclass(frozen=True)
class Measured:
    """One model on the same cases as the others, scored by the same grader."""

    scores: Sequence[CaseScore]
    latency_ms: float
    retention: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class Migration:
    move: Move
    # Why each alternative was turned down.
    obstacles: dict[Move, tuple[str, ...]]
    # Cases that nobody can tell about, for each alternative. They count as not solved.
    unknown: dict[Move, str] = field(default_factory=dict)


def decide_migration(
    existing: Sequence[CaseScore],
    new_base: Measured,
    candidate: Measured | None,
    policy: AcceptancePolicy,
    maximum_loss: float,
    family_of: Callable[[CaseScore], str] = lambda score: score.family,
) -> Migration:
    """Compared with the release in use, not with its own untrained base.

    maximum_loss is what the customer accepts losing for a newer model, as a share of cases. Every
    other requirement of a release applies unchanged.
    """
    if maximum_loss < 0:
        raise ValueError("maximum_loss is a share of cases, so it cannot be negative")
    obstacles: dict[Move, tuple[str, ...]] = {}
    unknown: dict[Move, str] = {}
    options = {Move.NEW_BASE: new_base}
    if candidate is not None:
        options[Move.NEW_CANDIDATE] = candidate
    for move, measured in options.items():
        comparison = compare(existing, measured.scores, policy.confidence, family_of=family_of)
        verdict = judge(
            policy, comparison, measured.latency_ms, measured.retention, minimum_gain=-maximum_loss
        )
        obstacles[move] = verdict.reasons
        if verdict.unknown:
            unknown[move] = verdict.unknown

    fit = [move for move in options if not obstacles[move]]
    if len(fit) == 2 and candidate is not None:
        gain = compare(new_base.scores, candidate.scores, policy.confidence, family_of=family_of)
        if gain.interval[0] <= 0:
            # Training that is not proven to help only adds something to maintain.
            obstacles[Move.NEW_CANDIDATE] = ("not proven better than the new model untrained",)
            fit.remove(Move.NEW_CANDIDATE)
    return Migration(
        fit[-1] if fit else Move.KEEP, {m: o for m, o in obstacles.items() if o}, unknown
    )
