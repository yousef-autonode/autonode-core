"""What earlier selections say about which recipes to try first."""

import math
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from autonode_core.selection.eligible import Eligibility
from autonode_core.selection.trials import Decision, TrialPolicy


@dataclass(frozen=True)
class Past:
    decision: Decision
    # The customer whose evidence it rests on, and the kind of work.
    scope_id: str
    workflow: str


def order_by_experience(
    eligibility: Eligibility,
    past: Sequence[Past],
    policy: TrialPolicy,
    may_learn_from: Collection[str],
) -> Eligibility:
    """Put the recipes that gained most before first, so they still get a turn if compute runs out.

    Nothing is left out because of its past, and past gains never count as evidence for a release.
    A decision is used only if its customer allows it and its trials had the same limits. Otherwise
    the gains cannot be compared.
    """
    gains: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for item in past:
        decision = item.decision
        if item.scope_id not in may_learn_from or decision.trial_policy_digest != policy.digest():
            continue
        for trial in decision.trials:
            if trial.effort == 1 and trial.gain is not None:
                gains[trial.recipe][item.workflow].append(trial.gain)

    def usual(name: str) -> float:
        # Each kind of work counts once, however often it was trained.
        means = [math.fsum(g) / len(g) for g in gains[name].values()]
        # Untried recipes come first: nothing is known against them.
        return math.fsum(means) / len(means) if means else math.inf

    ranked = sorted(eligibility.recipes, key=lambda recipe: -usual(recipe.name))
    return eligibility.model_copy(update={"recipes": tuple(ranked)})
