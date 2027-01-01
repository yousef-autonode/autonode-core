"""Runs small matched trials, gives the promising ones more, and picks one or none."""

import math
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Protocol, Self

from pydantic import Field, model_validator

from autonode_core import live
from autonode_core.contracts.base import Contract, Digest, Identifier, Name
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.evaluation import CaseScore, compare, judge
from autonode_core.evaluation.compare import MISSED
from autonode_core.policy.acceptance import AcceptancePolicy
from autonode_core.selection.eligible import Eligibility, Recipe


@dataclass(frozen=True)
class TrialResult:
    """A trained candidate, scored on the validation cases every other candidate gets."""

    candidate: str
    scores: list[CaseScore]
    latency_ms: float
    # In one unit for all methods, such as GPU seconds, and including everything the trial used.
    compute: float
    retention: dict[str, bool] = field(default_factory=dict)


class TrialFailed(AutoNodeError):
    """The trial ended without a candidate. compute is what it used all the same."""

    def __init__(self, message: str, compute: float) -> None:
        super().__init__("trial_failed", message)
        self.compute = compute


class Runner(Protocol):
    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        """Train with this share of the full effort, and stop at this much compute."""
        ...


class TrialPolicy(Contract):
    """Fixed before the first trial."""

    # Shares of the full effort, smallest first. Every surviving recipe goes through each.
    efforts: tuple[float, ...] = Field(min_length=1)
    # The most compute one trial at full effort may use. The same for every recipe.
    compute_per_trial: float = Field(gt=0)
    total_compute: float = Field(gt=0)
    # From the second effort on, the better half goes on, and never fewer than this many. After the
    # first, only versions of the same method are compared: one point says nothing about how fast a
    # method learns, so no method is dropped for a slow start.
    keep: int = Field(default=2, ge=1)
    # A recipe outside the better half goes on anyway if its last step up gained this much.
    still_improving: float = Field(default=0.05, gt=0)
    # At full effort, recipes with lower bounds this close to the best are repeated. If still this
    # close, and no better or worse case by case, the cheaper one is taken.
    close: float = Field(default=0.01, ge=0)
    seeds: tuple[int, ...] = Field(default=(0,), min_length=1)

    @property
    def most_per_recipe(self) -> float:
        """What one recipe can use before any repeat."""
        return math.fsum(self.efforts) * self.compute_per_trial

    @model_validator(mode="after")
    def _efforts_rise_to_the_full_amount(self) -> Self:
        if self.efforts[-1] != 1 or self.efforts[0] <= 0:
            raise ValueError("efforts are shares above 0, and the last must be 1")
        if any(b <= a for a, b in pairwise(self.efforts)):
            raise ValueError("efforts must rise")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must differ")
        return self


class TrialNote(Contract):
    """One line of the evidence behind a decision."""

    recipe: Name
    effort: float
    seed: int
    compute: float
    candidate: Identifier | None = None
    gain: float | None = None
    lower_bound: float | None = None
    # Why this candidate could not be released. Empty if it could.
    obstacles: tuple[str, ...] = ()
    # Cases that nobody can tell about. They count as not solved, and do not end a recipe: the
    # release test is where a person looks at them.
    unknown: str | None = None


class Decision(Contract):
    """Locked before the release test. Its digest changes if anything in it does."""

    incumbent: Identifier
    # None means keep the incumbent, which is a valid result.
    recipe: Name | None
    candidate: Identifier | None
    reason: str
    trials: tuple[TrialNote, ...]
    excluded: dict[Name, tuple[str, ...]]
    acceptance_policy_digest: Digest
    trial_policy_digest: Digest

    @property
    def compute(self) -> float:
        return math.fsum(trial.compute for trial in self.trials)


def select(
    eligibility: Eligibility,
    incumbent: Sequence[CaseScore],
    runner: Runner,
    acceptance: AcceptancePolicy,
    policy: TrialPolicy,
    family_of: Callable[[CaseScore], str] = lambda score: score.family,
    parallel: int = 1,
) -> Decision:
    """incumbent holds the current model's scores on the validation cases.

    family_of says which cases rise and fall together, as in compare. parallel is how many trials
    the runner can take at once.
    """
    names = [recipe.name for recipe in eligibility.recipes]
    if len(set(names)) != len(names):
        raise ContractError("repeated_recipe", "recipe names must differ")
    eligibility = affordable(eligibility, policy)
    live.thing(
        "step",
        "select",
        recipes=[{"name": r.name, "parts": r.stages} for r in eligibility.recipes],
        left_out=eligibility.excluded,
    )
    trials = _Trials(incumbent, runner, acceptance, policy, family_of, parallel)
    alive = list(eligibility.recipes)
    for effort in policy.efforts:
        trials.run_all((recipe, effort, policy.seeds[0]) for recipe in alive)
        if effort < 1:
            alive = trials.promising(alive, effort)

    finalists = [r for r in alive if trials.usable(r)]
    tied = trials.near_best(finalists) if finalists else []
    repeats = [(recipe, seed) for recipe in tied for seed in policy.seeds[1:]]
    # One run can be lucky, so repeat those that a single run cannot separate. All or none:
    # repeating only some would judge them on different evidence.
    repeated = len(tied) > 1 and trials.can_afford(len(repeats) * policy.compute_per_trial)
    if repeated:
        trials.run_all((recipe, 1, seed) for recipe, seed in repeats)
        finalists = [r for r in finalists if trials.usable(r)]

    chosen: Recipe | None = None
    if finalists:
        chosen = min(trials.near_best(finalists), key=lambda r: (trials.compute(r), r.name))
        reason = (
            f"proven gain of at least {trials.bound(chosen):.3f} on validation cases,"
            f" best or cheapest of {len(finalists)} that met every requirement"
        )
        if repeats and len(tied) > 1 and not repeated:
            reason += "; close results were not repeated for lack of compute"
    elif not eligibility.recipes:
        reason = "no training method is allowed or has anything to learn from"
    elif trials.out_of_compute:
        reason = "the compute ran out before any candidate met every requirement"
    else:
        reason = "no candidate met every requirement"
    live.thing("step", "select", chosen=chosen.name if chosen else None)
    return Decision(
        incumbent=acceptance.incumbent,
        recipe=chosen.name if chosen else None,
        # The first seed's model, decided in advance. Taking the luckiest one would flatter it.
        candidate=trials.first(chosen).candidate if chosen else None,
        reason=reason,
        trials=tuple(trials.notes),
        excluded=eligibility.excluded,
        acceptance_policy_digest=acceptance.digest(),
        trial_policy_digest=policy.digest(),
    )


def affordable(eligibility: Eligibility, policy: TrialPolicy) -> Eligibility:
    """Leave out what the total cannot pay for before anything starts, so that every recipe that
    is tried gets the same. Each method keeps one recipe before any gets a second."""
    room = math.floor(policy.total_compute / policy.most_per_recipe + 1e-9)
    if room >= len(eligibility.recipes):
        return eligibility
    seen: set[tuple[str, ...]] = set()
    first: list[str] = []
    more: list[str] = []
    for recipe in eligibility.recipes:
        (more if recipe.stages in seen else first).append(recipe.name)
        seen.add(recipe.stages)
    kept = set([*first, *more][:room])
    why = ("too little compute to give it the same chance as the others",)
    return Eligibility(
        recipes=tuple(recipe for recipe in eligibility.recipes if recipe.name in kept),
        excluded=eligibility.excluded
        | {recipe.name: why for recipe in eligibility.recipes if recipe.name not in kept},
    )


class _Trials:
    def __init__(
        self,
        incumbent: Sequence[CaseScore],
        runner: Runner,
        acceptance: AcceptancePolicy,
        policy: TrialPolicy,
        family_of: Callable[[CaseScore], str],
        parallel: int,
    ) -> None:
        self._family_of, self._parallel = family_of, parallel
        self._incumbent, self._runner = incumbent, runner
        self._acceptance, self._policy = acceptance, policy
        self.notes: list[TrialNote] = []
        self._scores: dict[tuple[str, int], list[CaseScore]] = {}
        self.out_of_compute = False

    def can_afford(self, compute: float) -> bool:
        spent = math.fsum(note.compute for note in self.notes)
        return spent + compute <= self._policy.total_compute

    def run_all(self, wanted: Iterable[tuple[Recipe, float, int]]) -> None:
        reserved, start, late = 0.0, [], []
        for recipe, effort, seed in wanted:
            limit = effort * self._policy.compute_per_trial
            if self.can_afford(reserved + limit):
                reserved += limit
                start.append((recipe, effort, seed, limit))
            else:
                self.out_of_compute = True
                late.append(_failed(recipe, effort, seed, 0, "not run: no compute left"))
        with ThreadPoolExecutor(self._parallel) as pool:
            # In the order they were asked for, whichever ends first.
            self.notes += pool.map(lambda trial: self._run(*trial), start)
        self.notes += late

    def _run(self, recipe: Recipe, effort: float, seed: int, limit: float) -> TrialNote:
        name = f"{recipe.name} {effort:g} {seed}"
        about = {"recipe": recipe.name, "effort": effort, "seed": seed, "limit": limit}
        live.thing("trial", name, state="running", **about)
        before = live.doing.set(name)
        try:
            note, missed = self._tried(recipe, effort, seed, limit)
        finally:
            live.doing.reset(before)
        state = "failed" if note.obstacles and note.candidate is None else "done"
        # Not the obstacles themselves, which say how each kind of validation case went.
        facts = note.model_dump(mode="json", exclude={"recipe", "effort", "seed", "obstacles"})
        live.thing("trial", name, state=state, obstacles=missed, **facts)
        return note

    def _tried(
        self, recipe: Recipe, effort: float, seed: int, limit: float
    ) -> tuple[TrialNote, tuple[str, ...]]:
        """Also what stands in its way, as the people who watch may see it."""
        try:
            result = self._runner.run(recipe, effort, seed, limit)
        except TrialFailed as failed:
            note = _failed(recipe, effort, seed, failed.compute, failed.message)
            return note, (live.told(failed, failed.message),)
        if result.compute > limit:
            # Otherwise a method could win by using more than the others were given.
            why = f"used {result.compute:.0f} of {limit:.0f} compute"
            return _failed(recipe, effort, seed, result.compute, why), (why,)
        if effort == 1:
            self._scores[recipe.name, seed] = result.scores
        comparison = compare(
            self._incumbent,
            result.scores,
            self._acceptance.confidence,
            family_of=self._family_of,
        )
        verdict = judge(self._acceptance, comparison, result.latency_ms, result.retention)
        note = TrialNote(
            recipe=recipe.name,
            effort=effort,
            seed=seed,
            compute=result.compute,
            candidate=result.candidate,
            gain=comparison.gain,
            lower_bound=comparison.interval[0],
            obstacles=verdict.reasons,
            unknown=verdict.unknown,
        )
        return note, tuple(MISSED[one] for one in verdict.missed)

    def _of(self, recipe: Recipe, effort: float) -> list[TrialNote]:
        return [n for n in self.notes if n.recipe == recipe.name and n.effort == effort]

    def promising(self, recipes: list[Recipe], effort: float) -> list[Recipe]:
        """Requirements are not applied yet: a small trial is not meant to meet them. A failed
        trial does end a recipe."""
        gains = {
            recipe.name: note.gain
            for recipe in recipes
            for note in self._of(recipe, effort)
            if note.gain is not None
        }
        ranked = sorted(gains, key=lambda name: (-gains[name], name))
        if effort == self._policy.efforts[0]:
            versions: dict[str, list[str]] = {}
            for recipe in recipes:
                versions.setdefault(recipe.kind, []).append(recipe.name)
            return [
                recipe
                for recipe in recipes
                if recipe.name
                in [name for name in ranked if name in versions[recipe.kind]][
                    : math.ceil(len(versions[recipe.kind]) / 2)
                ]
            ]
        best = ranked[: max(self._policy.keep, math.ceil(len(recipes) / 2))]
        return [
            recipe
            for recipe in recipes
            if recipe.name in best
            or (recipe.name in gains and self._last_step(recipe) >= self._policy.still_improving)
        ]

    def _last_step(self, recipe: Recipe) -> float:
        """How much the latest effort added. A slow method can be behind and still climbing."""
        curve = [n.gain for n in self.notes if n.recipe == recipe.name and n.gain is not None]
        return curve[-1] - curve[-2] if len(curve) > 1 else 0

    def first(self, recipe: Recipe) -> TrialNote:
        return self._of(recipe, 1)[0]

    def usable(self, recipe: Recipe) -> bool:
        """Every repeat must meet every requirement."""
        return not any(note.obstacles for note in self._of(recipe, 1))

    def bound(self, recipe: Recipe) -> float:
        """The average over the repeats."""
        bounds = [n.lower_bound for n in self._of(recipe, 1) if n.lower_bound is not None]
        return math.fsum(bounds) / len(bounds)

    def compute(self, recipe: Recipe) -> float:
        full = self._of(recipe, 1)
        return math.fsum(note.compute for note in full) / len(full)

    def near_best(self, recipes: list[Recipe]) -> list[Recipe]:
        """The best one, and those that the cases themselves cannot tell from it."""
        best = max(recipes, key=lambda recipe: (self.bound(recipe), recipe.name))
        limit = self.bound(best) - self._policy.close
        return [r for r in recipes if self.bound(r) >= limit and not self._worse(r, best)]

    def _worse(self, recipe: Recipe, best: Recipe) -> bool:
        """Compared directly, so that a small but certain loss is not traded for a lower price."""
        if recipe.name == best.name:
            return False
        seeds = [
            seed
            for seed in self._policy.seeds
            if {(recipe.name, seed), (best.name, seed)} <= self._scores.keys()
        ]
        groups: dict[str, str] = {}

        def pooled(name: str) -> list[CaseScore]:
            found = []
            for seed in seeds:
                for score in self._scores[name, seed]:
                    case_id = f"{seed}/{score.case_id}"
                    groups[case_id] = self._family_of(score)
                    found.append(score.model_copy(update={"case_id": case_id}))
            return found

        mine, theirs = pooled(recipe.name), pooled(best.name)
        found = compare(
            mine, theirs, self._acceptance.confidence, family_of=lambda s: groups[s.case_id]
        )
        return found.interval[0] > 0


def _failed(recipe: Recipe, effort: float, seed: int, compute: float, why: str) -> TrialNote:
    return TrialNote(
        recipe=recipe.name, effort=effort, seed=seed, compute=compute, obstacles=(why,)
    )
