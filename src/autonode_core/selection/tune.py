"""Looks for good training settings with small trials. Needs the optuna package."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract, Name
from autonode_core.errors import ContractError
from autonode_core.selection.eligible import Recipe
from autonode_core.selection.trials import Runner, TrialFailed


class Range(Contract):
    low: float
    high: float
    # For settings where a factor matters more than a difference, such as a learning rate.
    log: bool = False

    @model_validator(mode="after")
    def _makes_sense(self) -> "Range":
        if self.low >= self.high or (self.log and self.low <= 0):
            raise ValueError("low must be below high, and above 0 on a log scale")
        return self


class Options(Contract):
    values: tuple[str | int | float | bool, ...] = Field(min_length=2)


class TuningPolicy(Contract):
    """The same for every method, so none is tuned harder than another."""

    trials: int = Field(ge=1)
    # Shares of the full effort. A trial that lags behind the others is stopped between them.
    efforts: tuple[float, ...] = Field(min_length=1)
    compute_per_trial: float = Field(gt=0)
    total_compute: float = Field(gt=0)
    seed: int = 0

    @model_validator(mode="after")
    def _efforts_rise(self) -> "TuningPolicy":
        if list(self.efforts) != sorted(set(self.efforts)) or not 0 < self.efforts[0]:
            raise ValueError("efforts must be above 0 and rise")
        if self.efforts[-1] > 1:
            raise ValueError("an effort is a share of the full one")
        return self


@dataclass(frozen=True)
class Setting:
    """One combination that was tried."""

    settings: dict[str, Any]
    # The share of validation cases solved without an error, after each effort.
    solved: tuple[float, ...]
    compute: float
    stopped: str = ""


@dataclass(frozen=True)
class Tuned:
    # With the best settings found, or the original recipe if no trial finished.
    recipe: Recipe
    tried: tuple[Setting, ...]


def tune(
    recipe: Recipe, space: Mapping[Name, Range | Options], runner: Runner, policy: TuningPolicy
) -> Tuned:
    """The recipe's own settings are tried first. The result still has to win its place in select,
    which compares it with the other methods at full effort.
    """
    # Optional, because an installation that never trains has no use for it.
    import optuna

    if not space:
        raise ContractError("nothing_to_tune", recipe.name)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=policy.seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3),
    )
    own = {name: recipe.settings[name] for name in space if name in recipe.settings}
    if own:
        study.enqueue_trial(own)
    tried: list[Setting] = []
    recipes: dict[int, Recipe] = {}
    spent = 0.0
    for _ in range(policy.trials):
        if spent + policy.efforts[0] * policy.compute_per_trial > policy.total_compute:
            break
        trial = study.ask()
        settings = {name: _pick(trial, name, options) for name, options in space.items()}
        option = recipe.model_copy(update={"settings": {**recipe.settings, **settings}})
        recipes[trial.number] = option
        solved: list[float] = []
        used, stopped = 0.0, ""
        for effort in policy.efforts:
            limit = effort * policy.compute_per_trial
            if spent + used + limit > policy.total_compute:
                stopped = "no compute left"
                break
            try:
                result = runner.run(option, effort, policy.seed, limit)
            except TrialFailed as failed:
                used += failed.compute
                stopped = failed.message
                break
            used += result.compute
            if result.compute > limit:
                stopped = f"used {result.compute:.0f} of {limit:.0f} compute"
                break
            good = [s.success and not s.errors and not s.invalid for s in result.scores]
            solved.append(sum(good) / len(good))
            trial.report(solved[-1], len(solved))
            if effort != policy.efforts[-1] and trial.should_prune():
                stopped = "behind the others"
                break
        spent += used
        tried.append(Setting(settings, tuple(solved), used, stopped))
        if len(solved) == len(policy.efforts) and not stopped:
            study.tell(trial, solved[-1])
        else:
            state = optuna.trial.TrialState
            study.tell(trial, state=state.PRUNED if solved else state.FAIL)
    finished = [
        (t.value, -t.number)
        for t in study.trials
        if t.state is optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    if not finished:
        return Tuned(recipe, tuple(tried))
    _, number = max(finished)
    return Tuned(recipes[-number], tuple(tried))


def compute_of(tuned: Tuned) -> float:
    return math.fsum(setting.compute for setting in tuned.tried)


def _pick(trial: Any, name: str, options: Range | Options) -> Any:
    if isinstance(options, Options):
        return trial.suggest_categorical(name, list(options.values))
    return trial.suggest_float(name, options.low, options.high, log=options.log)
