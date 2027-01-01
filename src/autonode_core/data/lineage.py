"""Finding everything that depends on a task whose permission was withdrawn."""

from collections.abc import Set
from dataclasses import dataclass

from autonode_core.contracts.expertise import Expertise
from autonode_core.contracts.records import (
    Correction,
    DatasetVersion,
    Evaluation,
    Event,
    Release,
    Trial,
)
from autonode_core.errors import PolicyViolation
from autonode_core.policy.access import Role
from autonode_core.store.ledger import Session
from autonode_core.store.standing import derived


def learned_from(session: Session, model: str) -> frozenset[str]:
    """Every task and library item behind a model, also through the models it was trained from."""
    datasets = {d.record_id: d for d in session.all(DatasetVersion)}
    behind, models, waiting = set[str](), set[str](), [model]
    trials = session.all(Trial)
    while waiting:
        current = waiting.pop()
        if current in models:
            continue
        models.add(current)
        for trial in trials:
            if trial.candidate_model == current:
                waiting.append(trial.parent_model)
                if trial.dataset_id in datasets:
                    dataset = datasets[trial.dataset_id]
                    behind.update(dataset.source_task_ids, dataset.source_expertise_ids)
    return frozenset(behind)


@dataclass(frozen=True)
class Affected:
    datasets: tuple[str, ...]
    trials: tuple[str, ...]
    models: tuple[str, ...]
    releases: tuple[str, ...]


def affected_by(session: Session, task_id: str) -> Affected:
    """Everything built on a task, also by way of what an expert said about it."""
    sources = {task_id, *(one.record_id for one in session.all(Correction, task_id))}
    sources |= {one.record_id for one in session.all(Event, task_id)}
    return built_on(session, derived(session.all(Expertise), sources))


def built_on(session: Session, sources: Set[str]) -> Affected:
    """Everything built on any of these tasks or library items. Follows trained models into later
    trials: a model built on an affected one is affected.

    Only an evaluator may ask. Other roles see part of the ledger, and would report too little.
    """
    if session.identity.role is not Role.EVALUATOR:
        raise PolicyViolation("role_denied", "only an evaluator sees everything built on a task")
    datasets = {
        d.record_id
        for d in session.all(DatasetVersion)
        if sources & {*d.source_task_ids, *d.source_expertise_ids}
    }
    all_trials = session.all(Trial)
    trials: list[str] = []
    models: set[str] = set()
    found = True
    while found:
        found = False
        for trial in all_trials:
            if trial.record_id in trials:
                continue
            if trial.dataset_id in datasets or trial.parent_model in models:
                trials.append(trial.record_id)
                if trial.candidate_model is not None:
                    models.add(trial.candidate_model)
                found = True
    # A release names a bundle, and only its evaluation says which model is inside.
    tested = {e.record_id: e.model for e in session.all(Evaluation)}
    releases = session.all(Release)
    bundles = {r.model for r in releases if tested.get(r.evaluation_id or "") in models} | models
    found_in = [r.record_id for r in releases if {r.model, r.previous_model} & bundles]
    return Affected(
        tuple(sorted(datasets)), tuple(sorted(trials)), tuple(sorted(models)), tuple(found_in)
    )
