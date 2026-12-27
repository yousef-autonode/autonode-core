"""Finding everything that depends on a task whose permission was withdrawn."""

from dataclasses import dataclass

from autonode_core.contracts.records import DatasetVersion, Release, Trial
from autonode_core.store.ledger import Session


@dataclass(frozen=True)
class Affected:
    datasets: tuple[str, ...]
    trials: tuple[str, ...]
    models: tuple[str, ...]
    releases: tuple[str, ...]


def affected_by(session: Session, task_id: str) -> Affected:
    """Follows trained models into later trials: a model built on an affected one is affected."""
    datasets = {d.record_id for d in session.all(DatasetVersion) if task_id in d.source_task_ids}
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
    releases = [
        r.record_id for r in session.all(Release) if r.model in models or r.previous_model in models
    ]
    return Affected(
        tuple(sorted(datasets)), tuple(sorted(trials)), tuple(sorted(models)), tuple(releases)
    )
