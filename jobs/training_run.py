"""Shared by the training jobs: trains an adapter and measures it on the development cases.

Training and measuring use separate workers, so the score comes from a model reloaded from disk.
"""

from pathlib import Path
from typing import Any

import modal
from shared import (
    GPUS,
    TRAINING_GPUS,
    WEIGHTS,
    gpu_name,
    measure_all,
    python,
    save_output,
    serving,
    training,
    wait,
    watched,
    weights,
    with_engine,
)

# The most an older skill may lose, as a share of its cases.
MAXIMUM_LOSS = 0.02

app = modal.App("autonode-training")
common: dict[str, Any] = {
    "volumes": {str(WEIGHTS): weights},
    "max_containers": 1,
    "retries": 0,
}


def pinned(digest: str) -> Any:
    """The base model a job names, from the ones in this repository."""
    from autonode_core.models import ModelManifest

    known = [
        ModelManifest.model_validate_json(p.read_text()) for p in Path("/app/models").iterdir()
    ]
    return next(manifest for manifest in known if manifest.digest() == digest)


@app.function(image=training, gpu=TRAINING_GPUS, timeout=100 * 60, **common)
@watched(100 * 60)
def fit(name: str, job_json: str, demos: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    from autonode_core.models import fetch
    from autonode_core.training import Demonstration, TrainingJob, encode_all, export, train

    print(f"started on {gpu_name()}", flush=True)
    job = TrainingJob.model_validate_json(job_json)
    manifest = pinned(job.base)
    folder = fetch(manifest, WEIGHTS)
    examples = encode_all(
        folder, manifest, [Demonstration(**demo) for demo in demos], job.max_tokens
    )
    work = WEIGHTS / "candidates" / name
    metrics = train(job, manifest, folder, examples, work)
    print("trained, exporting", flush=True)
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


@app.function(image=serving, gpu=GPUS, timeout=60 * 60, **common)
@watched(60 * 60)
def evaluate(
    name: str | None, manifest_json: str, bench: str = "helpdesk"
) -> dict[str, dict[str, Any]]:
    """Without a name, the untrained base model."""
    from autonode_core.models import ModelManifest, fetch
    from autonode_testbench.benches import BENCHES

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest = ModelManifest.model_validate_json(manifest_json)
    folder = fetch(manifest, WEIGHTS) if name is None else WEIGHTS / "candidates" / name / "model"
    manifest.verify_files(folder)
    return measure_all(folder, manifest, BENCHES[bench].development, bench)


@app.function(image=with_engine(python.pip_install("pydantic>=2.11,<3")), timeout=300, **common)
def manifest_of(name: str) -> str:
    """The manifest of a candidate that was trained earlier."""
    weights.reload()
    return (WEIGHTS / "candidates" / name / "manifest.json").read_text()


def train_and_measure(
    name: str,
    job: Any,
    practice: Any,
    ledger: Any,
    policy: Any,
    method: Any,
    provenance: Any,
    about: dict[str, Any] | None = None,
    learn: Any = None,
    more: tuple[Any, ...] = (),
    bench: str = "helpdesk",
    older: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Train on the examples, keep a record of the trial, then measure the saved model.

    learn is the worker that trains: plain supervised training unless another is given. older names
    other kinds of work that the model already did, each with the candidate to compare it with.
    Returns the results on every set of cases.
    """
    from autonode_core.contracts import Trial, TrialStatus
    from autonode_core.models import ModelManifest
    from autonode_testbench.benches import BENCHES

    print(f"{name}: {len(practice.demonstrations)} examples", flush=True)
    trainer = next(i for i in policy.identities if i.name == "trainer")

    def record(status: TrialStatus, model: str | None) -> None:
        ledger.session(policy, trainer).append(
            Trial(
                scope_id=BENCHES[bench].family.spec().scope_id,
                provenance=provenance,
                method=method,
                parent_model=job.base,
                dataset_id=job.dataset_id,
                recipe=job.model_dump(mode="json"),
                seed=job.seed,
                status=status,
                candidate_model=model,
            )
        )

    learn = learn or fit
    try:
        demos = [vars(demo) for demo in practice.demonstrations]
        metrics, manifest_json = wait(learn, learn.spawn(name, job.model_dump_json(), demos, *more))
    except BaseException:
        record(TrialStatus.FAILED, None)
        raise
    candidate = ModelManifest.model_validate_json(manifest_json)
    record(TrialStatus.COMPLETED, candidate.digest())
    losses = list(metrics.pop("losses").values())
    metrics |= {"first_loss": losses[0], "last_losses": losses[-5:]}
    print("training", metrics, flush=True)
    results = wait(evaluate, evaluate.spawn(name, manifest_json, bench))
    kept = {}
    for skill, reference in (older or {}).items():
        then = wait(evaluate, evaluate.spawn(reference, manifest_of.remote(reference), skill))
        now = wait(evaluate, evaluate.spawn(name, manifest_json, skill))
        kept |= _kept(skill, then, now)
        results |= {f"{skill}_{key}": result for key, result in now.items()}
        results |= {f"{skill}_{key}_before": result for key, result in then.items()}
    print("older skills kept:", kept, flush=True)
    summary = {
        "candidate": name,
        "older_skills_kept": kept,
        "manifest": candidate.digest(),
        "training": metrics,
        "rejected": dict(practice.rejected),
        **(about or {}),
        **{key: result["summary"] for key, result in results.items()},
    }
    receipts = [
        line
        for key, result in results.items()
        if not key.endswith("_before")
        for line in result["receipts"]
    ]
    save_output(summary, receipts, results)
    return results


def _kept(skill: str, then: dict[str, Any], now: dict[str, Any]) -> dict[str, bool]:
    from autonode_core.environments import Receipt
    from autonode_core.evaluation import grade_all, retained
    from autonode_testbench.benches import BENCHES

    grader = BENCHES[skill].family.grader()

    def scores(result: dict[str, Any]) -> list[Any]:
        return grade_all(grader, map(Receipt.model_validate_json, result["receipts"]))

    pairs = {f"{skill}_{key}": (scores(then[key]), scores(now[key])) for key in now}
    return retained(pairs, MAXIMUM_LOSS, 0.95)
