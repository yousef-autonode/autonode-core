"""Trains an adapter and measures it on the development cases. Costs at most about $1.

Training and measuring use separate workers, so the score comes from a model reloaded from disk.
"""

from pathlib import Path
from typing import Any

import modal
from shared import GPUS, ROOT, WEIGHTS, gpu_name, save_output, serving, training, wait, weights

PRACTICE_CASES = 1200

app = modal.App("autonode-train-sft")
common: dict[str, Any] = {
    "gpu": GPUS,
    "volumes": {str(WEIGHTS): weights},
    "max_containers": 1,
    "retries": 0,
}


@app.function(image=training, timeout=40 * 60, **common)
def fit(name: str, job_json: str, demos: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import Demonstration, TrainingJob, encode_all, export, train

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    job = TrainingJob.model_validate_json(job_json)
    folder = fetch(manifest, WEIGHTS)
    examples = encode_all(folder, [Demonstration(**demo) for demo in demos], job.max_tokens)
    work = WEIGHTS / "candidates" / name
    metrics = train(job, manifest, folder, examples, work)
    print("trained, exporting", flush=True)
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


@app.function(image=serving, timeout=25 * 60, **common)
def evaluate(name: str | None, manifest_json: str) -> tuple[dict[str, Any], list[str]]:
    from autonode_core.models import ModelManifest, fetch, serve
    from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED, measure

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(manifest_json)
    if name is None:
        # The untrained model's score on the standard wording is already in docs/results.md.
        chosen = {"reworded": DEVELOPMENT_REWORDED}
        folder = fetch(manifest, WEIGHTS)
    else:
        chosen = {"standard": DEVELOPMENT, "reworded": DEVELOPMENT_REWORDED}
        weights.reload()
        folder = WEIGHTS / "candidates" / name / "model"
        manifest.verify_files(folder)
    summary: dict[str, Any] = {"gpu": gpu_name()}
    receipts = []
    with serve(folder, manifest) as engine:
        for label, cases in chosen.items():
            summary[label], more = measure(engine, cases)
            receipts += more
    return summary, [r.model_dump_json() for r in receipts]


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method, Trial, TrialStatus
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import TrainingJob
    from autonode_testbench.helpdesk import SCOPE
    from autonode_testbench.practice import PROVENANCE, make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    with Ledger(output / "ledger.sqlite") as ledger:
        dataset, demos = make_demonstrations(ledger, policy, output / "rows", PRACTICE_CASES)
        job = TrainingJob(base=base.digest(), dataset_id=dataset.record_id, epochs=1)
        # Named after the settings and the data, so two different runs never share a folder.
        name = f"sft-{job.digest()[7:19]}"
        print(f"{name}: {len(demos)} demonstrations", flush=True)
        trainer = next(i for i in policy.identities if i.name == "trainer")

        def record(status: TrialStatus, model: str | None) -> None:
            ledger.session(policy, trainer).append(
                Trial(
                    scope_id=SCOPE,
                    provenance=PROVENANCE,
                    method=Method.SFT,
                    parent_model=base.digest(),
                    dataset_id=dataset.record_id,
                    recipe=job.model_dump(mode="json"),
                    seed=job.seed,
                    status=status,
                    candidate_model=model,
                )
            )

        untrained_call = evaluate.spawn(None, base.model_dump_json())
        try:
            call = fit.spawn(name, job.model_dump_json(), [vars(demo) for demo in demos])
            metrics, manifest_json = wait(fit, call)
        except BaseException:
            record(TrialStatus.FAILED, None)
            raise
        candidate = ModelManifest.model_validate_json(manifest_json)
        record(TrialStatus.COMPLETED, candidate.digest())
    losses = list(metrics.pop("losses").values())
    metrics |= {"first_loss": losses[0], "last_losses": losses[-5:]}
    print("training", metrics, flush=True)
    summary, receipts = wait(evaluate, evaluate.spawn(name, manifest_json))
    untrained, _ = wait(evaluate, untrained_call)
    about = {
        "untrained": untrained,
        "candidate": name,
        "manifest": candidate.digest(),
        "training": metrics,
    }
    save_output({**about, **summary}, receipts)
