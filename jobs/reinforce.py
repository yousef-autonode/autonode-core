"""Package 10: the untrained model learns from its own fresh attempts and their verified results.

Uses practice cases only. The scripted expert's attempts are registered with the tasks but never
shown to the model. Costs about $5.
"""

import dataclasses
from pathlib import Path
from typing import Any

from shared import ROOT, WEIGHTS, gpu_name, training_and_serving, weights
from training_run import app, common, train_and_measure

PRACTICE_CASES = 600


@app.function(
    image=training_and_serving.add_local_python_source("reinforce"),
    gpu=["A100-80GB", "H100"],
    timeout=130 * 60,
    **common,
)
def learn(name: str, job_json: str, demos: list[Any]) -> tuple[dict[str, Any], str]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import ReinforcementJob, export, reinforce
    from autonode_testbench.helpdesk import FinalStateGrader, HelpdeskSimulator, task_spec
    from autonode_testbench.practice import practice_cases

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    work = WEIGHTS / "candidates" / name
    metrics = reinforce(
        ReinforcementJob.model_validate_json(job_json),
        manifest,
        folder,
        task_spec(),
        HelpdeskSimulator(),
        FinalStateGrader(),
        practice_cases(PRACTICE_CASES),
        work,
    )
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import ReinforcementJob
    from autonode_testbench.practice import PROVENANCE, make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(ledger, policy, output / "rows", PRACTICE_CASES)
        job = ReinforcementJob(base=base.digest(), dataset_id=practice.dataset.record_id)
        # The trial names the tasks it used. The expert's answers stay here.
        tasks_only = dataclasses.replace(practice, demonstrations=[])
        name = f"rl-{job.digest()[7:19]}"
        train_and_measure(
            name, job, tasks_only, ledger, policy, Method.REINFORCEMENT, PROVENANCE, learn=learn
        )
