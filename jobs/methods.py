"""Training methods that work on any kind of work in the test bench. The jobs choose one."""

import dataclasses
from pathlib import Path
from typing import Any

from shared import MANIFEST, ROOT, WEIGHTS, gpu_name, training_and_serving, watched, weights
from training_run import app, common, train_and_measure

DEMONSTRATED_CASES = 3000
ATTEMPTED_CASES = 600


@app.function(
    image=training_and_serving.add_local_python_source("methods"),
    gpu=["A100-80GB", "H100"],
    timeout=130 * 60,
    **common,
)
@watched(130 * 60)
def learn(
    name: str, job_json: str, demos: list[Any], bench: str = "helpdesk"
) -> tuple[dict[str, Any], str]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import ReinforcementJob, export, reinforce
    from autonode_testbench.benches import BENCHES

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    work = WEIGHTS / "candidates" / name
    work_on = BENCHES[bench]
    metrics = reinforce(
        ReinforcementJob.model_validate_json(job_json),
        manifest,
        folder,
        work_on.family.spec(),
        work_on.family.simulator(),
        work_on.family.reward(),
        work_on.practice(ATTEMPTED_CASES),
        work,
    )
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


def run_reinforce(bench: str) -> None:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import ReinforcementJob
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.practice import PROVENANCE, make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / f"examples/{bench}/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    chosen = BENCHES[bench]
    cases = chosen.practice(ATTEMPTED_CASES)
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(
            ledger, policy, output / "rows", 0, family=chosen.family, cases=cases
        )
        job = ReinforcementJob(base=base.digest(), dataset_id=practice.dataset.record_id)
        # The trial names the tasks it used. The expert's answers stay here.
        tasks_only = dataclasses.replace(practice, demonstrations=[])
        train_and_measure(
            f"rl-{job.digest()[7:19]}",
            job,
            tasks_only,
            ledger,
            policy,
            Method.REINFORCEMENT,
            PROVENANCE,
            learn=learn,
            more=(bench,),
            bench=bench,
        )


def run_sft(
    bench: str, base_model: str = MANIFEST, cases: int = DEMONSTRATED_CASES, seed: int = 0
) -> dict[str, dict[str, Any]]:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import TrainingJob
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.practice import PROVENANCE, make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / f"examples/{bench}/access_policy.json")
    base = load_definition(ModelManifest, ROOT / base_model)
    chosen = BENCHES[bench]
    practised = chosen.practice(cases)
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(
            ledger, policy, output / "rows", 0, family=chosen.family, cases=practised
        )
        job = TrainingJob(
            base=base.digest(), dataset_id=practice.dataset.record_id, epochs=1, seed=seed
        )
        # Named after the settings and the data, so two different runs never share a folder.
        name = f"sft-{job.digest()[7:19]}"
        return train_and_measure(
            name, job, practice, ledger, policy, Method.SFT, PROVENANCE, bench=bench
        )
