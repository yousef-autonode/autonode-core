"""Proves the training path on 16 examples before any real run. Costs at most about $0.50.

It must learn them by heart, and a run that is stopped halfway and resumed must end up where an
uninterrupted one does.
"""

import json
from pathlib import Path
from typing import Any

import modal
from shared import GPUS, ROOT, WEIGHTS, gpu_name, training, wait, watched, weights

app = modal.App("autonode-train-check")


@app.function(
    image=training,
    gpu=GPUS,
    volumes={str(WEIGHTS): weights},
    timeout=30 * 60,
    max_containers=1,
    retries=0,
)
@watched(30 * 60)
def check(dataset_id: str, demos: list[dict[str, Any]]) -> dict[str, Any]:
    import tempfile

    from safetensors.torch import load_file

    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import Demonstration, TrainingJob, encode_all, train

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    job = TrainingJob(
        base=manifest.digest(), dataset_id=dataset_id, epochs=15, learning_rate=3e-4, warmup_steps=3
    )
    examples = encode_all(
        folder, manifest, [Demonstration(**demo) for demo in demos], job.max_tokens
    )
    with tempfile.TemporaryDirectory() as name:
        whole, split = Path(name) / "whole", Path(name) / "split"
        straight = train(job, manifest, folder, examples, whole)
        train(job, manifest, folder, examples, split, stop_after=15)
        resumed = train(job, manifest, folder, examples, split)
        weight = "adapter/adapter_model.safetensors"
        first, second = load_file(whole / weight), load_file(split / weight)
        moved = sum(float(w.float().norm() ** 2) for n, w in first.items()) ** 0.5
        apart = sum(float((w - second[n]).float().norm() ** 2) for n, w in first.items()) ** 0.5
    return {
        "tokens_per_example": sum(len(e.input_ids) for e in examples) / len(examples),
        "straight": straight,
        "resumed": resumed,
        "adapter_difference": apart / moved,
    }


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_testbench.practice import make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    with Ledger() as ledger:
        practice = make_demonstrations(ledger, policy, output / "rows", 40)
        dataset, demos = practice.dataset, practice.demonstrations
    result = wait(check, check.spawn(dataset.record_id, [vars(d) for d in demos[:16]]))
    print(json.dumps(result, indent=1))
    problems = []
    losses = list(result["straight"]["losses"].values())
    if losses[-1] > 0.05:
        problems.append(f"did not learn 16 examples by heart: loss {losses[-1]}")
    if not result["resumed"]["resumed_from"]:
        problems.append("the second run did not resume")
    if result["adapter_difference"] > 0.05:
        problems.append(f"resuming changed the result by {result['adapter_difference']:.3f}")
    if problems:
        raise SystemExit("; ".join(problems))
    print("training path works")
