"""Measures the untrained model on the helpdesk cases. Costs at most about $0.40."""

from pathlib import Path
from typing import Any

import modal
from shared import GPUS, WEIGHTS, gpu_name, save_output, serving, wait, weights

app = modal.App("autonode-baseline")


@app.function(
    image=serving,
    gpu=GPUS,
    volumes={str(WEIGHTS): weights},
    timeout=25 * 60,
    max_containers=1,
    retries=0,
)
def evaluate() -> tuple[dict[str, Any], list[str]]:
    from autonode_core.models import ModelManifest, fetch, serve
    from autonode_testbench.measure import measure

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    weights.commit()
    with serve(folder, manifest) as engine:
        summary, receipts = measure(engine)
    about = {"model": f"{manifest.source}@{manifest.revision}", "manifest": manifest.digest()}
    return {**about, "gpu": gpu_name(), **summary}, [r.model_dump_json() for r in receipts]


@app.local_entrypoint()
def main() -> None:
    save_output(*wait(evaluate, evaluate.spawn()))
