"""Measures the untrained model on the helpdesk cases. Costs at most about $1."""

from pathlib import Path
from typing import Any

import modal
from shared import (
    GPUS,
    WEIGHTS,
    gpu_name,
    measure_all,
    save_output,
    serving,
    wait,
    watched,
    weights,
)

app = modal.App("autonode-baseline")


@app.function(
    image=serving,
    gpu=GPUS,
    volumes={str(WEIGHTS): weights},
    timeout=60 * 60,
    max_containers=1,
    retries=0,
)
@watched(60 * 60)
def evaluate() -> dict[str, dict[str, Any]]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED

    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    weights.commit()
    chosen = {"standard": DEVELOPMENT, "reworded": DEVELOPMENT_REWORDED}
    return measure_all(folder, manifest, chosen)


@app.local_entrypoint()
def main() -> None:
    results = wait(evaluate, evaluate.spawn())
    receipts = [line for result in results.values() for line in result["receipts"]]
    save_output({name: r["summary"] for name, r in results.items()}, receipts, results)
