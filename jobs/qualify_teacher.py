"""Package 08, step 1: is the teacher stronger than the student, and on what? At most about $5.

Uses development cases only. The student's scores on the same cases are in docs/results.md.
"""

from pathlib import Path
from typing import Any

import modal
from shared import ROOT, WEIGHTS, gpu_name, save_output, serving, wait, watched, weights

app = modal.App("autonode-qualify-teacher")
image = serving.add_local_file(ROOT / "models/qwen3.8-27b.json", "/app/teacher.json")
# Thinking writes many times more text, so it is tried on fewer cases.
THINKING_CASES = 240


@app.function(
    image=image, volumes={str(WEIGHTS): weights}, cpu=8, memory=16384, timeout=60 * 60, retries=0
)
def download() -> dict[str, bool]:
    """Runs without a GPU, because fetching and checking 56 GB takes a while."""
    import json

    from autonode_core.models import ModelManifest, fetch

    places = {}
    for name in ("teacher", "manifest"):
        manifest = ModelManifest.model_validate_json(Path(f"/app/{name}.json").read_text())
        folder = fetch(manifest, WEIGHTS)
        places[name] = json.loads((folder / "tokenizer.json").read_text())
    weights.commit()
    teacher, student = places["teacher"], places["manifest"]
    added = [{t["id"]: t["content"] for t in x["added_tokens"]} for x in (teacher, student)]
    # Comparing the two models word by word later needs these to agree.
    return {
        "same_vocabulary": teacher["model"]["vocab"] == student["model"]["vocab"],
        "same_merges": teacher["model"]["merges"] == student["model"]["merges"],
        "same_added_tokens": added[0] == added[1],
        "same_splitting": all(
            teacher.get(k) == student.get(k) for k in ("normalizer", "pre_tokenizer")
        ),
    }


@app.function(
    image=image,
    gpu=["A100-80GB", "H100"],
    volumes={str(WEIGHTS): weights},
    timeout=80 * 60,
    max_containers=1,
    retries=0,
)
@watched(80 * 60)
def evaluate() -> dict[str, dict[str, Any]]:
    from autonode_core import progress
    from autonode_core.models import Decoding, ModelManifest, serve
    from autonode_testbench.measure import (
        DEVELOPMENT,
        DEVELOPMENT_REWORDED,
        CaseSet,
        measure,
        work_in,
    )

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest = ModelManifest.model_validate_json(Path("/app/teacher.json").read_text())
    # download() has just checked every file.
    folder = WEIGHTS / manifest.source / manifest.revision
    few = CaseSet(DEVELOPMENT_REWORDED.seed, DEVELOPMENT_REWORDED.wording, THINKING_CASES)
    plain, thinking = Decoding(), Decoding(thinking=True, max_tokens=4096)
    results = {}
    # Thinking takes longer than this counts.
    progress.expect(work_in([DEVELOPMENT, DEVELOPMENT_REWORDED, few, few], 0))
    options = ("--reasoning-parser", "qwen3")
    with serve(folder, manifest, 16384, options, timeout_seconds=600) as engine:
        for name, cases, decoding in (
            ("standard", DEVELOPMENT, plain),
            ("reworded", DEVELOPMENT_REWORDED, plain),
            ("reworded_thinking", few, thinking),
            ("reworded_same_cases_plain", few, plain),
        ):
            done = measure(engine, cases, decoding, speed_cases=0)
            results[name] = {
                "summary": {
                    "manifest": manifest.digest(),
                    "gpu": gpu_name(),
                    "decoding": decoding.model_dump(),
                    **done.summary,
                },
                "receipts": [receipt.model_dump_json() for receipt in done.receipts],
            }
            print(name, done.summary["success"], flush=True)
    return results


@app.local_entrypoint()
def main() -> None:
    alignment = download.remote()
    print(alignment, flush=True)
    results = wait(evaluate, evaluate.spawn())
    receipts = [line for result in results.values() for line in result["receipts"]]
    summary = {name: result["summary"] for name, result in results.items()}
    save_output({"alignment": alignment, **summary}, receipts, results)
