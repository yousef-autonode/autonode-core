"""Compares ways to serve one candidate faster without changing it. Costs at most about $0.50.

Uses development cases only. A faster way counts only if it does the same as plain serving.
"""

import json
from pathlib import Path
from typing import Any

import modal
from shared import WEIGHTS, gpu_name, save_output, serving, wait, weights

CANDIDATE = "sft-27d33a823555"
CASES = 40


def drafting(**settings: Any) -> list[str]:
    return ["--speculative-config", json.dumps(settings)]


WAYS = {
    "plain": [],
    "own_draft_head_1": drafting(method="mtp", num_speculative_tokens=1),
    "own_draft_head_3": drafting(method="mtp", num_speculative_tokens=3),
    "copy_from_prompt": drafting(method="ngram", num_speculative_tokens=5, prompt_lookup_max=4),
}

app = modal.App("autonode-speed-check")


def with_draft_head(base: Path, model: Path, target: Path) -> Path:
    """The export leaves out the base model's draft head, so put the original beside it."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    target.mkdir()
    for path in model.iterdir():
        (target / path.name).symlink_to(path)
    head = {}
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, "pt") as tensors:
            head |= {k: tensors.get_tensor(k) for k in tensors.keys() if k.startswith("mtp.")}
    if not head:
        raise SystemExit("the base model has no draft head")
    save_file(head, target / "draft-head.safetensors", {"format": "pt"})
    index = target / "model.safetensors.index.json"
    if index.exists():
        places = json.loads(index.read_text())
        index.unlink()  # only the link
    else:
        with safe_open(target / "model.safetensors", "pt") as tensors:
            places = {
                "metadata": {},
                "weight_map": dict.fromkeys(tensors.keys(), "model.safetensors"),
            }
    places["weight_map"] |= dict.fromkeys(head, "draft-head.safetensors")
    index.write_text(json.dumps(places))
    return target


@app.function(
    image=serving,
    gpu="A10",
    volumes={str(WEIGHTS): weights},
    timeout=35 * 60,
    max_containers=1,
    retries=0,
)
def evaluate() -> tuple[dict[str, Any], list[str]]:
    from autonode_core.models import Decoding, ModelManifest, fetch, run_cases, serve
    from autonode_testbench.helpdesk import HelpdeskSimulator, task_spec
    from autonode_testbench.measure import DEVELOPMENT_REWORDED

    print(f"started on {gpu_name()}", flush=True)
    base = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    home = WEIGHTS / "candidates" / CANDIDATE
    manifest = ModelManifest.model_validate_json((home / "manifest.json").read_text())
    manifest.verify_files(home / "model")
    folder = with_draft_head(fetch(base, WEIGHTS), home / "model", Path("/tmp/with-head"))
    cases = DEVELOPMENT_REWORDED.cases()[:CASES]
    results: dict[str, Any] = {}
    expected: list[str] = []
    for name, options in WAYS.items():
        try:
            with serve(folder, manifest, options=options) as engine:
                run = run_cases(
                    task_spec(), HelpdeskSimulator(), cases, engine, Decoding(), parallel=1
                )
        except Exception as error:
            results[name] = {"failed": str(error)[:300]}
            print(name, results[name], flush=True)
            continue
        receipts = [receipt.model_dump_json() for receipt in run.receipts]
        expected = expected or receipts
        results[name] = {
            "same_as_plain": sum(a == b for a, b in zip(receipts, expected, strict=True)),
            "replies": len(run.latencies_ms),
            "reply_ms": {str(share): round(run.latency_ms(share)) for share in (0.5, 0.95, 0.99)},
        }
        print(name, results[name], flush=True)
    return {"candidate": CANDIDATE, "gpu": gpu_name(), "cases": CASES, "ways": results}, expected


@app.local_entrypoint()
def main() -> None:
    save_output(*wait(evaluate, evaluate.spawn()))
