"""Compares a candidate with the incumbent on the release cases. Costs at most about $1.

Run it once per candidate. Choosing between candidates by their release scores would turn the
release cases into training guidance.
"""

from pathlib import Path
from typing import Any

import modal
from shared import GPUS, ROOT, WEIGHTS, gpu_name, save_output, serving, wait, weights

CANDIDATE = "sft-6e1105fbd002"
# Requests in words no training example used. Reported beside the verdict, never part of it.
REWORDED_SEED, REWORDED_CASES = 300, 300

app = modal.App("autonode-release-test")


@app.function(
    image=serving,
    gpu=GPUS,
    volumes={str(WEIGHTS): weights},
    timeout=30 * 60,
    max_containers=2,
    retries=0,
)
def evaluate(candidate: str | None) -> tuple[dict[str, Any], list[str]]:
    from autonode_core.evaluation import grade_all
    from autonode_core.models import ModelManifest, fetch, serve
    from autonode_testbench.helpdesk import REWORDED, FinalStateGrader
    from autonode_testbench.measure import RELEASE_SEED, measure

    print(f"started on {gpu_name()}", flush=True)
    if candidate is None:
        manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
        folder = fetch(manifest, WEIGHTS)
    else:
        home = WEIGHTS / "candidates" / candidate
        manifest = ModelManifest.model_validate_json((home / "manifest.json").read_text())
        folder = home / "model"
        manifest.verify_files(folder)
    with serve(folder, manifest) as engine:
        summary, receipts = measure(engine, RELEASE_SEED)
        reworded, attempts = measure(engine, REWORDED_SEED, REWORDED_CASES, REWORDED)
    summary["reworded"] = {key: reworded[key] for key in ("success", "errors", "invalid")}
    failed = [
        r
        for r, s in zip(attempts, grade_all(FinalStateGrader(), attempts), strict=True)
        if not s.success
    ]
    for receipt in failed[:12]:
        calls = [(s.action.tool, s.action.arguments, s.result.status.value) for s in receipt.steps]
        asked = receipt.expected_state["requests"]
        print("reworded failure:", candidate, asked, calls, receipt.final_message)
    about = {"manifest": manifest.digest(), "gpu": gpu_name()}
    return {**about, **summary}, [r.model_dump_json() for r in receipts]


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.environments import Receipt
    from autonode_core.evaluation import compare, grade_all, judge
    from autonode_core.policy import AcceptancePolicy
    from autonode_testbench.helpdesk import FinalStateGrader

    policy = load_definition(AcceptancePolicy, ROOT / "examples/helpdesk/acceptance_policy.json")
    calls = [evaluate.spawn(None), evaluate.spawn(CANDIDATE)]
    (before, old), (after, new) = [wait(evaluate, call) for call in calls]
    # Scored again here from the receipts alone, not taken from the workers' own summaries.
    scores = [
        grade_all(FinalStateGrader(), [Receipt.model_validate_json(line) for line in lines])
        for lines in (old, new)
    ]
    comparison = compare(*scores, policy.confidence)
    verdict = judge(policy, comparison, after["single_reply_ms_p95"])
    result = {
        "candidate": CANDIDATE,
        "policy": policy.digest(),
        "approved_by": policy.approved_by,
        "accepted": verdict.accepted,
        "reasons": verdict.reasons,
        "gain": comparison.gain,
        "interval": comparison.interval,
        "families": comparison.families,
        "fixed": comparison.fixed,
        "lost": comparison.lost,
        "new_errors": dict(comparison.new_errors),
        "slice_gains": comparison.slice_gains,
    }
    save_output({"result": result, "incumbent": before, "after_training": after}, new)
