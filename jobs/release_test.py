"""Compares a candidate with the incumbent on the release cases. Costs at most about $2.

Run it once per candidate, with release cases no earlier candidate has seen. Choosing between
candidates by their release scores would turn the release cases into training guidance.
"""

from pathlib import Path
from typing import Any

import modal
from shared import (
    ROOT,
    WEIGHTS,
    gpu_name,
    measure_all,
    save_output,
    serving,
    wait,
    watched,
    weights,
)

CANDIDATE = "sft-1a38a3a33f35"

app = modal.App("autonode-release-test")


@app.function(
    image=serving,
    gpu="A10",  # the card every earlier reply time was measured on
    volumes={str(WEIGHTS): weights},
    timeout=75 * 60,
    max_containers=2,
    retries=0,
)
@watched(75 * 60)
def evaluate(candidate: str | None) -> dict[str, dict[str, Any]]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_testbench.measure import RELEASE, RELEASE_REWORDED

    print(f"started on {gpu_name()}", flush=True)
    if candidate is None:
        manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
        folder = fetch(manifest, WEIGHTS)
    else:
        home = WEIGHTS / "candidates" / candidate
        manifest = ModelManifest.model_validate_json((home / "manifest.json").read_text())
        folder = home / "model"
        manifest.verify_files(folder)
    return measure_all(folder, manifest, {"standard": RELEASE, "reworded": RELEASE_REWORDED})


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.environments import Receipt
    from autonode_core.evaluation import compare, grade_all, judge
    from autonode_core.policy import AcceptancePolicy
    from autonode_testbench.helpdesk import FinalStateGrader, sentence_of

    policy = load_definition(AcceptancePolicy, ROOT / "examples/helpdesk/acceptance_policy.json")
    calls = [evaluate.spawn(None), evaluate.spawn(CANDIDATE)]
    before, after = [wait(evaluate, call) for call in calls]
    report: dict[str, Any] = {
        "candidate": CANDIDATE,
        "policy": policy.digest(),
        "approved_by": policy.approved_by,
    }
    everything = []
    for name in ("standard", "reworded"):
        old, new = before[name], after[name]
        # Scored again here from the receipts alone, not taken from the workers' own summaries.
        scores = [
            grade_all(
                FinalStateGrader(), [Receipt.model_validate_json(line) for line in run["receipts"]]
            )
            for run in (old, new)
        ]
        # The standard cases have one sentence per kind, so there only people can be resampled.
        # Otherwise a sentence decides several cases at once, which makes sentences the sample.
        together = {} if name == "standard" else {"family_of": lambda s: sentence_of(s.case_id)}
        comparison = compare(*scores, policy.confidence, **together)
        verdict = judge(policy, comparison, new["summary"]["single_reply_ms_p95"])
        report[name] = {
            "accepted": verdict.accepted,
            "reasons": verdict.reasons,
            "gain": comparison.gain,
            "interval": comparison.interval,
            "resampled_groups": comparison.families,
            "fixed": comparison.fixed,
            "lost": comparison.lost,
            "new_errors": dict(comparison.new_errors),
            "slice_gains": comparison.slice_gains,
            "incumbent": old["summary"],
            "after_training": new["summary"],
        }
        everything += new["receipts"]
    save_output(report, everything, {"untrained": before, "trained": after})
