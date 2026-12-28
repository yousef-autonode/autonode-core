"""Package 14, step 4: is another foundation model good enough to move to? Costs about $4.

IBM's Granite 4.2 has another architecture and vocabulary than the model in use, so nothing trained
before can be carried over except the examples. It is measured untrained and trained, and both are
compared with the release in use.
"""

import json
from typing import Any

from methods import run_sft
from shared import ROOT, wait
from training_run import app, evaluate, manifest_of

NEW_BASE = "models/granite-4.2-3b.json"
IN_USE = "sft-1a38a3a33f35"
# What the customer accepts losing for a newer model, as a share of the cases.
MAXIMUM_LOSS = 0.02


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.environments import Receipt
    from autonode_core.evaluation import grade_all
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AcceptancePolicy
    from autonode_core.portability import Measured, decide_migration
    from autonode_testbench.helpdesk import HELPDESK, sentence_of

    acceptance = load_definition(
        AcceptancePolicy, ROOT / "examples/helpdesk/acceptance_policy.json"
    )
    new_base = load_definition(ModelManifest, ROOT / NEW_BASE)
    untrained = wait(evaluate, evaluate.spawn(None, new_base.model_dump_json()))
    print("new model, untrained", {k: v["summary"]["success"] for k, v in untrained.items()})
    existing = wait(evaluate, evaluate.spawn(IN_USE, manifest_of.remote(IN_USE)))
    trained = run_sft("helpdesk", NEW_BASE)

    def scores(result: dict[str, Any]) -> Any:
        receipts = map(Receipt.model_validate_json, result["receipts"])
        return grade_all(HELPDESK.grader(), receipts)

    def measured(result: dict[str, Any]) -> Measured:
        return Measured(scores(result), result["summary"]["single_reply_ms_p95"])

    decisions = {}
    for name in ("standard", "reworded"):
        # Cases with the same sentence are solved or missed together.
        together = (
            (lambda score: score.family)
            if name == "standard"
            else (lambda score: sentence_of(score.case_id))
        )
        found = decide_migration(
            scores(existing[name]),
            measured(untrained[name]),
            measured(trained[name]),
            acceptance,
            MAXIMUM_LOSS,
            together,
        )
        decisions[name] = {"move": found.move, "obstacles": found.obstacles}
    print("decision", json.dumps(decisions, indent=2), flush=True)
    evidence = {"untrained": untrained, "in_use": existing, "decisions": decisions}
    (ROOT / "output" / "migration.json").write_text(json.dumps(evidence))
