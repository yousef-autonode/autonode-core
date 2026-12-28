"""The second kind of work: measure the untrained model, then train on the expert. About $3.

If the untrained model already does well, there is nothing for training to show, so it stops.
"""

import json

from methods import run_sft
from shared import ROOT, wait
from training_run import app, evaluate

ENOUGH_TO_LEARN = 0.9


@app.local_entrypoint()
def main() -> None:
    before = wait(
        evaluate, evaluate.spawn(None, (ROOT / "models/qwen3.5-4b.json").read_text(), "invoices")
    )
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    # Kept beside the trained model's evidence, so the two can be compared later.
    (output / "untrained.json").write_text(json.dumps(before))
    print("untrained", json.dumps(before["standard"]["summary"], indent=2), flush=True)
    right, total = before["standard"]["summary"]["success"]["all"]
    if right > ENOUGH_TO_LEARN * total:
        raise SystemExit(f"the untrained model already solves {right} of {total}")
    run_sft("invoices")
