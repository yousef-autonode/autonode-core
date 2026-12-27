"""Trains on the scripted expert's demonstrations and measures the result. Costs about $3."""

from shared import ROOT
from training_run import app, train_and_measure

PRACTICE_CASES = 3000


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import TrainingJob
    from autonode_testbench.practice import PROVENANCE, make_demonstrations

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(ledger, policy, output / "rows", PRACTICE_CASES)
        job = TrainingJob(base=base.digest(), dataset_id=practice.dataset.record_id, epochs=1)
        # Named after the settings and the data, so two different runs never share a folder.
        name = f"sft-{job.digest()[7:19]}"
        train_and_measure(name, job, practice, ledger, policy, Method.SFT, PROVENANCE)
