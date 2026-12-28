"""Packages 08 to 10: ordinary supervised training on no more cases than the other methods had, and
the sixth model's own recipe with another seed. Costs about $4.

The sixth model learned from 3,000 cases, self-distillation and reinforcement learning from 600, and
distillation from 1,200. Comparing them with it says nothing about the methods.
"""

from methods import run_sft
from shared import ROOT
from training_run import app

RUNS = ((600, 0), (1200, 0), (3000, 1))


@app.local_entrypoint()
def main() -> None:
    output = ROOT / "output"
    for cases, seed in RUNS:
        results = run_sft("helpdesk", cases=cases, seed=seed)
        print(
            f"{cases} cases, seed {seed}", {k: v["summary"]["success"] for k, v in results.items()}
        )
        for name in ("summary.json", "evidence.json", "receipts.jsonl", "ledger.sqlite"):
            (output / name).rename(output / f"{cases}-{seed}-{name}")
