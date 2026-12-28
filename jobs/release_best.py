"""Release the best model without a person, on simulated work. Costs about $1.30.

Needs the run number of the full cycle in jobs/carry_on.txt, for the untrained model's results.
"""

from cycle_on_gpus import release_best
from training_run import app


@app.local_entrypoint()
def main() -> None:
    release_best("sft-1a38a3a33f35")
