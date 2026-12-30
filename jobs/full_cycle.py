"""One learning cycle without a person, on simulated work. Costs about $28 to $45."""

from cycle_on_gpus import run
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run(small=False)
