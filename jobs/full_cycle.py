"""One learning cycle without a person, on simulated work with real models. Costs about $6."""

from cycle_on_gpus import run
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run(small=False)
