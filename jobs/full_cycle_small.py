"""The same as full_cycle with very little of everything, to find mistakes. Costs about $1.50."""

from cycle_on_gpus import run
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run(small=True)
