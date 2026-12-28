"""Package 09 without the corrections, to show what they add. Costs about $3."""

from from_notes import run
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run(corrections=False)
