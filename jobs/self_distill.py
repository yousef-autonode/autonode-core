"""Package 09: the student learns from its own corrected attempts. Costs about $3."""

from from_notes import run
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run(corrections=True)
