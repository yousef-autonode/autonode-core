"""Package 10: the untrained model learns from its own fresh attempts and their verified results.

Uses practice cases only. The scripted expert's attempts are registered with the tasks but never
shown to the model. Costs about $5.
"""

from methods import run_reinforce
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run_reinforce("helpdesk")
