"""Package 10 on the second kind of work. Costs about $5."""

from methods import run_reinforce
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run_reinforce("invoices")
