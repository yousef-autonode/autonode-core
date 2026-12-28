"""Trains on the scripted expert's demonstrations and measures the result. Costs about $3."""

from methods import run_sft
from training_run import app


@app.local_entrypoint()
def main() -> None:
    run_sft("helpdesk")
