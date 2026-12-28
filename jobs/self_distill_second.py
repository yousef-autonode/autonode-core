"""Package 09, step 5: a second round on new work, and a check of what the first round taught.

Goes on from the model that learned helpdesk work from notes, now with notes on supplier invoices.
Costs about $3.
"""

from from_notes import run
from training_run import app

FIRST_ROUND = "self-1e320d6e2181"


@app.local_entrypoint()
def main() -> None:
    run(bench="invoices", start=FIRST_ROUND, older={"helpdesk": FIRST_ROUND})
