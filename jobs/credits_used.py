"""Prints what Modal has charged over the last six days. Starts no GPU and costs nothing."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import modal
from modal.billing import workspace_billing_report

app = modal.App("autonode-credits-used")


@app.local_entrypoint()
def main() -> None:
    now = datetime.now(UTC)
    # Hourly reports cover at most a week, and leave out the hour that is still running.
    rows = workspace_billing_report(start=now - timedelta(days=6), end=now, resolution="h")
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for row in rows:
        item = row if isinstance(row, dict) else vars(row)
        totals[item["description"]] += Decimal(item["cost"])
    for name, cost in sorted(totals.items()):
        print(f"{cost:8.2f}  {name}")
    print(f"{sum(totals.values()):8.2f}  total, US dollars")
