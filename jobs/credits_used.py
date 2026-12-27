"""Prints what Modal has charged this month. Starts no GPU and costs nothing."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import modal
from modal.billing import workspace_billing_report

app = modal.App("autonode-credits-used")


@app.local_entrypoint()
def main() -> None:
    now = datetime.now(UTC)
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # Only whole hours are reported, so the running hour is missing.
    rows = workspace_billing_report(start=start, end=now + timedelta(hours=1), resolution="h")
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for row in rows:
        item = row if isinstance(row, dict) else vars(row)
        totals[item["description"]] += Decimal(item["cost"])
    for name, cost in sorted(totals.items()):
        print(f"{cost:8.2f}  {name}")
    print(f"{sum(totals.values()):8.2f}  total, US dollars")
