"""Shows how a model failed: the most common tool sequences per slice, with examples."""

import sys
from collections import Counter
from pathlib import Path

from autonode_core.environments import Receipt, ToolStatus
from autonode_core.evaluation.grading import grade_all, load_receipts
from autonode_testbench.helpdesk import FinalStateGrader

EXAMPLES = 2


def sequence(receipt: Receipt) -> str:
    """Tool names in order. A question mark means the call timed out."""
    return " > ".join(
        step.action.tool + ("?" if step.result.status is ToolStatus.TIMEOUT else "")
        for step in receipt.steps
    )


def show(receipt: Receipt) -> None:
    print(f"\n  {receipt.case_id} {receipt.status} {receipt.slices}")
    for step in receipt.steps:
        result = step.result.model_dump(mode="json", exclude_none=True)
        print(f"    {step.action.tool} {step.action.arguments} -> {result}")
    print(f"    said: {receipt.final_message!r}")
    print(f"    expected: {receipt.expected_state}")


def main(path: Path) -> None:
    receipts = load_receipts(path)
    scored = list(zip(receipts, grade_all(FinalStateGrader(), receipts), strict=True))
    for name in sorted({name for receipt in receipts for name in receipt.slices}):
        inside = [(receipt, score) for receipt, score in scored if name in receipt.slices]
        for success in (True, False):
            group = [receipt for receipt, score in inside if score.success is success]
            print(f"\n== {name}: {len(group)} {'succeeded' if success else 'failed'}")
            for pattern, count in Counter(map(sequence, group)).most_common(5):
                print(f"  {count:4} {pattern}")
            if not success:
                for receipt in filter(lambda r: r.steps, group):
                    print(f"  {receipt.case_id}: {receipt.steps[0].result.result}"[:300])
            for receipt in group[: 1 if success else EXAMPLES]:
                show(receipt)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
