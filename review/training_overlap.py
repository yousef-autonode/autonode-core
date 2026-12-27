"""Looks inside the practice rows a run really used and compares them with every test request.

Usage: training_overlap.py OUTPUT_FOLDER CASES.json
"""

import json
import re
import sys
from pathlib import Path


def key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def messages(value):
    if isinstance(value, dict):
        for name, inner in value.items():
            if name == "message" and isinstance(inner, str):
                yield inner
            else:
                yield from messages(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from messages(inner)


output, cases = Path(sys.argv[1]), json.load(open(sys.argv[2]))
rows = []
for path in sorted(output.rglob("*.jsonl")):
    if path.name != "receipts.jsonl":
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
asked = {key(m) for row in rows for m in messages(row)}
tests = {key(c["inputs"]["message"]): i for i, c in cases.items()}
shared = [tests[k] for k in asked & tests.keys()]
text = json.dumps(rows)
people = [c["family"] for c in cases.values() if f'"{c["family"]}"' in text]
print(f"practice rows {len(rows)}, distinct requests {len(asked)}, test requests {len(tests)}")
print(f"requests in both: {len(shared)} {shared[:5]}; test people in practice: {len(people)}")
