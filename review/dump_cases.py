"""Writes the test cases a past run used, from that run's own generator. For rescore.py."""

import json
import sys

from autonode_testbench import helpdesk

try:
    from autonode_testbench import measure
except ImportError:  # the earliest runs
    measure = None

sets = {}
for value in vars(measure or object).values():
    if type(value).__name__ == "CaseSet":
        for case in value.cases():
            sets[case.case_id] = case.model_dump(mode="json")
if not sets:  # the first runs had no named sets
    for seed in (100, 200):
        for case in helpdesk.generate_cases(seed, 600):
            sets[case.case_id] = case.model_dump(mode="json")
json.dump(sets, sys.stdout)
