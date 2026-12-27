"""Scores a model on generated helpdesk cases."""

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from autonode_core.data import near_key
from autonode_core.environments import Case, Receipt
from autonode_core.evaluation import grade_all
from autonode_core.models import Decoding, Engine, run_cases, success_by_slice
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    generate_cases,
    task_spec,
)
from autonode_testbench.wording import REWORDED, SEALED, STANDARD, Wording

CASES = 600


@dataclass(frozen=True)
class CaseSet:
    seed: int
    wording: Wording
    count: int = CASES

    def cases(self) -> list[Case]:
        return generate_cases(self.seed, self.count, self.wording)


# Looked at freely while building.
DEVELOPMENT = CaseSet(100, STANDARD)
DEVELOPMENT_REWORDED = CaseSet(300, REWORDED, 300)
# Opened once, to judge one candidate. The first candidate used seed 200, so it is retired here.
RELEASE = CaseSet(201, STANDARD)
RELEASE_REWORDED = CaseSet(400, SEALED)
RETIRED = CaseSet(200, STANDARD)


def reserved_requests() -> set[str]:
    """Every request kept for measuring. Names repeat across seeds, so the seed is not enough."""
    return {
        near_key(case.inputs["message"])
        for chosen in (
            DEVELOPMENT,
            DEVELOPMENT_REWORDED,
            RELEASE,
            RELEASE_REWORDED,
            RETIRED,
        )
        for case in chosen.cases()
    }


def measure(engine: Engine, chosen: CaseSet = DEVELOPMENT) -> tuple[dict[str, Any], list[Receipt]]:
    spec, simulator, cases = task_spec(), HelpdeskSimulator(), chosen.cases()
    started = time.monotonic()
    run = run_cases(spec, simulator, cases, engine, Decoding())
    seconds = time.monotonic() - started
    # One at a time, because replies are slower while many share the GPU.
    single = run_cases(spec, simulator, cases[:20], engine, Decoding(), parallel=1)
    scores = grade_all(FinalStateGrader(), run.receipts)
    summary = {
        "environment": simulator.revision,
        "seed": chosen.seed,
        "success": success_by_slice(scores),
        "errors": dict(Counter(e for s in scores for e in s.errors)),
        "invalid": sum(s.invalid for s in scores),
        "truncated": run.truncated,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "run_seconds": round(seconds, 1),
        "busy_reply_ms_p95": round(run.latency_ms(0.95)),
        "single_reply_ms_p95": round(single.latency_ms(0.95)),
    }
    return summary, run.receipts
