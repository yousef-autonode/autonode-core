"""Scores a model on generated helpdesk cases."""

import time
from collections import Counter
from typing import Any

from autonode_core.data import near_key
from autonode_core.environments import Receipt
from autonode_core.evaluation import grade_all
from autonode_core.models import Decoding, Engine, run_cases, success_by_slice
from autonode_testbench.helpdesk import (
    STANDARD,
    FinalStateGrader,
    HelpdeskSimulator,
    Wording,
    generate_cases,
    task_spec,
)

# Development cases are looked at freely while building. Release cases are opened once.
DEVELOPMENT_SEED = 100
RELEASE_SEED = 200
CASES = 600


def reserved_requests() -> set[str]:
    """Every request kept for measuring. Names repeat across seeds, so the seed is not enough."""
    return {
        near_key(case.inputs["message"])
        for seed in (DEVELOPMENT_SEED, RELEASE_SEED)
        for case in generate_cases(seed, CASES)
    }


def measure(
    engine: Engine,
    seed: int = DEVELOPMENT_SEED,
    count: int = CASES,
    wording: Wording = STANDARD,
) -> tuple[dict[str, Any], list[Receipt]]:
    spec, simulator, cases = task_spec(), HelpdeskSimulator(), generate_cases(seed, count, wording)
    started = time.monotonic()
    run = run_cases(spec, simulator, cases, engine, Decoding())
    seconds = time.monotonic() - started
    # One at a time, because replies are slower while many share the GPU.
    single = run_cases(spec, simulator, cases[:20], engine, Decoding(), parallel=1)
    scores = grade_all(FinalStateGrader(), run.receipts)
    summary = {
        "environment": simulator.revision,
        "seed": seed,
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
