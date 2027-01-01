"""Scores a model on generated helpdesk cases."""

import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any, Protocol

from autonode_core.data import near_key
from autonode_core.environments import Case, Receipt
from autonode_core.evaluation import grade_all
from autonode_core.models import ALONE, Decoding, Engine, run_cases, success_by_slice
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import (
    HELPDESK,
    generate_cases,
)
from autonode_testbench.wording import STANDARD, Wording, development, independent

CASES = 600
# About 500 replies, so the slowest twentieth is about 25 of them.
SPEED_CASES = 100


class Cases(Protocol):
    @property
    def seed(self) -> int: ...

    def cases(self) -> list[Case]: ...


@dataclass(frozen=True)
class CaseSet:
    seed: int
    # Read only when needed, so nothing touches the sealed sentences by accident.
    wording: Callable[[], Wording]
    count: int = CASES

    def cases(self) -> list[Case]:
        return generate_cases(self.seed, self.count, self.wording())


# Looked at freely while building.
DEVELOPMENT = CaseSet(110, lambda: STANDARD)
DEVELOPMENT_REWORDED = CaseSet(310, development, 1200)
# Opened once, to judge one candidate. Seeds 200, 201 and 400 judged earlier ones.
RELEASE = CaseSet(210, lambda: STANDARD)
RELEASE_REWORDED = CaseSet(410, lambda: independent("sealed"), 1200)
MEASURED = (DEVELOPMENT, DEVELOPMENT_REWORDED, RELEASE, RELEASE_REWORDED)


@cache
def reserved_requests() -> frozenset[str]:
    """Every request kept for measuring. Names repeat across seeds, so the seed is not enough."""
    return frozenset(
        near_key(case.inputs["message"]) for chosen in MEASURED for case in chosen.cases()
    )


def work_in(chosen: Iterable[Cases], speed_cases: int = SPEED_CASES) -> int:
    """What measure() will do, as progress counts it."""
    counts = [len(cases.cases()) for cases in chosen]
    return sum(count + ALONE * min(count, speed_cases) for count in counts)


@dataclass(frozen=True)
class Measurement:
    summary: dict[str, Any]
    receipts: list[Receipt]
    # Every reply time measured one at a time, so the speed mark can be checked again.
    reply_ms: list[float]


def measure(
    engine: Engine,
    chosen: Cases = DEVELOPMENT,
    decoding: Decoding | None = None,
    speed_cases: int = SPEED_CASES,
    family: Family = HELPDESK,
) -> Measurement:
    """speed_cases=0 skips the slow one-at-a-time timing, for a model that will not be served."""
    decoding = decoding or Decoding()
    spec, simulator, cases = family.spec(), family.simulator(), chosen.cases()
    started = time.monotonic()
    run = run_cases(spec, simulator, cases, engine, decoding)
    seconds = time.monotonic() - started
    # One at a time, because replies are slower while many share the GPU.
    timed = cases[:speed_cases]
    single = run_cases(spec, simulator, timed, engine, decoding, parallel=1) if timed else None
    scores = grade_all(family.grader(), run.receipts)
    summary = {
        "environment": simulator.revision,
        "seed": chosen.seed,
        "success": success_by_slice(scores),
        "success_by_kind": success_by_slice(
            [
                s.model_copy(update={"slices": (family.label(s.case_id).split("/")[0],)})
                for s in scores
            ]
        ),
        "failed_sentences": Counter(family.label(s.case_id) for s in scores if not s.success),
        # Within each kind of case, since most kinds cannot go wrong this way.
        "serious_errors": {
            name: (wrong, count)
            for name, (wrong, count) in success_by_slice(
                [s.model_copy(update={"success": bool(s.errors)}) for s in scores]
            ).items()
            if wrong
        },
        "errors": dict(Counter(e for s in scores for e in s.errors)),
        "invalid": sum(s.invalid for s in scores),
        "truncated": run.truncated,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "run_seconds": round(seconds, 1),
        "busy_reply_ms_p95": round(run.latency_ms(0.95)),
        "single_reply_ms_p95": round(single.latency_ms(0.95)) if single else None,
    }
    return Measurement(summary, run.receipts, single.latencies_ms if single else [])
