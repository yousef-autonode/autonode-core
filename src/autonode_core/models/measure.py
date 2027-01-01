"""Runs a model over many cases at once and reports what it did and what it cost."""

from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from autonode_core import progress
from autonode_core.environments import (
    AttemptStatus,
    Case,
    Limits,
    Receipt,
    Simulator,
    run_attempt,
)
from autonode_core.errors import ContractError
from autonode_core.evaluation.grading import CaseScore
from autonode_core.models.agent import ModelAgent
from autonode_core.models.engine import Decoding, Engine, Generation
from autonode_core.workflows import TaskSpec

if TYPE_CHECKING:
    from autonode_core.agents.harness import Harness


@dataclass(frozen=True)
class Run:
    receipts: list[Receipt]
    latencies_ms: list[float]
    prompt_tokens: int
    completion_tokens: int
    # Replies cut off by the token limit.
    truncated: int

    def latency_ms(self, share: float) -> float:
        """The time within which this share of the replies arrived."""
        if not self.latencies_ms:
            raise ContractError("no_replies", "nothing was generated")
        ordered = sorted(self.latencies_ms)
        return ordered[min(int(share * len(ordered)), len(ordered) - 1)]


# A case done alone takes about ten times as long as one of many that share the GPU.
ALONE = 10


def weight(parallel: int) -> float:
    """What a case counts for in the progress, when this many are done at once."""
    return max(1, ALONE / parallel)


def run_cases(
    spec: TaskSpec,
    simulator: Simulator,
    cases: Sequence[Case],
    engine: Engine,
    decoding: Decoding,
    limits: Limits | None = None,
    parallel: int = 32,
    harness: "Harness | None" = None,
) -> Run:
    """harness is the agent that the model works for. Without one, Core's own."""
    broke: list[str] = []

    def through(harness: "Harness", case: Case) -> tuple[Receipt, list[Generation]]:
        from autonode_core.agents.harness import about, run_harness

        work = spec, simulator, case, harness, about(engine, case), decoding, limits
        result, asked = run_harness(*work)
        if result.error is not None:
            broke.append(f"{case.case_id}: {result.error}")
        progress.add(weight(parallel))
        return result.receipt, [one.said for one in asked]

    def attempt(case: Case) -> tuple[Receipt, list[Generation]]:
        if harness is not None:
            return through(harness, case)
        agent = ModelAgent(engine, decoding)
        result = run_attempt(spec, simulator, case, agent, limits)
        if result.status is AttemptStatus.AGENT_ERROR:
            # A server failure must stop the run, not be scored as the model's mistake.
            raise ContractError("attempt_failed", f"{case.case_id}: {result.error}")
        progress.add(weight(parallel))
        return result.receipt, agent.generations

    with ThreadPoolExecutor(parallel) as pool:
        pending = [pool.submit(attempt, case) for case in cases]
        try:
            done = [future.result() for future in pending]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    if broke and len(broke) == len(done) > 1:
        # One that a model confuses now and then is the model's fault. This is not.
        raise ContractError("agent_broken", f"it never finished, such as {broke[0]}")
    replies = [generation for _, said in done for generation in said]
    return Run(
        receipts=[receipt for receipt, _ in done],
        latencies_ms=[reply.latency_ms for reply in replies],
        prompt_tokens=sum(reply.prompt_tokens for reply in replies),
        completion_tokens=sum(reply.completion_tokens for reply in replies),
        truncated=sum(reply.finish_reason == "length" for reply in replies),
    )


def success_by_slice(scores: Sequence[CaseScore]) -> dict[str, tuple[int, int]]:
    """Successes and cases, overall and for each slice."""
    won: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for score in scores:
        for name in ("all", *score.slices):
            total[name] += 1
            won[name] += score.success
    return {name: (won[name], total[name]) for name in sorted(total)}
