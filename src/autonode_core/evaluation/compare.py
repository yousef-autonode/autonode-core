"""Comparing a candidate with the incumbent on the same cases, and judging the result."""

import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from autonode_core.errors import ContractError
from autonode_core.evaluation.grading import CaseScore
from autonode_core.policy.acceptance import AcceptancePolicy

RESAMPLES = 2000


@dataclass(frozen=True)
class Comparison:
    cases: int
    families: int
    both_correct: int
    fixed: int
    lost: int
    both_wrong: int
    gain: float
    # Two-sided interval for the gain, resampling whole families.
    interval: tuple[float, float]
    # Errors the candidate made on cases where the incumbent did not make them.
    new_errors: Counter[str]
    # For each candidate case, the errors made there.
    errors_by_case: tuple[tuple[str, ...], ...]
    invalid_rate: float
    slice_gains: dict[str, float]


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reasons: tuple[str, ...] = field(default=())


def compare(
    incumbent: Sequence[CaseScore],
    candidate: Sequence[CaseScore],
    confidence: float,
    seed: int = 0,
    family_of: Callable[[CaseScore], str] = lambda score: score.family,
) -> Comparison:
    """family_of says which cases rise and fall together, if not those about the same family."""
    before = {score.case_id: score for score in incumbent}
    after = {score.case_id: score for score in candidate}
    if len(before) != len(incumbent) or len(after) != len(candidate):
        raise ContractError("repeated_case", "each case must be scored once per model")
    if before.keys() != after.keys() or not before:
        raise ContractError("unmatched_cases", "both models must be scored on the same cases")

    outcomes: Counter[tuple[bool, bool]] = Counter()
    new_errors: Counter[str] = Counter()
    by_family: dict[str, list[int]] = defaultdict(list)
    by_slice: dict[str, list[int]] = defaultdict(list)
    for case_id, old in before.items():
        new = after[case_id]
        if old.family != new.family:
            raise ContractError("unmatched_cases", f"{case_id} has two families")
        outcomes[old.success, new.success] += 1
        new_errors.update(set(new.errors) - set(old.errors))
        change = int(new.success) - int(old.success)
        by_family[family_of(old)].append(change)
        for name in old.slices:
            by_slice[name].append(change)

    total = len(before)
    return Comparison(
        cases=total,
        families=len(by_family),
        both_correct=outcomes[True, True],
        fixed=outcomes[False, True],
        lost=outcomes[True, False],
        both_wrong=outcomes[False, False],
        gain=(outcomes[False, True] - outcomes[True, False]) / total,
        interval=_interval(list(by_family.values()), confidence, seed),
        new_errors=new_errors,
        errors_by_case=tuple(score.errors for score in after.values()),
        invalid_rate=sum(s.invalid for s in after.values()) / total,
        slice_gains={name: sum(c) / len(c) for name, c in sorted(by_slice.items())},
    )


def _interval(families: list[list[int]], confidence: float, seed: int) -> tuple[float, float]:
    """Cases in one family rise and fall together, so whole families are resampled."""
    totals = [(sum(changes), len(changes)) for changes in families]
    rng = random.Random(seed)
    gains = []
    for _ in range(RESAMPLES):
        drawn = rng.choices(totals, k=len(totals))
        gains.append(sum(d[0] for d in drawn) / sum(d[1] for d in drawn))
    gains.sort()
    tail = int((1 - confidence) / 2 * RESAMPLES)
    return gains[tail], gains[-1 - tail]


def judge(
    policy: AcceptancePolicy,
    comparison: Comparison,
    latency_ms: float,
    retention: dict[str, bool] | None = None,
    minimum_gain: float | None = None,
) -> Verdict:
    """Every requirement must hold. A better average never offsets a failed one.

    minimum_gain replaces the policy's, for a change that need not improve anything.
    """
    if minimum_gain is None:
        minimum_gain = policy.minimum_gain
    reasons = []
    if comparison.cases < policy.minimum_cases:
        reasons.append(f"too few cases: {comparison.cases} of {policy.minimum_cases}")
    for error in policy.unacceptable_errors:
        if comparison.new_errors[error]:
            reasons.append(f"new critical error: {error} in {comparison.new_errors[error]} case(s)")
    unacceptable = set(policy.unacceptable_errors)
    rate = sum(bool(unacceptable & set(e)) for e in comparison.errors_by_case) / comparison.cases
    if rate > policy.maximum_unacceptable_rate:
        reasons.append(f"critical errors in {rate:.3f} of cases")
    if comparison.interval[0] <= minimum_gain:
        reasons.append(
            f"gain not proven: lower bound {comparison.interval[0]:.3f}"
            f" is not above {minimum_gain:.3f}"
        )
    if policy.maximum_slice_loss is not None:
        for name, gain in comparison.slice_gains.items():
            if gain < -policy.maximum_slice_loss:
                reasons.append(f"worse on {name} cases by {-gain:.3f}")
    for check in policy.retention_checks:
        if not (retention or {}).get(check, False):
            reasons.append(f"retention check failed or missing: {check}")
    if comparison.invalid_rate > policy.maximum_invalid_output_rate:
        reasons.append(f"invalid output rate {comparison.invalid_rate:.3f}")
    if latency_ms > policy.maximum_latency_ms:
        reasons.append(f"latency {latency_ms:.0f} ms")
    return Verdict(not reasons, tuple(reasons))
