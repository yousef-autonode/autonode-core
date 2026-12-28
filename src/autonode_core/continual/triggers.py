"""Is there a real, lasting problem worth a training cycle?"""

from collections.abc import Sequence

from pydantic import Field

from autonode_core.contracts.base import Contract, Digest, Name


class Window(Contract):
    """What was observed about one kind of work in one period.

    Only outcomes reported by the source system count. A model's own opinion of its work does not.
    """

    cohort: Name
    # Consecutive numbers, so a missing period is noticed.
    period: int = Field(ge=0)
    tasks: int = Field(ge=0)
    # Tasks whose outcome is known and past its due time.
    matured: int = Field(ge=0)
    misses: int = Field(ge=0)
    task_spec_digest: Digest
    # Shares of the period's tasks.
    incomplete: float = Field(default=0, ge=0, le=1)
    untrusted: float = Field(default=0, ge=0, le=1)
    upstream_outage: bool = False


class TriggerPolicy(Contract):
    # The miss rate the workflow was accepted at. It stays fixed, so slow decline is noticed.
    reference_miss_rate: float = Field(ge=0, lt=1)
    minimum_rise: float = Field(gt=0, le=1)
    # How many periods in a row must show it.
    sustained: int = Field(ge=2)
    minimum_matured: int = Field(ge=1)
    # Known outcomes as a share of tasks. With few, the known ones may not be typical.
    minimum_coverage: float = Field(gt=0, le=1)
    maximum_incomplete: float = Field(ge=0, lt=1)
    maximum_untrusted: float = Field(ge=0, lt=1)


class Trigger(Contract):
    cohort: Name
    miss_rate: float
    reason: str


class Reading(Contract):
    triggers: tuple[Trigger, ...]
    # Periods that could not be used, by cohort, with the reasons.
    ignored: dict[Name, tuple[str, ...]]


def detect(windows: Sequence[Window], task_spec_digest: str, policy: TriggerPolicy) -> Reading:
    triggers, ignored = [], {}
    for cohort in sorted({window.cohort for window in windows}):
        recent = sorted((w for w in windows if w.cohort == cohort), key=lambda w: w.period)
        recent = recent[-policy.sustained :]
        problems = tuple(
            f"period {window.period}: {problem}"
            for window in recent
            for problem in _problems(window, task_spec_digest, policy)
        )
        if problems:
            ignored[cohort] = problems
            continue
        unbroken = recent[-1].period - recent[0].period == policy.sustained - 1
        limit = policy.reference_miss_rate + policy.minimum_rise
        if unbroken and all(w.misses > limit * w.matured for w in recent):
            rate = sum(w.misses for w in recent) / sum(w.matured for w in recent)
            triggers.append(
                Trigger(
                    cohort=cohort,
                    miss_rate=rate,
                    reason=f"{rate:.1%} missed over {policy.sustained} periods,"
                    f" against {policy.reference_miss_rate:.1%} when accepted",
                )
            )
    return Reading(triggers=tuple(triggers), ignored=ignored)


def _problems(window: Window, task_spec_digest: str, policy: TriggerPolicy) -> list[str]:
    """Reasons why a high miss rate would say nothing about the model."""
    found = []
    if window.task_spec_digest != task_spec_digest:
        found.append("the task was defined differently")
    if window.upstream_outage:
        found.append("an upstream system was down")
    if window.incomplete > policy.maximum_incomplete:
        found.append("too much telemetry is missing")
    if window.untrusted > policy.maximum_untrusted:
        found.append("too much input from untrusted sources")
    if window.matured < policy.minimum_matured:
        found.append("too few known outcomes")
    elif window.matured < policy.minimum_coverage * window.tasks:
        found.append("too few of the tasks have a known outcome")
    return found
