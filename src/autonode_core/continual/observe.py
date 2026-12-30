"""Counts what the ledger says about recent work, period by period."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from datetime import datetime

from pydantic import Field

from autonode_core.capture.trajectory import reconstruct
from autonode_core.continual.triggers import Window
from autonode_core.contracts import Task
from autonode_core.contracts.base import Contract, Identifier, Timestamp
from autonode_core.errors import ContractError
from autonode_core.store.ledger import Session


class ObservationPolicy(Contract):
    # Periods are counted from here, so their numbers never shift.
    origin: Timestamp
    period_seconds: float = Field(gt=0)
    # Whose outcomes count. The model's own systems must not be listed.
    outcome_sources: frozenset[Identifier] = Field(min_length=1)
    # Where tasks may come from without being counted as untrusted.
    task_sources: frozenset[Identifier] = Field(min_length=1)
    # Whose corrections may be learned from.
    correction_sources: frozenset[Identifier] = frozenset()


# What the recorder lost, as opposed to an outcome that is merely not known yet.
_NOT_TELEMETRY = ("no outcome", "permission revoked")


def observe(
    session: Session,
    now: datetime,
    policy: ObservationPolicy,
    specs: Mapping[int, str],
    cohort_of: Callable[[Task], str],
    outages: frozenset[int] = frozenset(),
    family: str | None = None,
) -> list[Window]:
    """Complete periods only: the current one is still filling.

    specs gives the digest of each version of the task definition. outages lists the periods in
    which an upstream system was known to be down. family keeps to one kind of task.
    """
    grouped: dict[tuple[str, int], list[Task]] = defaultdict(list)
    current = _period(now, policy)
    for task in session.all(Task):
        if family not in (None, task.task_family):
            continue
        period = _period(task.decision_at, policy)
        if 0 <= period < current:
            grouped[cohort_of(task), period].append(task)

    windows = []
    for (cohort, period), tasks in sorted(grouped.items()):
        matured = misses = incomplete = untrusted = counted = 0
        for task in tasks:
            found = reconstruct(session, task.record_id)
            if "permission revoked" in found.problems:
                continue
            counted += 1
            incomplete += any(problem not in _NOT_TELEMETRY for problem in found.problems)
            untrusted += task.provenance.source not in policy.task_sources
            outcome = found.outcome
            # An early outcome can still change, so it waits until its due time.
            if (
                outcome is not None
                and outcome.provenance.source in policy.outcome_sources
                and task.outcome_due_at <= now
            ):
                matured += 1
                misses += not outcome.success
        versions = {task.spec_version for task in tasks}
        unknown = versions - specs.keys()
        if unknown:
            raise ContractError("unknown_spec_version", f"{sorted(unknown)}")
        if not counted:
            continue
        windows.append(
            Window(
                cohort=cohort,
                period=period,
                tasks=counted,
                matured=matured,
                misses=misses,
                # A period with several versions reports the oldest, which detect then sets aside.
                task_spec_digest=specs[min(versions)],
                incomplete=incomplete / counted,
                untrusted=untrusted / counted,
                upstream_outage=period in outages,
            )
        )
    return windows


def _period(moment: datetime, policy: ObservationPolicy) -> int:
    return int((moment - policy.origin).total_seconds() // policy.period_seconds)
