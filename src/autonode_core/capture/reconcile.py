"""Compares what was captured with what the source system says happened."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import Field, JsonValue

from autonode_core.contracts.base import Contract, Identifier, Name, Timestamp, digest_of
from autonode_core.contracts.records import Event, EventKind, Fields, Outcome, Provenance, Task
from autonode_core.policy.access import Use
from autonode_core.policy.secrets import scrub
from autonode_core.store.ledger import Session


class SourceOutcome(Contract):
    """The latest result of one task, as the source system reports it."""

    source_ref: Identifier
    success: bool
    details: Fields = Field(default_factory=dict)
    observed_at: Timestamp


class SourceAction(Contract):
    """One change the source system made, from its own log."""

    source_ref: Identifier
    tool: Name
    arguments: dict[str, JsonValue]


@dataclass
class Coverage:
    in_source: int = 0
    captured: int = 0
    # Work the source knows and we do not, or the reverse.
    not_captured: list[str] = field(default_factory=list)
    unknown_to_source: list[str] = field(default_factory=list)
    # Past their due time without a result.
    overdue: list[str] = field(default_factory=list)
    added: int = 0
    corrected: int = 0
    late: int = 0

    @property
    def share(self) -> float:
        return self.captured / self.in_source if self.in_source else 0.0


def reconcile_outcomes(
    session: Session,
    family: str,
    source: Iterable[SourceOutcome],
    provenance: Provenance,
    now: datetime,
    started_refs: Sequence[str] | None = None,
) -> Coverage:
    """Store new outcomes and corrections, and report what does not match. Safe to repeat.

    started_refs names every task the source began, for those that have no result yet.
    """
    tasks = {t.source_ref: t for t in session.all(Task) if t.task_family == family}
    results = {outcome.source_ref: outcome for outcome in source}
    known = set(results) | set(started_refs or ())
    found = Coverage(
        in_source=len(known),
        captured=len(known & tasks.keys()),
        not_captured=sorted(known - tasks.keys()),
        unknown_to_source=sorted(tasks.keys() - known),
    )
    policy = session.policy
    for ref, task in tasks.items():
        old = session.outcome(task.record_id)
        new = results.get(ref)
        if new is None:
            if old is None and task.outcome_due_at < now:
                found.overdue.append(ref)
            continue
        details = {
            name: scrub(value)[0]
            for name, value in new.details.items()
            if all(policy.allows(f"outcome.{name}", use) for use in (Use.COLLECT, Use.STORE))
        }
        if old is not None and (old.success, old.details) == (new.success, details):
            continue
        outcome = Outcome(
            scope_id=policy.scope_id,
            provenance=provenance,
            task_id=task.record_id,
            success=new.success,
            details=details,
            observed_at=new.observed_at,
            revision=old.revision + 1 if old else 1,
            supersedes=old.record_id if old else None,
        )
        session.append(outcome)
        found.added += old is None
        found.corrected += old is not None
        found.late += outcome.is_late(task)
    return found


@dataclass(frozen=True)
class ReceiptCheck:
    matched: int
    # The source did something that no recorded call explains.
    unrecorded: list[tuple[str, str]]
    # We recorded a success that the source knows nothing about.
    unconfirmed: list[tuple[str, str]]
    # Calls that timed out, and of those the ones that took effect all the same.
    timeouts: int
    took_effect: int


def check_actions(
    session: Session, family: str, source: Iterable[SourceAction], changing_tools: frozenset[str]
) -> ReceiptCheck:
    """Match recorded calls of tools that change something with the source's own log."""
    logged: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    for action in source:
        if action.tool in changing_tools:
            logged[action.source_ref][action.tool, digest_of(action.arguments)] += 1
    matched = timeouts = took_effect = 0
    unconfirmed = []
    for task in session.all(Task):
        if task.task_family != family:
            continue
        left = logged[task.source_ref]
        certain, uncertain = _calls(session.events(task.record_id), changing_tools)
        for key in certain:
            if left[key]:
                left[key] -= 1
                matched += 1
            else:
                unconfirmed.append((task.source_ref, key[0]))
        for key in uncertain:
            timeouts += 1
            if left[key]:
                left[key] -= 1
                took_effect += 1
    unrecorded = [
        (ref, tool) for ref, left in logged.items() for tool, _ in sorted(left.elements())
    ]
    return ReceiptCheck(matched, unrecorded, unconfirmed, timeouts, took_effect)


def _calls(
    events: list[Event], changing_tools: frozenset[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Calls that succeeded, and calls with an unknown effect."""
    status = {
        e.parent_event_id: e.payload.get("status")
        for e in events
        if e.kind is EventKind.TOOL_RESULT
    }
    certain, uncertain = [], []
    for event in events:
        name = event.payload.get("tool_name")
        if event.kind is not EventKind.TOOL_CALL or name not in changing_tools:
            continue
        key = (str(name), digest_of(event.payload.get("tool_args")))
        match status.get(event.record_id):
            case "ok":
                certain.append(key)
            case "timeout" | None:
                uncertain.append(key)
    return certain, uncertain
