"""Rebuilds an attempt from stored events and says whether it can be trusted for training."""

from collections import defaultdict
from dataclasses import dataclass

from autonode_core.contracts.records import Event, EventKind, Outcome, Revocation, Task
from autonode_core.errors import ContractError
from autonode_core.store.ledger import Session


@dataclass(frozen=True)
class Trajectory:
    task: Task
    attempts: dict[str, tuple[Event, ...]]
    outcome: Outcome | None
    # Empty when the record is complete. Any entry keeps the task out of training.
    problems: tuple[str, ...]

    @property
    def trainable(self) -> bool:
        return not self.problems

    @property
    def tries(self) -> dict[str, tuple[Event, ...]]:
        """The attempts at the whole task, without those that a subagent or an edited context
        started inside another attempt."""
        return {name: e for name, e in self.attempts.items() if e[0].parent_event_id is None}

    def whole(self, attempt: str) -> tuple[Event, ...]:
        """One attempt with everything it handed over, in the places where it did."""
        found: list[Event] = []
        for event in self.attempts[attempt]:
            found.append(event)
            to = event.payload.get("to")
            # An attempt that starts with a handoff names itself there.
            if event.kind is EventKind.HANDOFF and to != attempt and to in self.attempts:
                found += self.whole(str(to))
        return tuple(found)

    @property
    def latest(self) -> str:
        """The last attempt at the whole task."""
        tries = self.tries
        return max(tries, key=lambda name: tries[name][-1].occurred_at)


def reconstruct(session: Session, task_id: str, *, cutoff: int | None = None) -> Trajectory:
    task = session.get(task_id)
    if not isinstance(task, Task):
        raise ContractError("not_a_task", task_id)
    grouped: dict[str, list[Event]] = defaultdict(list)
    for event in session.events(task_id):
        grouped[event.attempt_id].append(event)
    attempts = {
        name: tuple(sorted(events, key=lambda e: e.sequence)) for name, events in grouped.items()
    }
    outcome = session.outcome(task_id, cutoff=cutoff)

    problems = [f"{name}: {p}" for name, events in attempts.items() for p in _problems(events)]
    problems += _missing_attempts(attempts)
    if not attempts:
        problems.append("no attempts recorded")
    if outcome is None:
        problems.append("no outcome")
    if session.all(Revocation, task_id):
        problems.append("permission revoked")
    return Trajectory(task, attempts, outcome, tuple(problems))


def _problems(events: tuple[Event, ...]) -> list[str]:
    problems = []
    if [e.sequence for e in events] != list(range(len(events))):
        problems.append("missing events")
    end = events[-1]
    if end.kind is not EventKind.ATTEMPT_END:
        problems.append("no recorded end")
    elif end.payload.get("event_count") != end.sequence:
        problems.append("event count does not match")
    if any(e.complete is not True for e in events):
        problems.append("contains partial events")
    answered = {e.parent_event_id for e in events if e.kind is EventKind.TOOL_RESULT}
    if any(e.kind is EventKind.TOOL_CALL and e.record_id not in answered for e in events):
        problems.append("a tool call has no result")
    replied = {e.parent_event_id for e in events if e.kind is EventKind.MODEL_RESPONSE}
    if any(e.kind is EventKind.MODEL_REQUEST and e.record_id not in replied for e in events):
        problems.append("a model request has no reply")
    return problems


def _missing_attempts(attempts: dict[str, tuple[Event, ...]]) -> list[str]:
    """Work handed to a subagent is part of the task, so its events must be there too."""
    problems = []
    for name, events in attempts.items():
        for event in events:
            # An attempt that starts with a handoff names itself there.
            if event.kind is EventKind.HANDOFF and event.payload.get("to") not in attempts:
                problems.append(f"{name}: work was handed over without a record of it")
    return problems
