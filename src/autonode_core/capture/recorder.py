"""Records an attempt without ever holding it up.

record() only adds to a bounded queue in memory. Writing happens in flush(), which the caller runs
outside the live path. If the queue fills during an outage, events are dropped and counted, and
the gap this leaves keeps the attempt out of training.
"""

from collections import deque
from dataclasses import dataclass

from pydantic import JsonValue

from autonode_core.contracts.base import utc_now
from autonode_core.contracts.records import Event, EventKind, Provenance
from autonode_core.errors import AutoNodeError
from autonode_core.store.ledger import Session


@dataclass
class CaptureStats:
    recorded: int = 0
    stored: int = 0
    duplicates: int = 0
    dropped: int = 0
    refused: int = 0
    write_failures: int = 0


class Recorder:
    def __init__(
        self,
        session: Session,
        task_id: str,
        attempt_id: str,
        provenance: Provenance,
        capacity: int = 1000,
    ) -> None:
        self._session = session
        self._task_id = task_id
        self._attempt_id = attempt_id
        self._provenance = provenance
        self._capacity = capacity
        self._queue: deque[Event] = deque()
        self._sequence = 0
        self._last_call: str | None = None
        self.stats = CaptureStats()

    @property
    def pending(self) -> int:
        return len(self._queue)

    def record(self, kind: EventKind, payload: dict[str, JsonValue]) -> None:
        self.stats.recorded += 1
        # The number is used up even if the event is dropped, so the gap stays visible.
        sequence, self._sequence = self._sequence, self._sequence + 1
        if len(self._queue) >= self._capacity:
            self.stats.dropped += 1
            return
        try:
            event = Event(
                scope_id=self._session.policy.scope_id,
                provenance=self._provenance,
                task_id=self._task_id,
                attempt_id=self._attempt_id,
                sequence=sequence,
                kind=kind,
                occurred_at=utc_now(),
                parent_event_id=self._last_call if kind is EventKind.TOOL_RESULT else None,
                payload=payload,
                complete=True,
            )
        except ValueError:
            self.stats.refused += 1
            return
        if kind is EventKind.TOOL_CALL:
            self._last_call = event.record_id
        self._queue.append(event)

    def end(self, status: str) -> None:
        self.record(EventKind.ATTEMPT_END, {"status": status, "event_count": self._sequence})

    def flush(self) -> bool:
        """Write what is queued. Returns False if the store is unavailable; call again later."""
        while self._queue:
            try:
                stored = self._session.append(self._queue[0])
            except AutoNodeError:
                # Policy and contract refusals are final: retrying cannot help.
                self.stats.refused += 1
            except Exception:
                self.stats.write_failures += 1
                return False
            else:
                self.stats.stored += not stored.duplicate
                self.stats.duplicates += stored.duplicate
            self._queue.popleft()
        return True
