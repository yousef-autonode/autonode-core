"""Records what an agent does, from inside the application that runs it.

A task is one request, however often it is tried. Each try is an attempt with its own numbered
events. A subagent, or a conversation whose history was edited, is a new attempt linked to the
event that started it. Every recorded value passes the access policy first.
"""

import hashlib
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import TypeVar
from uuid import uuid4

from pydantic import JsonValue

from autonode_core.capture.collector import Collector
from autonode_core.contracts.base import digest_of, utc_now
from autonode_core.contracts.records import Event, EventKind, Fields, Provenance, Record, Task
from autonode_core.policy.access import AccessPolicy, Use
from autonode_core.policy.secrets import scrub
from autonode_core.workflows.spec import TaskSpec

T = TypeVar("T")

# How the model gateway learns what a request belongs to.
TASK, ATTEMPT, SEQUENCE = "X-AutoNode-Task", "X-AutoNode-Attempt", "X-AutoNode-Sequence"
# Which version of which agent made the request.
HARNESS = "X-AutoNode-Harness"


def event_id(attempt_id: str, sequence: int) -> str:
    """The same everywhere, so two processes can refer to each other's events."""
    return f"{attempt_id}.{sequence}"


def task_id(scope_id: str, family: str, source_ref: str) -> str:
    return "task-" + digest_of([scope_id, family, source_ref]).removeprefix("sha256:")[:32]


class Capture:
    """Shared by the observer and the gateway: filters a record's fields and hands it over."""

    def __init__(self, collector: Collector, policy: AccessPolicy, provenance: Provenance) -> None:
        self.collector, self.policy, self.provenance = collector, policy, provenance

    def permitted(self, prefix: str, fields: Fields) -> Fields:
        """Only what may be collected and stored, without credentials. Both are counted."""
        kept: Fields = {}
        for name, value in fields.items():
            path = f"{prefix}.{name}"
            if all(self.policy.allows(path, use) for use in (Use.COLLECT, Use.STORE)):
                kept[name], found = scrub(value)
                if found:
                    self.collector.count("credentials_removed", found)
            else:
                self.collector.count(f"withheld:{path}")
        return kept

    def event(
        self,
        task: str,
        attempt: str,
        sequence: int,
        kind: EventKind,
        payload: Fields,
        parent: str | None = None,
        complete: bool = True,
    ) -> None:
        def make() -> Record:
            return Event(
                record_id=event_id(attempt, sequence),
                scope_id=self.policy.scope_id,
                provenance=self.provenance,
                task_id=task,
                attempt_id=attempt,
                sequence=sequence,
                kind=kind,
                occurred_at=utc_now(),
                parent_event_id=parent,
                payload=self.permitted(f"event.{kind}", payload),
                complete=complete,
            )

        self.hand_over(make)

    def hand_over(self, make: Callable[[], Record]) -> None:
        """A value we cannot record must never break the live task. The gap shows it is missing."""
        started = time.perf_counter()
        try:
            self.collector.offer(make())
        except Exception:
            self.collector.count("unrecordable")
        self.collector.count("capture_microseconds", int((time.perf_counter() - started) * 1e6))


class Observer:
    def __init__(self, capture: Capture, harness: str | None = None) -> None:
        """harness names the agent and its version. Core trains a model for an agent only if it can
        run that very version."""
        self._capture, self._harness = capture, harness

    def task(
        self,
        spec: TaskSpec,
        source_ref: str,
        inputs: dict[str, JsonValue],
        decision_at: datetime,
        due_at: datetime,
    ) -> "ObservedTask":
        """source_ref and decision_at come from the source system, so a retry is the same task."""
        name = task_id(spec.scope_id, spec.task_family, source_ref)

        def make() -> Record:
            return Task(
                record_id=name,
                scope_id=spec.scope_id,
                provenance=self._capture.provenance,
                task_family=spec.task_family,
                spec_version=spec.version,
                source_ref=source_ref,
                inputs=self._capture.permitted("input", inputs),
                decision_at=decision_at,
                outcome_due_at=due_at,
            )

        self._capture.hand_over(make)
        return ObservedTask(self._capture, name, self._harness)


class ObservedTask:
    def __init__(self, capture: Capture, task_id: str, harness: str | None = None) -> None:
        self._capture, self.task_id, self._harness = capture, task_id, harness

    def attempt(self) -> "Attempt":
        return Attempt(self._capture, self.task_id, harness=self._harness)


class Attempt:
    """Safe to share between threads, for agents that call several tools at once."""

    def __init__(
        self,
        capture: Capture,
        task_id: str,
        parent: str | None = None,
        harness: str | None = None,
    ) -> None:
        self._capture, self._task_id, self._harness = capture, task_id, harness
        self.attempt_id = uuid4().hex
        self._next = 0
        self._ended = False
        self._lock = threading.Lock()
        if parent is not None:
            started: Fields = {"to": self.attempt_id, "why": "started"}
            self._event(self._reserve(), EventKind.HANDOFF, started, parent)

    def _reserve(self, count: int = 1) -> int:
        with self._lock:
            first, self._next = self._next, self._next + count
        return first

    def _event(
        self, sequence: int, kind: EventKind, payload: Fields, parent: str | None = None
    ) -> None:
        self._capture.event(self._task_id, self.attempt_id, sequence, kind, payload, parent)

    def model_headers(self) -> dict[str, str]:
        """Send these with one model request. The gateway records it under the numbers reserved.

        traceparent lets other OpenTelemetry tools show the request in the same trace.
        """
        first = self._reserve(2)
        trace = hashlib.sha256(self._task_id.encode()).hexdigest()[:32]
        span = hashlib.sha256(event_id(self.attempt_id, first).encode()).hexdigest()[:16]
        return {
            TASK: self._task_id,
            ATTEMPT: self.attempt_id,
            SEQUENCE: str(first),
            **({HARNESS: self._harness} if self._harness else {}),
            "traceparent": f"00-{trace}-{span}-01",
        }

    def tool(self, name: str, arguments: dict[str, JsonValue], call: Callable[[], T]) -> T:
        """Run a tool and record what went in and what came out, also when it fails."""
        started = self._reserve()
        self._event(started, EventKind.TOOL_CALL, {"tool_name": name, "tool_args": arguments})
        asked = event_id(self.attempt_id, started)

        def answered(status: str, result: object) -> None:
            payload: Fields = {"status": status, "result": result}  # type: ignore[dict-item]
            self._event(self._reserve(), EventKind.TOOL_RESULT, payload, asked)

        try:
            result = call()
        except TimeoutError:
            # The tool may have done its work all the same.
            answered("timeout", None)
            raise
        except BaseException as error:
            answered("error", str(error))
            raise
        answered("ok", result)
        return result

    def subagent(self) -> "Attempt":
        return self._branch("subagent")

    def edited_context(self) -> "Attempt":
        """Carry on in the attempt this returns, because the model no longer sees all of this one.

        This one ends here.
        """
        child = self._branch("edited_context")
        self.end("continued")
        return child

    def _branch(self, why: str) -> "Attempt":
        sequence = self._reserve()
        parent = event_id(self.attempt_id, sequence)
        child = Attempt(self._capture, self._task_id, parent, self._harness)
        self._event(sequence, EventKind.HANDOFF, {"to": child.attempt_id, "why": why})
        return child

    def end(self, status: str) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
        count = self._reserve()
        self._event(count, EventKind.ATTEMPT_END, {"status": status, "event_count": count})
