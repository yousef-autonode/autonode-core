"""Lets a candidate answer copies of live requests. Nobody sees its answers and no tool runs.

It shows whether the candidate keeps up, breaks or chooses differently. It cannot show whether a
different choice would have been better: that takes a replay or a person, so differences are kept.
"""

import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from autonode_core.contracts.base import Contract
from autonode_core.errors import ContractError
from autonode_core.models.engine import Decoding, Engine, Generation, Message, meaning
from autonode_core.workflows import TaskSpec


class ShadowPolicy(Contract):
    # The least that must be compared before the result means anything.
    minimum_compared: int = Field(ge=20)
    # Requests that found no room, as a share of all. The rest may not be typical.
    maximum_dropped: float = Field(ge=0, lt=1)
    maximum_failed: float = Field(ge=0, lt=1)
    maximum_invalid: float = Field(ge=0, lt=1)
    maximum_latency_ms: float = Field(gt=0)


@dataclass(frozen=True)
class Difference:
    """For replay or a person to judge. Holds customer data, so treat it like the request."""

    messages: list[Message]
    incumbent: Generation
    candidate: Generation


@dataclass
class ShadowReport:
    asked: int = 0
    dropped: int = 0
    failed: int = 0
    # Calls to a tool that does not exist, or with arguments it does not take.
    invalid: int = 0
    same_action: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    differences: list[Difference] = field(default_factory=list)

    @property
    def compared(self) -> int:
        return len(self.latencies_ms)

    def obstacles(self, policy: ShadowPolicy) -> tuple[str, ...]:
        """Why the candidate may not go on to a rollout. Agreement is reported, not required:
        a better model has to differ somewhere."""
        found = []
        if self.compared < policy.minimum_compared:
            found.append(f"only {self.compared} of {policy.minimum_compared} compared")
        if self.dropped > policy.maximum_dropped * self.asked:
            found.append(f"{self.dropped} of {self.asked} requests were left out")
        if self.failed > policy.maximum_failed * (self.failed + self.compared):
            found.append(f"no answer to {self.failed} requests")
        if self.invalid > policy.maximum_invalid * self.compared:
            found.append(f"{self.invalid} of {self.compared} actions were not valid")
        if self.latencies_ms:
            ordered = sorted(self.latencies_ms)
            slow = ordered[min(int(0.95 * len(ordered)), len(ordered) - 1)]
            if slow > policy.maximum_latency_ms:
                found.append(f"replies take {slow:.0f} ms")
        return tuple(found)


class Shadow:
    """Use it in place of the incumbent's engine. The incumbent answers, as before."""

    def __init__(
        self,
        incumbent: Engine,
        candidate: Engine,
        spec: TaskSpec,
        waiting: int = 100,
        workers: int = 4,
        keep_differences: int = 200,
    ) -> None:
        if incumbent is candidate:
            raise ContractError("same_bundle", "there is nothing to compare")
        self._incumbent, self._candidate, self._spec = incumbent, candidate, spec
        self._queue: queue.Queue[Any] = queue.Queue(waiting)
        self._keep = keep_differences
        self._lock = threading.Lock()
        self._closed = False
        self.report = ShadowReport()
        self._workers = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        for worker in self._workers:
            worker.start()

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        reply = self._incumbent.generate(messages, tools, decoding)
        with self._lock:
            if self._closed:
                return reply
            self.report.asked += 1
            try:
                # The caller goes on adding to its own list of messages.
                self._queue.put_nowait((list(messages), tools, decoding, reply))
            except queue.Full:
                self.report.dropped += 1
        return reply

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            messages, tools, decoding, answered = item
            try:
                reply = self._candidate.generate(messages, tools, decoding)
            except Exception:
                with self._lock:
                    self.report.failed += 1
                continue
            same = meaning(reply.calls) == meaning(answered.calls)
            valid = self._valid(reply)
            with self._lock:
                self.report.latencies_ms.append(reply.latency_ms)
                self.report.invalid += not valid
                self.report.same_action += same
                if not same and len(self.report.differences) < self._keep:
                    self.report.differences.append(Difference(messages, answered, reply))

    def _valid(self, reply: Generation) -> bool:
        try:
            for name, arguments in meaning(reply.calls):
                if not isinstance(arguments, dict):
                    return False
                self._spec.check_action(name, arguments)
        except ContractError:
            return False
        return True

    def finish(self) -> ShadowReport:
        """Wait for the copies under way. The incumbent keeps answering through this object."""
        with self._lock:
            self._closed = True
        for _ in self._workers:
            self._queue.put(None)
        for worker in self._workers:
            worker.join()
        return self.report
