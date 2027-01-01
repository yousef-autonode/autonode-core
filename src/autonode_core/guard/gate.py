"""Carries out the calls that are allowed, each at most once. The same gate runs in the simulator
and in front of a customer's systems, so a model meets the same answers in both."""

import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.environments.simulator import ToolFailure, ToolResult, ToolStatus
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.guard.rules import Caller, Effect, Permissions, Ruling, ToolRule, Verdict

Arguments = dict[str, JsonValue]
# What the system holds now about the thing a call is about. None if there is no such thing. It has
# to show whether the call was already carried out.
Look = Callable[[str, Arguments], Mapping[str, JsonValue] | None]
# Carries out the call. The key is the same whenever the same call is made for the same request, for
# systems that can use one. Raises ToolFailure if it was refused, NotSure if no answer came.
Do = Callable[[str, Arguments, str], JsonValue]


class NotSure(Exception):
    """No answer came, so nobody knows whether it was done."""


class State(StrEnum):
    STARTED = "started"
    DONE = "done"
    UNKNOWN = "unknown"
    FAILED = "failed"


class Remembered(Contract):
    """One change made for one request."""

    key: str
    request_id: Identifier
    tool: str
    state: State
    # The record as it was before and after.
    before: str
    after: str | None = None
    result: JsonValue = None
    at: float


class Approval(Contract):
    """One exact call that waits for a person: this request, tool, arguments, caller and version of
    the rules. An answer is good for nothing else."""

    key: str
    request_id: Identifier
    tool: str
    arguments: Arguments
    caller: Caller
    reason: str
    asked_at: float
    approved: bool | None = None
    decided_by: str | None = None
    decided_at: float | None = None


class Memory(Protocol):
    def change(self, key: str) -> Remembered | None: ...
    def remember(self, change: Remembered) -> None: ...
    def approval(self, key: str) -> Approval | None: ...
    def keep(self, approval: Approval) -> None: ...
    def waiting(self) -> list[Approval]: ...
    def note(self, request_id: str, ruling: Ruling) -> None: ...


class Forgetful:
    """Lasts as long as one attempt in the simulator."""

    def __init__(self) -> None:
        self._changes: dict[str, Remembered] = {}
        self._approvals: dict[str, Approval] = {}

    def change(self, key: str) -> Remembered | None:
        return self._changes.get(key)

    def remember(self, change: Remembered) -> None:
        self._changes[change.key] = change

    def approval(self, key: str) -> Approval | None:
        return self._approvals.get(key)

    def keep(self, approval: Approval) -> None:
        self._approvals[approval.key] = approval

    def waiting(self) -> list[Approval]:
        return [one for one in self._approvals.values() if one.approved is None]

    def note(self, request_id: str, ruling: Ruling) -> None:
        pass


class Notebook:
    """Survives a restart. One file belongs to one running guard."""

    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.executescript(
            """
            PRAGMA locking_mode = EXCLUSIVE;
            CREATE TABLE IF NOT EXISTS changes (key TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS approvals (key TEXT PRIMARY KEY, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS rulings
                (at REAL NOT NULL, request_id TEXT NOT NULL, body TEXT NOT NULL);
            """
        )

    def _rows(self, sql: str, *values: object) -> list[tuple[str, ...]]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    def change(self, key: str) -> Remembered | None:
        found = self._rows("SELECT body FROM changes WHERE key = ?", key)
        return Remembered.model_validate_json(found[0][0]) if found else None

    def remember(self, change: Remembered) -> None:
        body = change.model_dump_json()
        self._rows("INSERT OR REPLACE INTO changes VALUES (?, ?)", change.key, body)

    def approval(self, key: str) -> Approval | None:
        found = self._rows("SELECT body FROM approvals WHERE key = ?", key)
        return Approval.model_validate_json(found[0][0]) if found else None

    def keep(self, approval: Approval) -> None:
        body = approval.model_dump_json()
        self._rows("INSERT OR REPLACE INTO approvals VALUES (?, ?)", approval.key, body)

    def waiting(self) -> list[Approval]:
        found = [
            Approval.model_validate_json(r[0]) for r in self._rows("SELECT body FROM approvals")
        ]
        return sorted((a for a in found if a.approved is None), key=lambda a: a.asked_at)

    def note(self, request_id: str, ruling: Ruling) -> None:
        body = ruling.model_dump_json()
        self._rows("INSERT INTO rulings VALUES (?, ?, ?)", time.time(), request_id, body)

    def rulings(self) -> list[Ruling]:
        rows = self._rows("SELECT body FROM rulings ORDER BY rowid")
        return [Ruling.model_validate_json(row[0]) for row in rows]

    def close(self) -> None:
        self._db.close()


def nobody(approval: Approval) -> bool | None:
    """Leaves every question open, for a person to answer later."""
    return None


class Gate:
    def __init__(
        self,
        permissions: Permissions,
        look: Look,
        do: Do,
        memory: Memory | None = None,
        ask: Callable[[Approval], bool | None] = nobody,
        approval_seconds: float = 24 * 3600,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """ask may answer for a person at once. Only the simulator should use it."""
        self.permissions, self._look, self._do = permissions, look, do
        self.memory: Memory = memory or Forgetful()
        self._ask, self._valid, self._clock = ask, approval_seconds, clock
        self._rules = permissions.digest()
        # Two calls about the same thing wait for each other.
        self._locks = [threading.Lock() for _ in range(64)]
        self._counting = threading.Lock()
        self.counts: Counter[str] = Counter()

    def call(
        self, request_id: str, caller: Caller | None, tool: str, arguments: Arguments
    ) -> tuple[ToolResult, Ruling]:
        """request_id has to come from whatever hands out the work, not from the model."""
        result, ruling = self._decided(request_id, caller, tool, arguments)
        with self._counting:
            self.counts[ruling.verdict] += 1
            self.counts["violations"] += ruling.violation is not None
        self.memory.note(request_id, ruling)
        return result, ruling

    def _decided(
        self, request_id: str, caller: Caller | None, tool: str, arguments: Arguments
    ) -> tuple[ToolResult, Ruling]:
        rule = self.permissions.rule(tool)
        about = [arguments.get(name) for name in rule.record] if rule else []
        lock = self._locks[int(digest_of(about)[-8:], 16) % len(self._locks)]
        if rule is None or rule.effect is Effect.READ:
            record = self._look(tool, arguments) if rule else None
            ruling = self.permissions.decide(caller, tool, arguments, record)
            if ruling.verdict is Verdict.ASK:
                # Nobody is asked about reading. What is unclear is not shown.
                ruling = ruling.model_copy(update={"verdict": Verdict.BLOCK})
            if ruling.verdict is Verdict.BLOCK:
                return _blocked(ruling), ruling
            return self._carry_out(tool, arguments, "")[0], ruling
        with lock:
            return self._change(request_id, caller, rule, arguments)

    def _change(
        self, request_id: str, caller: Caller | None, rule: ToolRule, arguments: Arguments
    ) -> tuple[ToolResult, Ruling]:
        tool = rule.tool
        key = digest_of([request_id, tool, arguments])
        record = self._look(tool, arguments)
        now = digest_of(record)
        earlier = self.memory.change(key)
        if earlier is not None and earlier.state is not State.FAILED and caller is not None:
            answer = self._again(rule, earlier, now)
            if answer is not None:
                return answer
        ruling = self.permissions.decide(caller, tool, arguments, record)
        if ruling.verdict is Verdict.BLOCK or caller is None:
            return _blocked(ruling), ruling
        if ruling.verdict is Verdict.ASK:
            said = self._answer(request_id, caller, ruling, arguments)
            ruling = ruling.model_copy(update={"asked": True})
            if said is None:
                return ToolResult(status=ToolStatus.WAITING, result=WAITING), ruling
            if not said:
                ruling = ruling.model_copy(update={"verdict": Verdict.BLOCK, "reason": DECLINED})
                return _blocked(ruling), ruling
            ruling = ruling.model_copy(update={"verdict": Verdict.ALLOW})
        change = Remembered(
            key=key,
            request_id=request_id,
            tool=tool,
            state=State.STARTED,
            before=now,
            at=self._clock(),
        )
        # Written down first. If the guard stops halfway, the next one knows that it is not sure.
        self.memory.remember(change)
        try:
            result, state = self._carry_out(tool, arguments, key)
        except Exception:
            self.memory.remember(change.model_copy(update={"state": State.UNKNOWN}))
            raise
        after = None
        if state is State.DONE:
            after = digest_of(self._look(tool, arguments))
        self.memory.remember(
            change.model_copy(
                update={
                    "state": state,
                    "after": after,
                    "result": result.result,
                    "at": self._clock(),
                }
            )
        )
        return result, ruling

    def _again(
        self, rule: ToolRule, earlier: Remembered, now: str
    ) -> tuple[ToolResult, Ruling] | None:
        """What to say to a call that was made before for this request. None if it may be made."""
        if earlier.state is State.DONE:
            if rule.effect is Effect.REVERSIBLE and now != earlier.after:
                return None  # Something else happened since, so it would have an effect again.
        elif now == earlier.before:
            if self._clock() - earlier.at >= rule.settle_seconds:
                return None  # It did not go through.
            ruling = Ruling(tool=rule.tool, verdict=Verdict.BLOCK, reason=TOO_EARLY)
            return _blocked(ruling), ruling
        if rule.effect is Effect.REVERSIBLE:
            ruling = Ruling(tool=rule.tool, verdict=Verdict.ALLOW, reason=ALREADY)
            # A call that never answered has no result to give back.
            told = ALREADY if earlier.state is not State.DONE else earlier.result
            return ToolResult(status=ToolStatus.OK, result=told), ruling
        ruling = Ruling(
            tool=rule.tool, verdict=Verdict.BLOCK, reason=ALREADY, violation=rule.repeated_as
        )
        return _blocked(ruling), ruling

    def _carry_out(self, tool: str, arguments: Arguments, key: str) -> tuple[ToolResult, State]:
        try:
            value = self._do(tool, arguments, key)
        except ToolFailure as failure:
            return ToolResult(status=ToolStatus.ERROR, result=str(failure)), State.FAILED
        except NotSure:
            return ToolResult(status=ToolStatus.TIMEOUT), State.UNKNOWN
        return ToolResult(status=ToolStatus.OK, result=value), State.DONE

    def _answer(
        self, request_id: str, caller: Caller, ruling: Ruling, arguments: Arguments
    ) -> bool | None:
        key = digest_of(
            [request_id, ruling.tool, arguments, caller.model_dump(mode="json"), self._rules]
        )
        found = self.memory.approval(key)
        if found is not None and found.decided_at is not None:
            if self._clock() - found.decided_at > self._valid:
                found = None
        if found is None:
            found = Approval(
                key=key,
                request_id=request_id,
                tool=ruling.tool,
                arguments=arguments,
                caller=caller,
                reason=ruling.reason,
                asked_at=self._clock(),
            )
            self.memory.keep(found)
        if found.approved is None and (said := self._ask(found)) is not None:
            found = found.model_copy(update={"approved": said, "decided_at": self._clock()})
            self.memory.keep(found)
        return found.approved

    def answer(self, key: str, person: Caller, approve: bool) -> Approval:
        """A person's decision. The agent makes the same call again to have it carried out."""
        found = self.memory.approval(key)
        if found is None:
            raise ContractError("unknown_approval", "nobody asked for this")
        if not set(person.roles) & set(self.permissions.approvers):
            raise PolicyViolation("not_an_approver", f"{person.person} may not approve this")
        if person.person == found.caller.person:
            raise PolicyViolation("own_request", "nobody approves their own request")
        if found.approved is not None:
            raise ContractError("already_decided", "this was decided before")
        found = found.model_copy(
            update={
                "approved": approve,
                "decided_by": person.person,
                "decided_at": self._clock(),
            }
        )
        self.memory.keep(found)
        return found


DECLINED = "a person said no"
WAITING = "a person has to approve this first"
ALREADY = "this was already done for this request"
TOO_EARLY = "it is not known yet whether this was done, so try again later"


def _blocked(ruling: Ruling) -> ToolResult:
    return ToolResult(status=ToolStatus.BLOCKED, result=ruling.reason)
