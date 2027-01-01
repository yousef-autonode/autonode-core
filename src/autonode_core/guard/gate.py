"""Carries out the calls that are allowed, each at most once. The same gate runs in the simulator
and in front of a customer's systems, so a model meets the same answers in both."""

import json
import sqlite3
import threading
import time
import unicodedata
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


# Whether this very change shows in the record. Given the tool, its arguments without those that
# only name the record, and the record before the call and now.
Shows = Callable[[str, Arguments, JsonValue, JsonValue], bool]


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
    arguments: Arguments
    state: State
    # The record as it was before and after.
    before: JsonValue = None
    after: JsonValue = None
    result: JsonValue = None
    at: float
    # The person who found out what happened, if nobody knew.
    settled_by: str | None = None


class Approval(Contract):
    """One exact call that waits for a person: this request, tool, arguments, caller and version of
    the rules, with the record as the person saw it. An answer is good for that one call, and for
    nothing else."""

    key: str
    request_id: Identifier
    tool: str
    arguments: Arguments
    caller: Caller
    reason: str
    # What the system held about it when the person was asked.
    record: JsonValue = None
    # What was already done for the same request.
    done_before: tuple[str, ...] = ()
    asked_at: float
    approved: bool | None = None
    decided_by: str | None = None
    decided_at: float | None = None
    # It was carried out, or may have been.
    used: bool = False


class Memory(Protocol):
    def change(self, key: str) -> Remembered | None: ...
    def remember(self, change: Remembered) -> None: ...
    def changes(self) -> list[Remembered]: ...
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

    def changes(self) -> list[Remembered]:
        return list(self._changes.values())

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

    def changes(self) -> list[Remembered]:
        rows = self._rows("SELECT body FROM changes ORDER BY rowid")
        return [Remembered.model_validate_json(row[0]) for row in rows]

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


def appears(tool: str, arguments: Arguments, before: JsonValue, now: JsonValue) -> bool:
    """Whether everything that the call was to write is new in the record. A change of something
    else proves nothing. A call that writes nothing of its own, such as one that only names a
    bill, needs a check of its own."""
    had, has = (Counter(_places(record)) for record in (before, now))
    new = list((has - had).elements())
    wanted = [plain(value) for value in arguments.values()]
    return bool(wanted) and all(any(value in place for place in new) for value in wanted)


def _places(record: JsonValue, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Every value in the record, with the names that lead to it."""
    if isinstance(record, dict):
        return [p for name, value in record.items() for p in _places(value, (*path, plain(name)))]
    if isinstance(record, list):
        return [place for value in record for place in _places(value, path)]
    return [(*path, plain(record))]


def plain(value: JsonValue) -> str:
    """Equal for two ways to write the same: 100 and 100.0, or other capitals and spaces."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str):
        value = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if isinstance(value, dict):
        return digest_of({name: plain(one) for name, one in value.items()})
    if isinstance(value, list):
        return digest_of([plain(one) for one in value])
    return json.dumps(value, ensure_ascii=False)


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
        shows: Shows = appears,
    ) -> None:
        """ask may answer for a person at once. Only the simulator should use it."""
        self._shows = shows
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
        about = [plain(arguments.get(name)) for name in rule.record] if rule else []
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
        key = digest_of([request_id, tool, _meaning(rule, arguments)])
        found = self._look(tool, arguments)
        record: JsonValue = None if found is None else dict(found)
        earlier = self.memory.change(key)
        if earlier is not None and earlier.state is not State.FAILED and caller is not None:
            answer = self._again(rule, earlier, record)
            if answer is not None:
                return answer
        ruling = self.permissions.decide(caller, tool, arguments, found)
        if ruling.verdict is Verdict.BLOCK or caller is None:
            return _blocked(ruling), ruling
        approval = None
        if ruling.verdict is Verdict.ASK:
            approval = self._answer(request_id, caller, ruling, arguments, record)
            ruling = ruling.model_copy(update={"asked": True})
            if approval.approved is None:
                return ToolResult(status=ToolStatus.WAITING, result=WAITING), ruling
            if not approval.approved:
                ruling = ruling.model_copy(update={"verdict": Verdict.BLOCK, "reason": DECLINED})
                return _blocked(ruling), ruling
            ruling = ruling.model_copy(update={"verdict": Verdict.ALLOW})
        change = Remembered(
            key=key,
            request_id=request_id,
            tool=tool,
            arguments=arguments,
            state=State.STARTED,
            before=record,
            at=self._clock(),
        )
        # Written down first. If the guard stops halfway, the next one knows that it is not sure.
        self.memory.remember(change)
        if approval is not None:
            # Used up before the call, so that no crash leaves it good for a second one.
            self.memory.keep(approval.model_copy(update={"used": True}))
        try:
            result, state = self._carry_out(tool, arguments, key)
        except Exception:
            self.memory.remember(change.model_copy(update={"state": State.UNKNOWN}))
            raise
        if state is State.FAILED and approval is not None:
            self.memory.keep(approval)  # Nothing was done, so it still holds.
        after: JsonValue = None
        if state is State.DONE and (left := self._look(tool, arguments)) is not None:
            after = dict(left)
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
        self, rule: ToolRule, earlier: Remembered, now: JsonValue
    ) -> tuple[ToolResult, Ruling] | None:
        """What to say to a call that was made before for this request. None if it may be made."""
        if earlier.state is State.DONE:
            if rule.effect is Effect.REVERSIBLE and digest_of(now) != digest_of(earlier.after):
                return None  # Something else happened since, so it would have an effect again.
        elif not self._shows(rule.tool, _written(rule, earlier), earlier.before, now):
            reason = None
            if rule.effect is Effect.IRREVERSIBLE and not self._would_show(rule, earlier, now):
                reason = NOBODY_KNOWS
            elif self._clock() - earlier.at < rule.settle_seconds:
                reason = TOO_EARLY
            if reason is None:
                return None  # It did not go through.
            ruling = Ruling(tool=rule.tool, verdict=Verdict.BLOCK, reason=reason)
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

    def _would_show(self, rule: ToolRule, earlier: Remembered, now: JsonValue) -> bool:
        """Whether a record without the change proves that it was not made. Not if the record
        changed in another way, or if it looked the same after a call that went through."""
        return (
            rule.shown is not False
            and digest_of(now) == digest_of(earlier.before)
            and not any(
                one.state is State.DONE
                and one.tool == rule.tool
                and not one.settled_by
                and digest_of(one.before) == digest_of(one.after)
                for one in self.memory.changes()
            )
        )

    def settle(self, key: str, person: Caller, done: bool) -> Remembered:
        """What a person found out about a call that never answered."""
        found = self.memory.change(key)
        if found is None or found.state not in (State.STARTED, State.UNKNOWN):
            raise ContractError("nothing_unknown", "it is known what happened to this call")
        if not set(person.roles) & set(self.permissions.approvers):
            raise PolicyViolation("not_an_approver", f"{person.person} may not settle this")
        left = self._look(found.tool, found.arguments)
        found = found.model_copy(
            update={
                "state": State.DONE if done else State.FAILED,
                "after": None if left is None else dict(left),
                "settled_by": person.person,
            }
        )
        self.memory.remember(found)
        return found

    def unsettled(self) -> list[Remembered]:
        """Changes of which nobody knows whether they were made."""
        return [c for c in self.memory.changes() if c.state in (State.STARTED, State.UNKNOWN)]

    def _carry_out(self, tool: str, arguments: Arguments, key: str) -> tuple[ToolResult, State]:
        try:
            value = self._do(tool, arguments, key)
        except ToolFailure as failure:
            return ToolResult(status=ToolStatus.ERROR, result=str(failure)), State.FAILED
        except NotSure:
            return ToolResult(status=ToolStatus.TIMEOUT), State.UNKNOWN
        return ToolResult(status=ToolStatus.OK, result=value), State.DONE

    def _answer(
        self,
        request_id: str,
        caller: Caller,
        ruling: Ruling,
        arguments: Arguments,
        record: JsonValue,
    ) -> Approval:
        key = digest_of(
            [request_id, ruling.tool, arguments, caller.model_dump(mode="json"), self._rules]
        )
        found = self.memory.approval(key)
        if found is not None and (
            found.used
            or digest_of(found.record) != digest_of(record)
            or (found.decided_at is not None and self._clock() - found.decided_at > self._valid)
        ):
            found = None  # It was about another moment.
        if found is None:
            found = Approval(
                key=key,
                request_id=request_id,
                tool=ruling.tool,
                arguments=arguments,
                caller=caller,
                reason=ruling.reason,
                record=record,
                done_before=tuple(
                    f"{one.tool} {json.dumps(one.arguments, ensure_ascii=False)}: {one.state}"
                    for one in self.memory.changes()
                    if one.request_id == request_id and one.state is not State.FAILED
                ),
                asked_at=self._clock(),
            )
            self.memory.keep(found)
        if found.approved is None and (said := self._ask(found)) is not None:
            found = found.model_copy(update={"approved": said, "decided_at": self._clock()})
            self.memory.keep(found)
        return found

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
        left = self._look(found.tool, found.arguments)
        now: JsonValue = None if left is None else dict(left)
        if digest_of(found.record) != digest_of(now):
            self.memory.keep(found.model_copy(update={"record": now}))
            raise ContractError("changed_since", "the record changed, so look at it again")
        found = found.model_copy(
            update={
                "approved": approve,
                "decided_by": person.person,
                "decided_at": self._clock(),
            }
        )
        self.memory.keep(found)
        return found


def _meaning(rule: ToolRule, arguments: Arguments) -> list[list[str]]:
    """What makes two calls the same change."""
    if rule.effect is Effect.IRREVERSIBLE:
        return [[name, plain(arguments.get(name))] for name in sorted(rule.same)]
    return [[name, digest_of(_number(value))] for name, value in sorted(arguments.items())]


def _written(rule: ToolRule, change: Remembered) -> Arguments:
    return {name: v for name, v in change.arguments.items() if name not in rule.record}


def _number(value: JsonValue) -> JsonValue:
    return int(value) if isinstance(value, float) and value.is_integer() else value


DECLINED = "a person said no"
WAITING = "a person has to approve this first"
ALREADY = "this was already done for this request"
NOBODY_KNOWS = "nobody knows whether this was done, so a person has to find out"
TOO_EARLY = "it is not known yet whether this was done, so try again later"


def _blocked(ruling: Ruling) -> ToolResult:
    return ToolResult(status=ToolStatus.BLOCKED, result=ruling.reason)
