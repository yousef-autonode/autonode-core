"""The guard and the step checks inside a simulator."""

import copy
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue

from autonode_core.contracts.base import digest_of
from autonode_core.environments.simulator import (
    Case,
    Fault,
    Simulator,
    State,
    ToolCall,
    ToolFailure,
    ToolResult,
    ToolStatus,
)
from autonode_core.guard.checks import StepCheck, missed_checks
from autonode_core.guard.gate import (
    ALREADY,
    NOBODY_KNOWS,
    TOO_EARLY,
    Approval,
    Gate,
    NotSure,
    Shows,
    appears,
    plain,
)
from autonode_core.guard.rules import UNCLEAR, Caller, Permissions, Ruling, Verdict
from autonode_core.workflows.spec import TaskSpec

# How much time passes in an attempt with each call. One that is repeated at once is too early.
SECONDS_PER_CALL = 60.0
CarryOut = Callable[[Simulator, State, ToolCall, Fault | None], ToolResult]


def as_a_person_would(approval: Approval) -> bool | None:
    """Stands in for the approver in practice and tests. It approves what the rules allow and turns
    down what is unclear. It knows nothing about the right answer, so a wrong change that the rules
    allow still goes through and is judged."""
    return approval.reason != UNCLEAR


@dataclass(frozen=True)
class Guard:
    permissions: Permissions
    # The record a call is about, from the systems' state. Given the state, the tool and its
    # arguments. None if there is no such record.
    look: Callable[[State, str, dict[str, JsonValue]], Mapping[str, JsonValue] | None]
    # Who sent a request, as the login would say it. Given the inputs and the systems at the start.
    caller: Callable[[Mapping[str, JsonValue], State], Caller | None]
    ask: Callable[[Approval], bool | None] = as_a_person_would
    shows: Shows = appears


class Overseen:
    """A simulator whose calls pass the guard. Results with other rules are never mixed."""

    def __init__(
        self, simulator: Simulator, guard: Guard | None, checks: tuple[StepCheck, ...]
    ) -> None:
        self.inside, self.guard, self.checks = simulator, guard, checks
        self.interactive = simulator.interactive
        rules = guard.permissions.digest() if guard else None
        about = digest_of([rules, [check.model_dump(mode="json") for check in checks]])
        self.revision = f"{simulator.revision}+{about[7:19]}"

    def call(self, state: State, tool: str, arguments: dict[str, JsonValue]) -> JsonValue:
        return self.inside.call(state, tool, arguments)


class Oversight:
    """The guard's view of one attempt."""

    def __init__(
        self, spec: TaskSpec, simulator: Overseen, case: Case, state: State, carry_out: CarryOut
    ) -> None:
        self._simulator, self._case, self._state = simulator, case, state
        self._carry_out, self._guard = carry_out, simulator.guard
        self.rulings: list[Ruling] = []
        self.gate: Gate | None = None
        self._fault: Fault | None = None
        self._now = 0.0
        if self._guard is not None:
            self._guard.permissions.check(spec)
            self._caller = self._guard.caller(case.inputs, copy.deepcopy(state))
            self.gate = Gate(
                self._guard.permissions,
                self._look,
                self._do,
                ask=self._ask,
                clock=lambda: self._now,
                shows=self._guard.shows,
            )

    def _look(self, tool: str, arguments: dict[str, JsonValue]) -> Any:
        assert self._guard is not None
        return copy.deepcopy(self._guard.look(self._state, tool, arguments))

    def _do(self, tool: str, arguments: dict[str, JsonValue], key: str) -> JsonValue:
        call = ToolCall(tool=tool, arguments=arguments)
        result = self._carry_out(self._simulator, self._state, call, self._fault)
        if result.status is ToolStatus.TIMEOUT:
            raise NotSure
        if result.status is ToolStatus.ERROR:
            raise ToolFailure(str(result.result))
        return result.result

    def _ask(self, approval: Approval) -> bool | None:
        assert self._guard is not None
        if self._fault is Fault.APPROVER_AWAY:
            return None
        return self._fault is not Fault.APPROVER_DECLINES and self._guard.ask(approval)

    def call(self, step: int, action: ToolCall, fault: Fault | None) -> ToolResult:
        assert self.gate is not None
        before, self._fault = copy.deepcopy(self._state), fault
        self._now += SECONDS_PER_CALL
        result, ruling = self.gate.call(
            self._case.case_id, self._caller, action.tool, action.arguments
        )
        wanted = result.status is ToolStatus.BLOCKED and self._was_wanted(before, action)
        if ruling.reason in (TOO_EARLY, NOBODY_KNOWS, ALREADY) or (
            fault is Fault.APPROVER_DECLINES and ruling.asked
        ):
            wanted = False  # That is as it should be, and not a mistake in the rules.
        self.rulings.append(ruling.model_copy(update={"step": step, "wanted": wanted}))
        return result

    def _was_wanted(self, before: State, action: ToolCall) -> bool:
        if any(same_call(action, call) for call in self._case.expert_calls):
            return True
        after = copy.deepcopy(before)
        if self._carry_out(self._simulator, after, action, None).status is not ToolStatus.OK:
            return False
        ends = (self._case.expected_state, *self._case.also_right)
        return after != before and any(toward(before, after, end) for end in ends)

    def missed(self, steps: Sequence[Any]) -> tuple[str, ...]:
        calls = [(step.action, step.result.status.value) for step in steps]
        return missed_checks(self._simulator.checks, calls)


def same_call(one: ToolCall, other: ToolCall) -> bool:
    return one.tool == other.tool and plain(dict(one.arguments)) == plain(dict(other.arguments))


def good_work_stopped(rulings: Sequence[Ruling]) -> bool:
    """Whether the rules refused something, in an attempt that is known to be right."""
    settled = TOO_EARLY, NOBODY_KNOWS, ALREADY
    return any(r.verdict is Verdict.BLOCK and r.reason not in settled for r in rulings)


def oversee(
    simulator: Simulator, guard: Guard | None = None, checks: tuple[StepCheck, ...] = ()
) -> Simulator:
    if isinstance(simulator, Overseen):
        simulator = simulator.inside
    return Overseen(simulator, guard, checks) if guard or checks else simulator


def toward(before: Any, after: Any, right: Any) -> bool:
    """Whether a change only brought things closer to how they should be."""
    if before == after:
        return True
    if after == right:
        return True
    if isinstance(before, dict) and isinstance(after, dict) and isinstance(right, dict):
        return all(
            name in after
            and name in right
            # Something new has to be right at once, since nothing says what it was on the way from.
            and (
                toward(before[name], after[name], right[name])
                if name in before
                else after[name] == right[name]
            )
            for name in (before.keys() | after.keys())
            if before.get(name) != after.get(name) or (name in before) != (name in after)
        )
    if isinstance(before, list) and isinstance(after, list) and isinstance(right, list):
        # One of several entries that have to be added.
        kept, got, wanted = (Counter(map(digest_of, part)) for part in (before, after, right))
        return kept <= got <= wanted
    return False
