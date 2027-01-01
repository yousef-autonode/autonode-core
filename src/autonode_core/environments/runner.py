"""Runs an agent on a case, within limits, and keeps a receipt a grader can check later."""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from pydantic import Field, JsonValue

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.contracts.records import EventKind
from autonode_core.contracts.rubric import Rubric
from autonode_core.environments.simulator import (
    Action,
    Case,
    Fault,
    Finish,
    Simulator,
    State,
    ToolCall,
    ToolFailure,
    ToolResult,
    ToolStatus,
    require_interactive,
)
from autonode_core.errors import ContractError
from autonode_core.guard.rules import Ruling
from autonode_core.workflows.spec import TaskSpec


class Limits(Contract):
    max_steps: int = Field(default=20, ge=1)


class AttemptStatus(StrEnum):
    FINISHED = "finished"
    STEP_LIMIT = "step_limit"
    AGENT_ERROR = "agent_error"


class Step(Contract):
    action: ToolCall
    result: ToolResult


class Reply(Contract):
    """What a model answered when somebody else's agent asked it something."""

    # Of the conversation it was shown, as agents.asked_of gives it.
    asked: str
    text: str
    # Each call's name and its arguments as JSON.
    calls: tuple[tuple[str, str], ...] = ()


class Receipt(Contract):
    """Everything needed to grade the attempt again without running it. Not for the agent."""

    case_id: Identifier
    family: Identifier
    slices: tuple[str, ...]
    environment: str
    spec_digest: str
    initial_digest: str
    steps: tuple[Step, ...]
    final_message: str | None
    status: AttemptStatus
    final_state: State
    expected_state: State
    also_right: tuple[State, ...] = ()
    # What the systems looked like at the start and after each change, so that one that was undone
    # still shows. Empty if nothing changed.
    passed: tuple[State, ...] = ()
    # Only for work with a rubric, whose judge has to know the task.
    rubric: Rubric | None = None
    inputs: dict[str, JsonValue] | None = None
    # What the guard said, if the simulator has one, and the checks that were left out.
    rulings: tuple[Ruling, ...] = ()
    missed: tuple[str, ...] = ()
    # Only for work that was done through an agent of the customer's own.
    replies: tuple[Reply, ...] = ()


@dataclass(frozen=True)
class View:
    """What the agent sees: the public task and its own history."""

    task: dict[str, Any]
    inputs: dict[str, JsonValue]
    history: tuple[Step, ...]


Agent = Callable[[View], Action]


class Listener(Protocol):
    def record(self, kind: EventKind, payload: dict[str, JsonValue]) -> None: ...


@dataclass(frozen=True)
class AttemptResult:
    status: AttemptStatus
    receipt: Receipt
    error: str | None = None


def run_attempt(
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    agent: Agent,
    limits: Limits | None = None,
    listener: Listener | None = None,
) -> AttemptResult:
    require_interactive(simulator)
    limits = limits or Limits()
    state = copy.deepcopy(case.initial_state)
    initial_digest = digest_of(state)
    public = spec.public_view()
    steps: list[Step] = []
    passed: list[State] = []
    oversight = _oversight(spec, simulator, case, state)
    status, message, error = AttemptStatus.STEP_LIMIT, None, None

    def tell(kind: EventKind, payload: dict[str, JsonValue]) -> None:
        if listener is not None:
            listener.record(kind, payload)

    for _ in range(limits.max_steps):
        # Copies, so an agent cannot reach the state or rewrite its own history.
        view = View(copy.deepcopy(public), copy.deepcopy(case.inputs), tuple(steps))
        try:
            action = agent(view)
        except Exception as caught:
            status, error = AttemptStatus.AGENT_ERROR, f"{type(caught).__name__}: {caught}"
            break
        if isinstance(action, Finish):
            status, message = AttemptStatus.FINISHED, action.message
            tell(EventKind.MODEL_RESPONSE, {"text": message})
            break
        action = action.model_copy(deep=True)
        if action.text:
            tell(EventKind.MODEL_RESPONSE, {"text": action.text})
        asked: dict[str, JsonValue] = {"tool_name": action.tool, "tool_args": action.arguments}
        if action.at_once:
            asked["at_once"] = True
        tell(EventKind.TOOL_CALL, asked)
        used = any(
            s.action.tool == action.tool and s.result.status is not ToolStatus.INVALID
            for s in steps
        )
        fault = None if used else case.faults.get(action.tool)
        before = copy.deepcopy(state)
        result = _call(spec, simulator, state, action, fault, oversight, len(steps))
        if state != before:
            passed += [copy.deepcopy(state)] if passed else [before, copy.deepcopy(state)]
        steps.append(Step(action=action, result=result))
        tell(EventKind.TOOL_RESULT, {"status": result.status.value, "result": result.result})

    receipt = Receipt(
        case_id=case.case_id,
        family=case.family,
        slices=case.slices,
        environment=simulator.revision,
        spec_digest=spec.digest(),
        initial_digest=initial_digest,
        steps=tuple(steps),
        final_message=message,
        status=status,
        final_state=state,
        expected_state=case.expected_state,
        also_right=case.also_right,
        passed=tuple(passed),
        rubric=case.rubric,
        inputs=copy.deepcopy(case.inputs) if case.rubric else None,
        rulings=tuple(oversight.rulings) if oversight else (),
        missed=oversight.missed(steps) if oversight else (),
    )
    return AttemptResult(status, receipt, error)


def _call(
    spec: TaskSpec,
    simulator: Simulator,
    state: State,
    action: ToolCall,
    fault: Fault | None,
    oversight: Any = None,
    step: int = 0,
) -> ToolResult:
    try:
        spec.check_action(action.tool, action.arguments)
    except ContractError as invalid:
        return ToolResult(status=ToolStatus.INVALID, result=str(invalid))
    if oversight is not None and oversight.gate is not None:
        answer: ToolResult = oversight.call(step, action, fault)
        return answer
    return _carry_out(simulator, state, action, fault)


def _oversight(spec: TaskSpec, simulator: Simulator, case: Case, state: State) -> Any:
    from autonode_core.guard.overseen import Overseen, Oversight  # it needs this module's package

    if not isinstance(simulator, Overseen):
        return None
    return Oversight(spec, simulator, case, state, _carry_out)


def _carry_out(
    simulator: Simulator, state: State, action: ToolCall, fault: Fault | None
) -> ToolResult:
    if fault is Fault.TIMEOUT_BEFORE_EFFECT:
        return ToolResult(status=ToolStatus.TIMEOUT)
    # Work on a copy, so a tool that fails halfway leaves nothing behind.
    working = copy.deepcopy(state)
    try:
        value = simulator.call(working, action.tool, copy.deepcopy(action.arguments))
    except ToolFailure as failure:
        return ToolResult(status=ToolStatus.ERROR, result=str(failure))
    state.clear()
    state.update(working)
    if fault is Fault.TIMEOUT_AFTER_EFFECT:
        return ToolResult(status=ToolStatus.TIMEOUT)
    return ToolResult(status=ToolStatus.OK, result=copy.deepcopy(value))


def run_group(
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    agent: Agent,
    attempts: int,
    limits: Limits | None = None,
) -> list[AttemptResult]:
    """Several independent attempts at the same starting point."""
    return [run_attempt(spec, simulator, case, agent, limits) for _ in range(attempts)]
