"""Looking back at what happened, and checking a simulator against it."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from autonode_core.environments.runner import (
    AttemptResult,
    AttemptStatus,
    Limits,
    Listener,
    Receipt,
    View,
    _call,
    run_attempt,
)
from autonode_core.environments.simulator import (
    Action,
    Case,
    Finish,
    Simulator,
    State,
    ToolCall,
    ToolResult,
    ToolStatus,
)
from autonode_core.errors import ContractError
from autonode_core.workflows.spec import TaskSpec


class RecordedReplay:
    """Steps through a recorded attempt. It has no answer for any other action."""

    interactive = False

    def __init__(self, receipt: Receipt) -> None:
        self._steps = receipt.steps
        self._next = 0

    def step(self, action: ToolCall) -> ToolResult:
        if self._next >= len(self._steps) or self._steps[self._next].action != action:
            raise ContractError("not_recorded", "this action was not taken in the recording")
        self._next += 1
        return self._steps[self._next - 1].result


def reproduce(
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    receipt: Receipt,
    listener: Listener | None = None,
) -> AttemptResult:
    """Take the recorded actions again and require the same results.

    Attempts made elsewhere, such as by a teacher model, are trusted only after this.
    """

    def agent(view: View) -> Action:
        if len(view.history) < len(receipt.steps):
            return receipt.steps[len(view.history)].action
        return Finish(message=receipt.final_message or "")

    stopped = receipt.status is not AttemptStatus.FINISHED
    limits = Limits(max_steps=max(len(receipt.steps), 1)) if stopped else None
    result = run_attempt(spec, simulator, case, agent, limits, listener)
    if result.receipt != receipt.model_copy(update={"replies": ()}):
        raise ContractError("not_reproduced", f"{case.case_id} went differently this time")
    return result


@dataclass(frozen=True)
class Verification:
    calls: Counter[str]
    mismatches: Counter[str]

    @property
    def unreliable_tools(self) -> frozenset[str]:
        """Tools whose simulated results differ from the source. Do not train on these."""
        return frozenset(self.mismatches)


def verify_simulator(
    spec: TaskSpec, simulator: Simulator, recordings: Iterable[tuple[State, Receipt]]
) -> Verification:
    """Replay recorded calls and compare results. Timeouts are skipped: their effect is unknown,
    so the calls after one in the same recording cannot be compared either."""
    calls: Counter[str] = Counter()
    mismatches: Counter[str] = Counter()
    for initial_state, receipt in recordings:
        state = dict(initial_state)
        for step in receipt.steps:
            if step.result.status is ToolStatus.TIMEOUT:
                break
            calls[step.action.tool] += 1
            if _call(spec, simulator, state, step.action, None) != step.result:
                mismatches[step.action.tool] += 1
                break
        else:
            if state != receipt.final_state:
                mismatches["final_state"] += 1
    return Verification(calls, mismatches)
