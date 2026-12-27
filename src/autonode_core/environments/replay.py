"""Looking back at what happened, and checking a simulator against it."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from autonode_core.environments.runner import Receipt, _call
from autonode_core.environments.simulator import Simulator, State, ToolCall, ToolResult, ToolStatus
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
