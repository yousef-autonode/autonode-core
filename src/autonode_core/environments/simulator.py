"""What a workflow supplies so its tasks can be attempted safely, any number of times.

State is plain JSON passed in and out. A simulator holds none of its own, so a reset is just the
case's initial state and nothing can carry over from one attempt to the next.
"""

from enum import StrEnum
from typing import Literal, Protocol

from pydantic import Field, JsonValue

from autonode_core.contracts.base import Contract, Identifier, Name
from autonode_core.contracts.rubric import Rubric
from autonode_core.errors import PolicyViolation

State = dict[str, JsonValue]


class Fault(StrEnum):
    """What goes wrong with a tool. Of the timeouts, only the first leaves its effect behind. The
    last two need a guard: the person who has to approve the call is away, or says no."""

    TIMEOUT_AFTER_EFFECT = "timeout_after_effect"
    TIMEOUT_BEFORE_EFFECT = "timeout_before_effect"
    APPROVER_AWAY = "approver_away"
    APPROVER_DECLINES = "approver_declines"


class ToolCall(Contract):
    kind: Literal["tool_call"] = "tool_call"
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    # What the agent wrote before the call. It is recorded, and has no effect on the tool.
    text: str = ""
    # Asked for in the same reply as the call before it, so without having seen its result.
    at_once: bool = False


class Case(Contract):
    """One attemptable task. Everything except inputs is private to the environment and grader."""

    case_id: Identifier
    family: Identifier
    inputs: dict[Name, JsonValue]
    initial_state: State
    expected_state: State
    # Other ends that are just as right, where the experts accept several.
    also_right: tuple[State, ...] = ()
    # Tool name to the fault its first valid call hits, however the agent gets there.
    faults: dict[Name, Fault] = Field(default_factory=dict)
    slices: tuple[Name, ...] = ()
    # What a good answer contains, for work that is judged by what it says.
    rubric: Rubric | None = None
    # What an expert did, if that is known. Only for finding out whether the guard stops good work.
    expert_calls: tuple[ToolCall, ...] = ()


class Finish(Contract):
    kind: Literal["finish"] = "finish"
    message: str = ""


Action = ToolCall | Finish


class ToolStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    INVALID = "invalid"
    TIMEOUT = "timeout"
    # The guard did not let it through, or a person has to approve it first. Nothing was done.
    BLOCKED = "blocked"
    WAITING = "waiting"


# The systems are as they were.
NOTHING_DONE = frozenset(
    {ToolStatus.ERROR, ToolStatus.INVALID, ToolStatus.BLOCKED, ToolStatus.WAITING}
)


class ToolResult(Contract):
    status: ToolStatus
    result: JsonValue = None


class ToolFailure(Exception):
    """The tool ran and refused, for example because the record does not exist."""


class Simulator(Protocol):
    # Changes whenever behaviour changes, so results from different versions are never mixed.
    revision: str
    interactive: bool

    # May also have a guard and checks, which are best added with guard.oversee().

    def call(self, state: State, tool: str, arguments: dict[str, JsonValue]) -> JsonValue:
        """Apply one valid call to state in place and return what the agent sees."""
        ...


def require_interactive(environment: object) -> None:
    """Reinforcement learning needs consequences for new actions, not recorded answers."""
    if getattr(environment, "interactive", False) is not True:
        raise PolicyViolation(
            "not_interactive", "recorded responses cannot answer actions nobody took"
        )
