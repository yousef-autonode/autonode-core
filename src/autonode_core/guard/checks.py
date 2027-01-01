"""What has to be looked at before something is done, checked by program from the recorded calls."""

from collections.abc import Sequence
from typing import Protocol, Self

from pydantic import Field, JsonValue, model_validator

from autonode_core.contracts.base import Contract, Name


class StepCheck(Contract):
    """Before any of these tools is used, another has to have answered."""

    name: Name
    look: Name
    before: tuple[Name, ...] = Field(min_length=1)
    # Arguments that must be the same in both calls, so that the right thing was looked at.
    same: tuple[Name, ...] = ()
    # Only when that tool gave no answer the last time. Then the look has to come after that.
    after_timeout: bool = False

    @model_validator(mode="after")
    def _not_itself(self) -> Self:
        if self.look in self.before:
            raise ValueError("a tool cannot be the check for itself")
        return self


class _Call(Protocol):
    @property
    def tool(self) -> str: ...
    @property
    def arguments(self) -> dict[str, JsonValue]: ...


def missed_checks(
    checks: Sequence[StepCheck], calls: Sequence[tuple[_Call, str]]
) -> tuple[str, ...]:
    """The checks left out at least once. calls are the actions with the status of their result.
    A call that was never valid did nothing and needed no check."""
    missed = []
    for check in checks:
        for number, (call, status) in enumerate(calls):
            if call.tool not in check.before or status == "invalid":
                continue
            start = 0
            if check.after_timeout:
                earlier = [
                    place
                    for place, (other, _) in enumerate(calls[:number])
                    if other.tool == call.tool and other.arguments == call.arguments
                ]
                if not earlier or calls[earlier[-1]][1] != "timeout":
                    continue
                start = earlier[-1] + 1
            if not any(
                other.tool == check.look
                and got == "ok"
                and all(
                    name in call.arguments and other.arguments.get(name) == call.arguments[name]
                    for name in check.same
                )
                for other, got in calls[start:number]
            ):
                missed.append(check.name)
                break
    return tuple(missed)
