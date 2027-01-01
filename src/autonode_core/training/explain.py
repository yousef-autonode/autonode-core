"""Explained corrections: the model sees its own mistake and learns to write what was wrong and what
is right instead. The mistake itself stays in view and is never learned.
"""

from collections.abc import Callable, Mapping, Sequence

from pydantic import JsonValue

from autonode_core.environments import Action, Finish, ToolCall, ToolResult, ToolStatus
from autonode_core.environments.runner import Step
from autonode_core.models.agent import (
    call_message,
    opening_messages,
    result_message,
    tool_definitions,
)
from autonode_core.training.demonstrations import Demonstration
from autonode_core.workflows import TaskSpec

# What the model is shown in place of a result for the step that was wrong.
STOPPED = "a reviewer stopped this step"
STOPPED_ANSWER = "A reviewer stopped this answer. Say what is wrong with it, and do it right."

# Whether a tool changes something, rather than only reading.
Changes = Callable[[str], bool]
# Takes an agent through some steps, gives the last of them this result, and returns how it asks
# for each of the next ones, with that one as the answer.
Led = Callable[[Sequence[ToolCall], ToolResult, Sequence[Action]], list[Demonstration]]


def explained(
    spec: TaskSpec,
    inputs: Mapping[str, JsonValue],
    wrong: tuple[Sequence[Step], str | None],
    right: tuple[Sequence[Step], str | None],
    why: str,
    changes: Changes,
    led: Led | None = None,
) -> list[Demonstration]:
    """The first point where the attempt went wrong, with the right step after it. Nothing if the
    two did the same, in whatever order they looked things up.

    Both are given as their steps and their final reply. why is the explanation, in the words of a
    person. What the right step itself says before it acts is learned too. If the attempt had not
    looked at everything that the expert looked at first, it learns to do that, and gives the reason
    only afterwards: by then it has seen what the reason is about. led shows the same through an
    agent of the customer's own. A reviewer cannot answer that one's final reply.
    """
    found = _turning_point(wrong, right, changes, bool(spec.tools))
    if found is None:
        return []
    before, mistake, looks, better = found
    if led is not None:
        if isinstance(mistake, str):
            return []
        stopped = ToolResult(status=ToolStatus.BLOCKED, result=STOPPED)
        right_step = (
            Finish(message="\n\n".join(part for part in (why.strip(), better.strip()) if part))
            if isinstance(better, str)
            else better.model_copy(update={"text": f"{why.strip()} {better.text.strip()}".strip()})
        )
        made = [*(step.action for step in before), mistake]
        return led(made, stopped, [*(step.action for step in looks), right_step])
    task = spec.public_view()
    messages = opening_messages(task, inputs)
    for number, step in enumerate(before, 1):
        action = step.action
        messages.append(call_message(f"call_{number}", action.tool, action.arguments, action.text))
        messages.append(result_message(f"call_{number}", step.result))
    number = len(before) + 1
    if isinstance(mistake, str):
        messages.append({"role": "assistant", "content": mistake})
        messages.append({"role": "user", "content": STOPPED_ANSWER})
    else:
        messages.append(
            call_message(f"call_{number}", mistake.tool, mistake.arguments, mistake.text)
        )
        stopped = ToolResult(status=ToolStatus.BLOCKED, result=STOPPED)
        messages.append(result_message(f"call_{number}", stopped))
    trained = []
    for step in looks:
        number, action = number + 1, step.action
        trained.append(len(messages))
        messages.append(call_message(f"call_{number}", action.tool, action.arguments, action.text))
        messages.append(result_message(f"call_{number}", step.result))
    trained.append(len(messages))
    if isinstance(better, str):
        said = "\n\n".join(part for part in (why.strip(), better.strip()) if part)
        messages.append({"role": "assistant", "content": said})
    else:
        said = " ".join(part for part in (why.strip(), better.text.strip()) if part)
        messages.append(call_message(f"call_{number + 1}", better.tool, better.arguments, said))
    return [Demonstration(messages, tool_definitions(task), trained=trained)]


Act = ToolCall | str


def _turning_point(
    wrong: tuple[Sequence[Step], str | None],
    right: tuple[Sequence[Step], str | None],
    changes: Changes,
    by_tools: bool,
) -> tuple[Sequence[Step], Act, Sequence[Step], Act] | None:
    """What went well, the mistake, what should have been looked at first, and the right step."""
    (theirs, said), (ours, answer) = wrong, right
    seen: list[tuple[str, object]] = []
    place = 0
    for number, step in enumerate([*ours, None]):
        act: Act = answer or "" if step is None else step.action
        if step is not None and not changes(step.action.tool):
            continue  # Looked up before what matters. Asked about below.
        # What the attempt did next that could matter.
        while place < len(theirs) and _only_looked(theirs[place], changes):
            seen.append(_meaning(theirs[place].action))
            place += 1
        if place == len(theirs) and said is None:
            return None  # It broke off, so nobody knows what it would have done.
        done: Act = (said or "") if place == len(theirs) else theirs[place].action
        if _same(done, act, by_tools):
            if step is not None and step.result.status != theirs[place].result.status:
                return None  # Another day. What was right there may not be right here.
            place += 1
            continue
        missed = [
            earlier
            for earlier in ours[:number]
            if _only_looked(earlier, changes) and _meaning(earlier.action) not in seen
        ]
        return theirs[:place], done, missed, act
    return None


def _only_looked(step: Step, changes: Changes) -> bool:
    return step.result.status is not ToolStatus.INVALID and not changes(step.action.tool)


def _meaning(action: ToolCall) -> tuple[str, object]:
    return action.tool, action.arguments


def _same(one: Act, other: Act, by_tools: bool) -> bool:
    if isinstance(one, str) and isinstance(other, str):
        # Where the work is done with tools, two closing remarks say the same.
        return by_tools or one.strip() == other.strip()
    if isinstance(one, str) or isinstance(other, str):
        return False
    return _meaning(one) == _meaning(other)
