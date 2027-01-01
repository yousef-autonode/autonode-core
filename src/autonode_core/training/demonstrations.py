"""Turns dataset rows into token sequences that train only what the model itself should write."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from pydantic import JsonValue

from autonode_core.agents.harness import Asked
from autonode_core.data.dataset import Row
from autonode_core.environments import ToolResult
from autonode_core.errors import ContractError
from autonode_core.models.agent import (
    add_call,
    opening_messages,
    result_message,
    template_messages,
    tool_definitions,
)
from autonode_core.models.engine import Message
from autonode_core.workflows import TaskSpec

# Tokens with this label add nothing to the loss.
IGNORED = -100

# Messages, tools and whether to end with the start of a new reply, to the exact serving text.
Render = Callable[[list[Message], list[dict[str, Any]], bool], str]
Tokenize = Callable[[str], list[int]]


@dataclass(frozen=True)
class Demonstration:
    messages: list[Message]
    tools: list[dict[str, Any]]
    # The only messages to learn, by their place. Without it, everything the model said.
    trained: list[int] | None = None
    # The request it belongs to, by the message that opens it for Core's own agent. Empty if that
    # is the second message here.
    request: str = ""

    @property
    def opening(self) -> str:
        return self.request or str(self.messages[1]["content"])

    def learned(self) -> list[int]:
        """The places of the messages that are learned."""
        said = [i for i, message in enumerate(self.messages) if message["role"] == "assistant"]
        return said if self.trained is None else [i for i in said if i in self.trained]


@dataclass(frozen=True)
class Encoded:
    input_ids: list[int]
    labels: list[int]


def demonstration(spec: TaskSpec, row: Row) -> Demonstration:
    """Rebuild the conversation a model would have had. Only successful attempts qualify."""
    if row.fields["success"] is not True:
        raise ContractError("not_a_demonstration", f"{row.row_id} did not succeed")
    task = spec.public_view()
    messages = opening_messages(task, cast(dict[str, JsonValue], row.fields["inputs"]))
    calls = 0
    said = ""  # text written before a tool call belongs to the same turn as the call
    waiting = False
    for step in cast(list[dict[str, Any]], row.fields["steps"]):
        match step["kind"]:
            case "tool_call":
                if waiting:
                    raise ContractError("calls_at_once", f"{row.row_id} runs tools side by side")
                waiting = True
                calls += 1
                about = f"call_{calls}", step["tool_name"], step["tool_args"], said
                add_call(messages, *about, at_once=bool(step.get("at_once")))
                said = ""
            case "tool_result":
                waiting = False
                result = ToolResult(status=step["status"], result=step.get("result"))
                messages.append(result_message(f"call_{calls}", result))
            case "model_response":
                said = step["text"]
    if not said:
        raise ContractError("not_a_demonstration", f"{row.row_id} has no final reply")
    messages.append({"role": "assistant", "content": said})
    return Demonstration(messages, tool_definitions(task))


def as_asked(asked: Sequence[Asked], request: str) -> list[Demonstration]:
    """One example for each thing the model was asked, in the very words of the agent that asked. A
    conversation that was shortened or handed to another agent is then no special case."""
    made = []
    for one in asked:
        message: Message = {"role": "assistant", "content": one.said.text}
        calls = [
            {
                "id": f"said_{number}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for number, (name, arguments) in enumerate(one.said.calls)
        ]
        if calls:
            message["tool_calls"] = calls
        made.append(
            Demonstration([*one.messages, message], one.tools, [len(one.messages)], request)
        )
    return made


def segments(demo: Demonstration, render: Render, end_of_turn: str) -> list[tuple[str, bool]]:
    """Split the serving text into pieces, marking the ones the model must learn to write.

    A trained piece starts exactly where the server would hand over to the model, and ends with
    the token that tells the server to stop.
    """
    messages = template_messages(demo.messages)
    pieces: list[tuple[str, bool]] = []
    done = ""
    # What is not learned is in view as part of what comes before the next piece.
    for index in demo.learned():
        prompt = render(messages[:index], demo.tools, True)
        reply = render(messages[: index + 1], demo.tools, False)
        end = reply.rfind(end_of_turn) + len(end_of_turn)
        if not prompt.startswith(done) or not reply.startswith(prompt) or end <= len(prompt):
            raise ContractError(
                "template_mismatch", "the template rewrites earlier turns, so serving would differ"
            )
        pieces += [(prompt[len(done) :], False), (reply[len(prompt) : end], True)]
        done = reply[:end]
    return pieces


def encode(pieces: Sequence[tuple[str, bool]], tokenize: Tokenize, max_tokens: int) -> Encoded:
    input_ids: list[int] = []
    labels: list[int] = []
    for text, trained in pieces:
        tokens = tokenize(text)
        input_ids += tokens
        labels += tokens if trained else [IGNORED] * len(tokens)
    if input_ids != tokenize("".join(text for text, _ in pieces)):
        raise ContractError("token_boundary", "splitting the text changes its tokens")
    if len(input_ids) > max_tokens:
        # Cutting it could remove the answer, so the example is refused instead.
        raise ContractError("too_long", f"{len(input_ids)} tokens, limit {max_tokens}")
    return Encoded(input_ids, labels)
