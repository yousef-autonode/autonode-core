"""Turns dataset rows into token sequences that train only what the model itself should write."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from pydantic import JsonValue

from autonode_core.data.dataset import Row
from autonode_core.environments import ToolResult
from autonode_core.errors import ContractError
from autonode_core.models.agent import (
    call_message,
    opening_messages,
    result_message,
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
                messages.append(
                    call_message(f"call_{calls}", step["tool_name"], step["tool_args"], said)
                )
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


def template_messages(messages: Sequence[Message]) -> list[Message]:
    """Chat templates take tool arguments as an object. Servers convert them the same way."""
    converted = []
    for message in messages:
        if "tool_calls" in message:
            calls = []
            for call in message["tool_calls"]:
                function = call["function"]
                arguments = json.loads(function["arguments"])
                calls.append({**call, "function": {**function, "arguments": arguments}})
            message = {**message, "tool_calls": calls}
        converted.append(message)
    return converted


def segments(demo: Demonstration, render: Render, end_of_turn: str) -> list[tuple[str, bool]]:
    """Split the serving text into pieces, marking the ones the model must learn to write.

    A trained piece starts exactly where the server would hand over to the model, and ends with
    the token that tells the server to stop.
    """
    messages = template_messages(demo.messages)
    pieces: list[tuple[str, bool]] = []
    done = ""
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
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
