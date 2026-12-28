"""Turns a model into an agent: shows it the public task and reads its next action."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import JsonValue

from autonode_core.environments import Action, Finish, ToolCall, ToolResult, View
from autonode_core.models.engine import Decoding, Engine, Generation, Message

# Recorded as the tool name when a call cannot be read, so it counts as an invalid action.
UNREADABLE = "unreadable_call"


class ModelAgent:
    """Holds the conversation of one attempt. Make a new one for every attempt."""

    def __init__(self, engine: Engine, decoding: Decoding) -> None:
        self._engine = engine
        self._decoding = decoding
        self._messages: list[Message] = []
        self.generations: list[Generation] = []

    def __call__(self, view: View) -> Action:
        if len(view.history) != len(self.generations):
            raise RuntimeError("a ModelAgent cannot be shared between attempts")
        if view.history:
            self._messages.append(result_message(self._call_id(), view.history[-1].result))
        else:
            self._messages = opening_messages(view.task, view.inputs)
        generation = self._engine.generate(
            self._messages, tool_definitions(view.task), self._decoding
        )
        self.generations.append(generation)
        if not generation.calls:
            return Finish(message=generation.text)
        name, raw = generation.calls[0]
        arguments = _read_arguments(raw)
        self._messages.append(call_message(self._call_id(), name, arguments or {}, generation.text))
        if arguments is None:
            return ToolCall(tool=UNREADABLE, arguments={"text": raw}, text=generation.text)
        return ToolCall(tool=name, arguments=arguments, text=generation.text)

    def _call_id(self) -> str:
        return f"call_{len(self.generations)}"


# Training examples are built with these same functions, so a model is trained on what it will see.


def opening_messages(task: dict[str, Any], inputs: Mapping[str, JsonValue]) -> list[Message]:
    lines = "\n".join(f"{name}: {value}" for name, value in inputs.items())
    return [
        {"role": "system", "content": task["instructions"]},
        {"role": "user", "content": lines},
    ]


def call_message(
    call_id: str, tool: str, arguments: Mapping[str, JsonValue], text: str = ""
) -> Message:
    function = {"name": tool, "arguments": json.dumps(arguments, ensure_ascii=False)}
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
    }


def result_message(call_id: str, result: ToolResult) -> Message:
    content = json.dumps(result.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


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


def tool_definitions(task: dict[str, Any]) -> list[dict[str, Any]]:
    """The public tool list in the JSON Schema form chat models are trained on."""
    definitions = []
    for tool in task["tools"]:
        properties = {}
        for field in tool["parameters"]:
            properties[field["name"]] = {"type": field["type"], "description": field["description"]}
            if field["choices"]:
                properties[field["name"]]["enum"] = list(field["choices"])
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": [f["name"] for f in tool["parameters"] if f["required"]],
                    },
                },
            }
        )
    return definitions


def _read_arguments(raw: str) -> dict[str, JsonValue] | None:
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
