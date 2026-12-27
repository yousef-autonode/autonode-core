"""Turns a model into an agent: shows it the public task and reads its next action."""

import json
from typing import Any

from pydantic import JsonValue

from autonode_core.environments import Action, Finish, ToolCall, View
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
            result = view.history[-1].result.model_dump(mode="json", exclude_none=True)
            self._messages.append(
                {"role": "tool", "tool_call_id": self._call_id(), "content": json.dumps(result)}
            )
        else:
            self._messages = opening_messages(view)
        generation = self._engine.generate(
            self._messages, tool_definitions(view.task), self._decoding
        )
        self.generations.append(generation)
        if not generation.calls:
            return Finish(message=generation.text)
        name, raw = generation.calls[0]
        arguments = _read_arguments(raw)
        self._messages.append(
            {
                "role": "assistant",
                "content": generation.text,
                "tool_calls": [
                    {
                        "id": self._call_id(),
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments or {})},
                    }
                ],
            }
        )
        if arguments is None:
            return ToolCall(tool=UNREADABLE, arguments={"text": raw})
        return ToolCall(tool=name, arguments=arguments)

    def _call_id(self) -> str:
        return f"call_{len(self.generations)}"


def opening_messages(view: View) -> list[Message]:
    inputs = "\n".join(f"{name}: {value}" for name, value in view.inputs.items())
    return [
        {"role": "system", "content": view.task["instructions"]},
        {"role": "user", "content": inputs},
    ]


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
