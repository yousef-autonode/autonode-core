"""Turns a model into an agent: shows it the public task and reads its next action."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import JsonValue

from autonode_core.environments import Action, Finish, ToolCall, ToolResult, View
from autonode_core.errors import ContractError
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
        # Calls of the latest reply that are still to be made, and how many were made in all.
        self._waiting: list[ToolCall] = []
        self._asked = self._turns = 0

    def __call__(self, view: View) -> Action:
        if len(view.history) != self._turns:
            raise RuntimeError("a ModelAgent cannot be shared between attempts")
        self._turns += 1
        if view.history:
            self._messages.append(result_message(f"call_{self._asked}", view.history[-1].result))
        else:
            self._messages = opening_messages(view.task, view.inputs)
        if self._waiting:
            return self._next()
        generation = self._engine.generate(
            self._messages, tool_definitions(view.task), self._decoding
        )
        self.generations.append(generation)
        if not generation.calls:
            return Finish(message=generation.text)
        calls = generation.calls if self._decoding.several_calls else generation.calls[:1]
        for place, (name, raw) in enumerate(calls):
            arguments, text = _read_arguments(raw), "" if place else generation.text
            call_id = f"call_{self._asked + place + 1}"
            add_call(self._messages, call_id, name, arguments or {}, text, at_once=place > 0)
            if arguments is None:
                name, arguments = UNREADABLE, {"text": raw}
            self._waiting.append(
                ToolCall(tool=name, arguments=arguments, text=text, at_once=place > 0)
            )
        return self._next()

    def _next(self) -> ToolCall:
        self._asked += 1
        return self._waiting.pop(0)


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


def add_call(
    messages: list[Message],
    call_id: str,
    tool: str,
    arguments: Mapping[str, JsonValue],
    text: str = "",
    at_once: bool = False,
) -> None:
    """Calls that were asked for at once belong to one message, before all their results."""
    made = call_message(call_id, tool, arguments, text)
    if not at_once:
        messages.append(made)
        return
    last = next(m for m in reversed(messages) if m["role"] == "assistant")
    last["tool_calls"] = [*last["tool_calls"], *made["tool_calls"]]


def result_message(call_id: str, result: ToolResult) -> Message:
    content = json.dumps(result.model_dump(mode="json", exclude_none=True), ensure_ascii=False)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def template_messages(messages: Sequence[Message]) -> list[Message]:
    """What a server makes of the messages before its chat template sees them. This follows vLLM:
    templates take tool arguments as an object, and text as one piece."""
    return [_as_served(message) for message in messages]


def _as_served(message: Message) -> Message:
    role, content = message["role"], message.get("content")
    if role == "assistant" and not content and message.get("refusal"):
        content = message["refusal"]
    made: Message = {"role": role, "content": plain_text(content)}
    if role == "assistant" and message.get("tool_calls"):
        made["tool_calls"] = [_call_as_served(call) for call in message["tool_calls"]]
    if role == "assistant" and message.get("reasoning") is not None:
        # Templates know it by the older name.
        made["reasoning"] = made["reasoning_content"] = message["reasoning"]
    if role == "tool" and "tool_call_id" in message:
        made["tool_call_id"] = message["tool_call_id"]
    if isinstance(message.get("name"), str):
        made["name"] = message["name"]
    return made


def _call_as_served(call: dict[str, Any]) -> dict[str, Any]:
    function = call["function"]
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = _read_arguments(arguments)
    return {**call, "function": {**function, "arguments": arguments or {}}}


def plain_text(content: Any) -> str:
    """Agents may send text in parts, or none at all beside a tool call."""
    if isinstance(content, str):
        return content
    texts = []
    for part in content or ():
        kind = "text" if isinstance(part, str) else part.get("type")
        if kind not in ("text", "refusal"):
            raise ContractError("not_text", f"a message holds {kind}")
        texts.append(part if isinstance(part, str) else part[kind])
    return "\n".join(texts)


def template_tools(tools: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """The same for the tools: a server puts their fields in one order and drops what it does not
    know, and templates print them as they come."""
    made = []
    for tool in tools or ():
        function = tool["function"]
        about = {name: function.get(name) for name in ("name", "description", "parameters")}
        if function.get("strict") is not None:
            about["strict"] = function["strict"]
        made.append({"type": "function", "function": about})
    return made or None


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
        # Python also reads numbers without an end, which no record can hold.
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None
