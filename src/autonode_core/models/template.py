"""What differs from one base model to the next: how it writes a tool call and ends its turn.

Everything is found out from the model's own chat template, so a new base needs a manifest and no
change here. unfit says what would go wrong before any time is spent on it.
"""

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from autonode_core.errors import ContractError
from autonode_core.models.agent import call_message, template_messages, template_tools
from autonode_core.models.engine import Message
from autonode_core.models.manifest import ModelManifest, file_digest

Calls = tuple[tuple[str, str], ...]
# The model's text and the tools it was offered, to what it said and the calls it made.
Reader = Callable[[str, list[dict[str, Any]]], tuple[str, Calls]]

_XML = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_ARGUMENT = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_JSON = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _read_xml(text: str, tools: list[dict[str, Any]]) -> tuple[str, Calls]:
    """<function=name><parameter=key>value, as Qwen 3.5 and Granite 4 write it."""
    known = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    calls = []
    for name, body in _XML.findall(text):
        types = known.get(name, {}).get("properties", {})
        arguments = {
            key: _typed(value, types.get(key, {}).get("type", "string"))
            for key, value in _ARGUMENT.findall(body)
        }
        calls.append((name, json.dumps(arguments, ensure_ascii=False)))
    return _said(text, calls)


def _read_json(text: str, tools: list[dict[str, Any]]) -> tuple[str, Calls]:
    """{"name": ..., "arguments": {...}}, as Qwen 3 and the Hermes models write it."""
    calls = []
    for body in _JSON.findall(text):
        try:
            call = json.loads(body)
            name, arguments = call["name"], call["arguments"]
        except (ValueError, KeyError):
            # Nobody can know what was meant, so none of it counts, as on the server.
            return text, ()
        calls.append((str(name), json.dumps(arguments, ensure_ascii=False)))
    return _said(text, calls)


def _said(text: str, calls: list[tuple[str, str]]) -> tuple[str, Calls]:
    return (text[: text.index("<tool_call>")].strip(), tuple(calls)) if calls else (text, ())


def _typed(value: str, kind: str) -> Any:
    if kind == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        # Left as it is, so the workflow's own check refuses it.
        return value


# By the name that vLLM gives the same format. Where vLLM is installed, any other name of its works.
TOOL_FORMATS: Mapping[str, Reader] = {"qwen3_coder": _read_xml, "hermes": _read_json}


def vllm_reads(tool_format: str, tokenizer: Any) -> Reader | None:
    """vLLM's own parser of that name. None if vLLM is not installed or has no such parser."""
    try:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers import ToolParserManager
    except ImportError:
        return None
    try:
        parser = ToolParserManager.get_tool_parser(tool_format)
    except KeyError:
        return None

    def read(text: str, tools: list[dict[str, Any]]) -> tuple[str, Calls]:
        asked = ChatCompletionRequest(model="", messages=[], tools=tools)
        found = parser(tokenizer, asked.tools).extract_tool_calls(text, request=asked)
        calls = tuple((c.function.name, c.function.arguments) for c in found.tool_calls)
        return found.content or "", calls

    return read


def reader(tool_format: str) -> Reader:
    if tool_format not in TOOL_FORMATS:
        known = ", ".join(TOOL_FORMATS)
        raise ContractError("unknown_tool_format", f"{tool_format}, without vLLM only {known}")
    return TOOL_FORMATS[tool_format]


_MARK = "zqx"
_TOOL = "file_note"
_ARGUMENTS: dict[str, JsonValue] = {
    "text": 'two lines,\none "quoted"',
    "count": 3,
    "labels": ["a", "b"],
}
_RESULT, _TASK, _ASKED = "stored as 41", "Keep the notes in order.", "Please keep this note."
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": _TOOL,
            "description": "Keeps a note",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "count": {"type": "integer"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "count", "labels"],
            },
        },
    }
]


def _render(tokenizer: Any, messages: list[Message], tools: Any, start_reply: bool) -> str:
    return str(
        tokenizer.apply_chat_template(
            template_messages(messages),
            tools=template_tools(tools),
            tokenize=False,
            add_generation_prompt=start_reply,
            enable_thinking=False,
        )
    )


def end_of_turn(tokenizer: Any, stop_token_ids: tuple[int, ...]) -> str:
    """The stop token with which the template closes what the model said. It is not always the one
    the tokenizer calls the end, which in some models only ends a whole text."""
    said: list[Message] = [
        {"role": "user", "content": _ASKED},
        {"role": "assistant", "content": _MARK},
    ]
    _, _, rest = _render(tokenizer, said, None, False).rpartition(_MARK)
    marks = [str(tokenizer.decode([token])) for token in stop_token_ids]
    found = [(rest.index(mark), mark) for mark in marks if mark and mark in rest]
    if not found:
        raise ContractError("unfit_base", f"no stop token ends the model's turn, only {rest!r}")
    return min(found)[1]


def load_tokenizer(folder: Path, manifest: ModelManifest) -> Any:
    """For training. Its end token is the one that ends a turn."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.eos_token = end_of_turn(tokenizer, manifest.stop_token_ids)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _conversation() -> list[Message]:
    return [
        {"role": "system", "content": _TASK},
        {"role": "user", "content": _ASKED},
        call_message("call_1", _TOOL, _ARGUMENTS, ""),
        {"role": "tool", "tool_call_id": "call_1", "content": _RESULT},
        {"role": "assistant", "content": _MARK},
    ]


def _first_call(tokenizer: Any, end: str) -> str:
    """What the model would have to write for the call."""
    messages = _conversation()
    prompt = _render(tokenizer, messages[:2], _TOOLS, True)
    reply = _render(tokenizer, messages[:3], _TOOLS, False)
    if not reply.startswith(prompt):
        raise ContractError("unfit_base", "the template shows a reply in another way than it asks")
    return reply[len(prompt) : reply.rindex(end)]


def _reads(read: Reader, text: str) -> bool:
    _, calls = read(text, _TOOLS)
    return [(name, json.loads(given)) for name, given in calls] == [(_TOOL, _ARGUMENTS)]


def unfit(folder: Path, manifest: ModelManifest) -> list[str]:
    """Why training or serving with this base would go wrong without anyone noticing."""
    from transformers import AutoTokenizer

    tokenizer, messages = AutoTokenizer.from_pretrained(folder), _conversation()
    try:
        end = end_of_turn(tokenizer, manifest.stop_token_ids)
        call = _first_call(tokenizer, end)
    except ContractError as problem:
        return [problem.message]
    except Exception as problem:
        # Templates raise errors of their own, such as for a role they do not know.
        return [f"the template refuses a conversation with tools: {problem}"[:300]]
    found = []
    read = TOOL_FORMATS.get(manifest.tool_format) or vllm_reads(manifest.tool_format, tokenizer)
    if read is None:
        # Served with the wrong parser, every call would be lost without a word.
        found.append(f"nothing here can check the tool format {manifest.tool_format}")
    elif not _reads(read, call):
        found.append(f"{manifest.tool_format} does not read its tool calls, such as {call!r}")
    whole = _render(tokenizer, messages, _TOOLS, False)
    beside = [*messages[:2], call_message("call_1", _TOOL, _ARGUMENTS, _MARK)]
    with_text = _render(tokenizer, beside, _TOOLS, False)
    for what, text, shown in (
        ("instructions", _TASK, whole),
        ("tools", _TOOL, whole),
        ("tool results", _RESULT, whole),
        ("text beside a tool call", _MARK, with_text),
    ):
        if text not in shown:
            found.append(f"the template leaves out the {what}")
    asked = [_render(tokenizer, messages[:count], _TOOLS, True) for count in (2, 4)]
    if not all(whole.startswith(prompt) for prompt in asked):
        # The model would be trained on other text than it sees.
        found.append("the template rewrites earlier turns")
    return found


def prints_call_names(tokenizer: Any) -> bool:
    """Whether the model reads the names of calls. Another agent makes them up anew each time, so
    what it showed live could not be shown again in training."""
    shown = set()
    for name in ("call_1", "call_2"):
        made = call_message(name, _TOOL, _ARGUMENTS)
        result: Message = {"role": "tool", "tool_call_id": name, "content": _RESULT}
        shown.add(_render(tokenizer, [*_conversation()[:2], made, result], _TOOLS, True))
    return len(shown) > 1


def describe(folder: Path, source: str, revision: str, license: str) -> ModelManifest:
    """The manifest of a base model from its own files. Nothing in it is a guess: what the files do
    not say is an error."""
    from transformers import AutoTokenizer

    config = json.loads((folder / "config.json").read_text())
    text = config.get("text_config", config)
    settings = folder / "generation_config.json"
    given = json.loads(settings.read_text()) if settings.exists() else {}
    stop = given.get("eos_token_id", text.get("eos_token_id", config.get("eos_token_id")))
    if stop is None:
        raise ContractError("unfit_base", "its files name no stop token")
    stops = tuple(stop) if isinstance(stop, list) else (stop,)
    precision = text.get("dtype") or text.get("torch_dtype") or config.get("dtype")
    precision = precision or config.get("torch_dtype")
    if precision is None:
        raise ContractError("unfit_base", "its files name no precision")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    call = _first_call(tokenizer, end_of_turn(tokenizer, stops))
    formats = [name for name, read in TOOL_FORMATS.items() if _reads(read, call)]
    if not formats:
        raise ContractError("unknown_tool_format", f"it writes tool calls as {call!r}")
    return ModelManifest(
        source=source,
        revision=revision,
        license=license,
        architecture=config["architectures"][0],
        precision=precision,
        context_limit=text["max_position_embeddings"],
        stop_token_ids=stops,
        tool_format=formats[0],
        files={p.name: file_digest(p) for p in sorted(folder.iterdir()) if p.is_file()},
    )
