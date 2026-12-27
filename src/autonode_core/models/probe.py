"""Finds out what a running server can really do, instead of trusting its documentation."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from autonode_core.models.engine import CHAT, ChatServer, Decoding, EngineError, Message

TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
QUESTION: list[Message] = [{"role": "user", "content": "What is the weather in Kuwait City?"}]


@dataclass(frozen=True)
class Capability:
    available: bool
    detail: str


def probe(server: ChatServer, model: str, expected_prompt: list[int]) -> dict[str, Capability]:
    """expected_prompt is QUESTION with TOOL, rendered and tokenized from the pinned files."""

    def ask(**extra: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": QUESTION, "temperature": 0}
        body["max_tokens"] = 32
        body["chat_template_kwargs"] = {"enable_thinking": False}
        return server.post(CHAT, {**body, **extra})

    def template_parity() -> str:
        body: dict[str, Any] = {"model": model, "messages": QUESTION, "tools": [TOOL]}
        body["chat_template_kwargs"] = {"enable_thinking": False}
        tokens = server.post("/tokenize", body)["tokens"]
        _need(tokens == expected_prompt, f"{len(tokens)} tokens, expected {len(expected_prompt)}")
        return f"{len(tokens)} identical tokens"

    def token_ids() -> str:
        reply = ask(return_token_ids=True)
        prompt, sampled = reply["prompt_token_ids"], reply["choices"][0]["token_ids"]
        _need(bool(prompt) and len(sampled) == reply["usage"]["completion_tokens"], "incomplete")
        return f"{len(prompt)} prompt and {len(sampled)} sampled ids"

    def log_probabilities() -> str:
        reply = ask(logprobs=True, top_logprobs=2)
        given = reply["choices"][0]["logprobs"]["content"]
        _need(len(given) == reply["usage"]["completion_tokens"], "not one per token")
        _need(all(math.isfinite(e["logprob"]) and e["logprob"] <= 0 for e in given), "not valid")
        return f"{len(given)} tokens"

    def constrained_output() -> str:
        # Neither word answers the question, so only a real constraint produces one.
        text = ask(structured_outputs={"choice": ["violet", "orange"]})
        said = text["choices"][0]["message"]["content"]
        _need(said in ("violet", "orange"), f"wrote {said!r}")
        return "limited to a list of answers"

    def tool_calling() -> str:
        reply = server.for_model(model).generate(QUESTION, [TOOL], Decoding())
        _need(len(reply.calls) == 1 and reply.calls[0][0] == "get_weather", "no call")
        _need("kuwait" in json.loads(reply.calls[0][1])["city"].lower(), "wrong arguments")
        return "one readable call"

    checks: dict[str, Callable[[], str]] = {
        "template_parity": template_parity,
        "token_ids": token_ids,
        "log_probabilities": log_probabilities,
        "constrained_output": constrained_output,
        "tool_calling": tool_calling,
    }
    found = {}
    for name, check in checks.items():
        try:
            found[name] = Capability(True, check())
        except (EngineError, _Missing, KeyError, IndexError, TypeError, ValueError) as error:
            found[name] = Capability(False, repr(error)[:300])
    return found


class _Missing(Exception):
    pass


def _need(condition: bool, problem: str) -> None:
    if not condition:
        raise _Missing(problem)
