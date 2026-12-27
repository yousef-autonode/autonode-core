"""One way to ask a model for its next message, whichever server runs it."""

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import Field

from autonode_core.contracts.base import Contract
from autonode_core.errors import AutoNodeError

Message = dict[str, Any]


class EngineError(AutoNodeError):
    """The server failed. This says nothing about the model, so it is never scored."""


class Decoding(Contract):
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=512, ge=1)
    seed: int = 0
    # Written reasoning before each action. Off by default: it costs several times more tokens.
    thinking: bool = False


@dataclass(frozen=True)
class Generation:
    text: str
    # Tool name and raw JSON arguments, exactly as the model produced them.
    calls: tuple[tuple[str, str], ...]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class Engine(Protocol):
    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation: ...


class ChatServer:
    """Any server with an OpenAI-compatible chat endpoint, such as vLLM."""

    def __init__(
        self,
        base_url: str,
        model: str,
        stop_token_ids: tuple[int, ...] = (),
        timeout_seconds: float = 120,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/v1/chat/completions"
        self._model = model
        self._stop = list(stop_token_ids)
        self._timeout = timeout_seconds

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        body = {
            "model": self._model,
            "messages": messages,
            "tools": tools,
            "parallel_tool_calls": False,
            "temperature": decoding.temperature,
            "max_tokens": decoding.max_tokens,
            "seed": decoding.seed,
            "stop_token_ids": self._stop,
            "chat_template_kwargs": {"enable_thinking": decoding.thinking},
        }
        request = urllib.request.Request(
            self._url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                reply = json.load(response)
            latency_ms = (time.perf_counter() - started) * 1000
            choice, usage = reply["choices"][0], reply["usage"]
            message = choice["message"]
            return Generation(
                text=message.get("content") or "",
                calls=tuple(
                    (call["function"]["name"], call["function"]["arguments"])
                    for call in message.get("tool_calls") or ()
                ),
                finish_reason=choice["finish_reason"],
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                latency_ms=latency_ms,
            )
        except urllib.error.HTTPError as error:
            detail = error.read(500).decode(errors="replace")
            raise EngineError("engine_refused", f"HTTP {error.code}: {detail}") from error
        except (OSError, http.client.HTTPException) as error:
            raise EngineError("engine_unavailable", str(error)) from error
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise EngineError("engine_reply_invalid", repr(error)) from error
