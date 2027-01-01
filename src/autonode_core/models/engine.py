"""One way to ask a model for its next message, whichever server runs it."""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, cast

from pydantic import Field

from autonode_core.contracts.base import Contract
from autonode_core.errors import AutoNodeError

Message = dict[str, Any]
CHAT = "/v1/chat/completions"


class EngineError(AutoNodeError):
    """The server failed. This says nothing about the model, so it is never scored."""


class Decoding(Contract):
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=512, ge=1)
    seed: int = 0
    # Written reasoning before each action. Off by default: it costs several times more tokens.
    thinking: bool = False
    # Whether one reply may ask for several tools. Otherwise only its first call counts.
    several_calls: bool = False


@dataclass(frozen=True)
class Generation:
    text: str
    # Tool name and raw JSON arguments, exactly as the model produced them.
    calls: tuple[tuple[str, str], ...]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    # The exact tokens that were read and written, where the server tells.
    prompt_ids: tuple[int, ...] | None = None
    reply_ids: tuple[int, ...] | None = None
    # The notes from earlier work that the model was shown, each as its kind and name.
    shown: tuple[tuple[str, str], ...] = ()


def meaning(calls: tuple[tuple[str, str], ...]) -> list[tuple[str, Any]]:
    """Spacing and the order of arguments do not matter. Broken JSON is compared as text."""
    found = []
    for name, arguments in calls:
        try:
            found.append((name, json.loads(arguments)))
        except ValueError:
            found.append((name, arguments))
    return found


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
        headers: Callable[[], Mapping[str, str]] = dict,
        tokens: bool = False,
    ) -> None:
        """headers is asked before every request, for example for an attempt's model_headers. With
        tokens, replies hold the exact tokens, which vLLM tells when asked."""
        self._tokens = tokens
        self._headers = headers
        self._base = base_url.rstrip("/")
        self._model = model
        self._stop = list(stop_token_ids)
        self._timeout = timeout_seconds

    def for_model(self, name: str) -> "ChatServer":
        """The same server answering as another model it has loaded, such as an adapter."""
        about = tuple(self._stop), self._timeout, self._headers, self._tokens
        return ChatServer(self._base, name, *about)

    def _body(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> dict[str, Any]:
        # Some servers refuse an empty list.
        offered: dict[str, Any] = {}
        if tools:
            offered = {"tools": tools, "parallel_tool_calls": decoding.several_calls}
        if self._tokens:
            offered["return_token_ids"] = True
        return {
            "model": self._model,
            "messages": messages,
            **offered,
            "temperature": decoding.temperature,
            "max_tokens": decoding.max_tokens,
            "seed": decoding.seed,
            "stop_token_ids": self._stop,
            "chat_template_kwargs": {"enable_thinking": decoding.thinking},
        }

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """For what only some servers offer. The probes use it."""
        with _errors_named(), self._open(path, body) as response:
            reply = json.load(response)
            if not isinstance(reply, dict):
                raise ValueError("expected an object")
            return reply

    def send(self, path: str, body: dict[str, Any]) -> None:
        """For requests that only succeed or fail."""
        with _errors_named(), self._open(path, body) as response:
            response.read()

    def _open(self, path: str, body: dict[str, Any]) -> http.client.HTTPResponse:
        request = urllib.request.Request(
            self._base + path,
            json.dumps(body).encode(),
            {"Content-Type": "application/json", **self._headers()},
        )
        response = urllib.request.urlopen(request, timeout=self._timeout)
        return cast(http.client.HTTPResponse, response)

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        started = time.perf_counter()
        with _errors_named():
            reply = self.post(CHAT, self._body(messages, tools, decoding))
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
                prompt_ids=_ids(reply.get("prompt_token_ids")),
                reply_ids=_ids(choice.get("token_ids")),
            )

    def stream(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Iterator[str | Generation]:
        """Text as it is written, then the complete reply as the last item.

        Close the iterator to cancel. That drops the connection, which stops the server's work.
        """
        body = self._body(messages, tools, decoding)
        body |= {"stream": True, "stream_options": {"include_usage": True}}
        text: list[str] = []
        calls: dict[int, list[str]] = {}
        reason, usage, done = None, None, False
        started = time.perf_counter()
        with _errors_named(), self._open(CHAT, body) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                part = json.loads(data)
                if "error" in part:
                    raise EngineError("engine_refused", str(part["error"])[:500])
                usage = part.get("usage") or usage
                for choice in part["choices"]:
                    reason = choice.get("finish_reason") or reason
                    for call in choice["delta"].get("tool_calls") or ():
                        name_and_arguments = calls.setdefault(call["index"], ["", ""])
                        function = call["function"]
                        name_and_arguments[0] += function.get("name") or ""
                        name_and_arguments[1] += function.get("arguments") or ""
                    piece = choice["delta"].get("content")
                    if piece:
                        text.append(piece)
                        yield piece
        # Without this, a dropped connection would look like a short answer.
        if not done or reason is None or usage is None:
            raise EngineError("engine_unavailable", "the reply was cut off")
        yield Generation(
            text="".join(text),
            calls=tuple((name, arguments) for _, (name, arguments) in sorted(calls.items())),
            finish_reason=reason,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def _ids(given: list[int] | None) -> tuple[int, ...] | None:
    return None if given is None else tuple(given)


def generate_batch(
    engine: Engine,
    requests: Sequence[tuple[list[Message], list[dict[str, Any]]]],
    decoding: Decoding,
    parallel: int = 32,
) -> list[Generation]:
    """Replies in the order of the requests. The server combines the ones that arrive together."""
    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(lambda r: engine.generate(r[0], r[1], decoding), requests))


@contextmanager
def _errors_named() -> Iterator[None]:
    try:
        yield
    except EngineError:
        raise
    except urllib.error.HTTPError as error:
        detail = error.read(500).decode(errors="replace")
        raise EngineError("engine_refused", f"HTTP {error.code}: {detail}") from error
    except (OSError, http.client.HTTPException) as error:
        raise EngineError("engine_unavailable", str(error)) from error
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise EngineError("engine_reply_invalid", repr(error)) from error
