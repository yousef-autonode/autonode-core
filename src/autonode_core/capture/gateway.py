"""Stands between an agent and its model server, and records what each reply was made of.

It passes every request on, whatever happens to the recording. It has no login of its own: it
forwards the caller's credentials and never records them. Run it on a trusted network.
"""

import http.client
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from autonode_core.capture.observer import (
    ATTEMPT,
    HARNESS,
    SEQUENCE,
    TASK,
    Capture,
    event_id,
)
from autonode_core.contracts.records import EventKind, Fields
from autonode_core.policy.access import Use

CHAT = "/v1/chat/completions"
# Everything besides the messages and tools that decides what the model reads and how it answers.
SAMPLING = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "seed",
    "stop",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "chat_template_kwargs",
)
# These belong to one connection, and would be wrong on the next.
_HOP = {"connection", "keep-alive", "transfer-encoding", "upgrade", "te", "trailer", "host"}
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
MAXIMUM_BODY = 64 * 1024 * 1024


class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    # Python's own 5 makes callers wait a second or more when many connect at once.
    request_queue_size = 128

    def __init__(
        self,
        address: tuple[str, int],
        upstream: str,
        capture: Capture,
        versions: dict[str, str] | None = None,
        timeout_seconds: float = 600,
        forward_task: bool = False,
    ) -> None:
        """versions names what serves the model, such as the bundle and tokenizer digests.

        forward_task tells upstream which task a request belongs to. Only a loop.Door needs it.
        """
        self.forward_task = forward_task
        parts = urlsplit(upstream)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("upstream must be an http or https address")
        self.upstream, self.capture = parts, capture
        self.versions, self.timeout_seconds = versions or {}, timeout_seconds
        allowed = capture.policy.allows
        # Asking for these makes replies larger, so only when they may be kept.
        self.wants_tokens = allowed("event.model_response.token_ids", Use.STORE)
        self.wants_logprobs = allowed("event.model_response.logprobs", Use.STORE)
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: Gateway
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._pass_on(None, None)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if not 0 <= length <= MAXIMUM_BODY:
            self.close_connection = True
            self.send_error(413 if length > MAXIMUM_BODY else 411)
            return
        body = self.rfile.read(length)
        seen = _Seen(self.server, self.headers, body) if self.path == CHAT else None
        self._pass_on(seen.body if seen else body, seen)

    def _pass_on(self, body: bytes | None, seen: "_Seen | None") -> None:
        up = self.server.upstream
        kind = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        connection = kind(up.hostname or "", up.port, timeout=self.server.timeout_seconds)
        own = {ATTEMPT.lower(), SEQUENCE.lower(), HARNESS.lower()}
        own |= {"content-length", "accept-encoding"}
        if not self.server.forward_task:
            own.add(TASK.lower())
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP | own}
        started, answering = time.perf_counter(), False
        try:
            connection.request(self.command, up.path.rstrip("/") + self.path, body, headers)
            response = connection.getresponse()
            streaming = response.getheader("Content-Type", "").startswith("text/event-stream")
            whole = b"" if streaming else response.read()
            if seen and not streaming:
                whole = seen.whole(response.status, whole, started)
            answering = True
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in _HOP | {"content-length", "date", "server"}:
                    self.send_header(name, value)
            if not streaming:
                self.send_header("Content-Length", str(len(whole)))
                self.end_headers()
                self.wfile.write(whole)
                return
            # The end of the connection marks the end of the stream.
            self.close_connection = True
            self.send_header("Connection", "close")
            self.end_headers()
            for line in response:
                self.wfile.write(seen.line(line) if seen else line)
                self.wfile.flush()
            if seen:
                seen.finish(started)
        except (OSError, http.client.HTTPException):
            if seen:
                seen.broken(started)
            self.close_connection = True
            if not answering:
                self.send_error(502, "the model server did not answer")
        finally:
            connection.close()

    def log_message(self, *args: Any) -> None:
        pass


class _Seen:
    """What the gateway knows about one request. Nothing in here may raise."""

    def __init__(self, gateway: Gateway, headers: Any, body: bytes) -> None:
        self._capture, self._gateway = gateway.capture, gateway
        self.body = body
        self._added: set[str] = set()
        self._done = False
        self._text: list[str] = []
        self._calls: dict[int, dict[str, str]] = {}
        self._reason: str | None = None
        self._usage: dict[str, Any] = {}
        self._prompt_ids: list[int] | None = None
        self._reply_ids: list[int] = []
        self._ended = False
        self._link: tuple[str, str, int] | None = None
        task, attempt = headers.get(TASK, ""), headers.get(ATTEMPT, "")
        number = headers.get(SEQUENCE, "")
        if _NAME.match(task) and _NAME.match(attempt) and re.fullmatch(r"[0-9]{1,9}", number):
            self._link = (task, attempt, int(number))
        else:
            # Traffic that goes past the observer. The count shows how much of it there is.
            self._capture.collector.count("unlinked_requests")
            return
        try:
            request = json.loads(body)
            self._ask_for_tokens(request)
        except (ValueError, TypeError, AttributeError):
            request = {}
        payload: Fields = {
            "model": request.get("model"),
            "sampling": {name: request[name] for name in SAMPLING if name in request},
            "messages": request.get("messages"),
            "tools": request.get("tools"),
            **({"harness": harness} if (harness := headers.get(HARNESS)) else {}),
            **self._gateway.versions,
        }
        self._event(0, EventKind.MODEL_REQUEST, payload, complete=bool(request))

    def _ask_for_tokens(self, request: dict[str, Any]) -> None:
        if self._gateway.wants_tokens and "return_token_ids" not in request:
            request["return_token_ids"] = True
            self._added.add("token_ids")
        if self._gateway.wants_logprobs and "logprobs" not in request and not request.get("stream"):
            request["logprobs"] = True
            self._added.add("logprobs")
        if self._added:
            self.body = json.dumps(request).encode()

    def _event(self, offset: int, kind: EventKind, payload: Fields, complete: bool) -> None:
        if self._link is None:
            return
        task, attempt, first = self._link
        parent = event_id(attempt, first) if offset else None
        self._capture.event(task, attempt, first + offset, kind, payload, parent, complete)

    def _respond(self, started: float, payload: Fields, complete: bool) -> None:
        if not self._done:
            self._done = True
            payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            self._event(1, EventKind.MODEL_RESPONSE, payload, complete)

    def whole(self, status: int, body: bytes, started: float) -> bytes:
        """Record a complete reply. Returns what the caller should get."""
        try:
            reply = json.loads(body)
            choice, usage = reply["choices"][0], reply.get("usage") or {}
            message = choice["message"]
            payload: Fields = {
                # Hidden reasoning comes in a field of its own, which is never copied.
                "text": message.get("content") or "",
                "tool_calls": [
                    {
                        "id": c.get("id"),
                        "name": c["function"]["name"],
                        "arguments": c["function"]["arguments"],
                    }
                    for c in message.get("tool_calls") or []
                ],
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }
            if self._gateway.wants_tokens and choice.get("token_ids") is not None:
                payload["token_ids"] = choice["token_ids"]
                payload["prompt_token_ids"] = reply.get("prompt_token_ids")
            scored = (choice.get("logprobs") or {}).get("content")
            if self._gateway.wants_logprobs and scored is not None:
                payload["logprobs"] = [entry["logprob"] for entry in scored]
            self._respond(started, payload, complete=status == 200)
            if self._added:
                if "token_ids" in self._added:
                    reply.pop("prompt_token_ids", None)
                    choice.pop("token_ids", None)
                if "logprobs" in self._added:
                    choice.pop("logprobs", None)
                return json.dumps(reply).encode()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self._respond(started, {"finish_reason": f"http_{status}"}, complete=False)
        return body

    def line(self, line: bytes) -> bytes:
        """Take note of one line of a stream. Returns what the caller should get."""
        if not line.startswith(b"data:"):
            return line
        data = line[5:].strip()
        if data == b"[DONE]":
            self._ended = True
            return line
        try:
            part = json.loads(data)
            if self._gateway.wants_tokens:
                self._prompt_ids = part.get("prompt_token_ids") or self._prompt_ids
                for choice in part.get("choices") or []:
                    self._reply_ids += choice.get("token_ids") or []
            self._usage = part.get("usage") or self._usage
            for choice in part.get("choices") or []:
                self._reason = choice.get("finish_reason") or self._reason
                delta = choice.get("delta") or {}
                self._text.append(delta.get("content") or "")
                for call in delta.get("tool_calls") or []:
                    empty: dict[str, str] = {"id": "", "name": "", "arguments": ""}
                    known = self._calls.setdefault(call["index"], empty)
                    known["id"] = call.get("id") or known["id"]
                    for name in ("name", "arguments"):
                        known[name] += (call.get("function") or {}).get(name) or ""
            if "token_ids" in self._added:
                held = "prompt_token_ids" in part
                part.pop("prompt_token_ids", None)
                for choice in part.get("choices") or []:
                    held |= "token_ids" in choice
                    choice.pop("token_ids", None)
                if held:
                    return b"data: " + json.dumps(part).encode() + b"\n"
        except (ValueError, KeyError, TypeError, AttributeError):
            self._capture.collector.count("unreadable_stream_parts")
        return line

    def finish(self, started: float) -> None:
        """A stream without its closing mark was cut short, and is recorded as partial."""
        payload: Fields = {
            "text": "".join(self._text),
            "tool_calls": [dict(self._calls[index]) for index in sorted(self._calls)],
            "finish_reason": self._reason,
            "prompt_tokens": self._usage.get("prompt_tokens"),
            "completion_tokens": self._usage.get("completion_tokens"),
        }
        if self._prompt_ids is not None:
            payload["token_ids"] = list(self._reply_ids)
            payload["prompt_token_ids"] = list(self._prompt_ids)
        self._respond(started, payload, complete=self._ended and self._reason is not None)

    def broken(self, started: float) -> None:
        self._ended = False
        self.finish(started)
