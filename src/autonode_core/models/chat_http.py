"""The server's side of the chat protocol that agents speak. Who answers is up to the subclass."""

import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from autonode_core.models.engine import CHAT, EngineError, Generation, Message

MAXIMUM_BODY = 64 * 1024 * 1024


class Refused(Exception):
    """The caller asked for something that it cannot have. Asking again does not help."""


class ChatHTTP(ThreadingHTTPServer):
    daemon_threads = True
    # Python's own 5 makes callers wait a second or more when many connect at once.
    request_queue_size = 128

    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, _Handler)

    def answer(
        self, messages: list[Message], tools: list[dict[str, Any]], headers: Any
    ) -> Generation:
        raise NotImplementedError


class _Handler(BaseHTTPRequestHandler):
    server: ChatHTTP
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._send(200 if self.path == "/health" else 404, {})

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
        if self.path != CHAT:
            self._send(404, {"error": "not found"})
            return
        try:
            asked = json.loads(body)
            messages, tools = list(asked["messages"]), list(asked.get("tools") or [])
        except (ValueError, KeyError, TypeError, AttributeError):
            self._send(400, {"error": "not a chat request"})
            return
        try:
            said = self.server.answer(messages, tools, self.headers)
        except Refused as problem:
            self._send(400, {"error": str(problem)})
            return
        except EngineError as error:
            self._send(503, {"error": error.code})
            return
        exact = asked.get("return_token_ids") is True
        if asked.get("stream"):
            self._stream(said, exact)
        else:
            self._send(200, _reply(said, exact))

    def _stream(self, said: Generation, exact: bool) -> None:
        """Everything in one part. The caller asked for the format, not for the speed."""
        reply = _reply(said, exact)
        [choice] = reply["choices"]
        begun = {"index": 0, "delta": choice["message"], "finish_reason": None}
        first: dict[str, Any] = {"choices": [begun]}
        if "token_ids" in choice:
            begun["token_ids"] = choice["token_ids"]
            first["prompt_token_ids"] = reply["prompt_token_ids"]
        last = {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
        parts = first, {"choices": [last]}, {"choices": [], "usage": reply["usage"]}
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for part in parts:
            about = {"id": "chat", "object": "chat.completion.chunk", "created": 0, "model": "m"}
            self.wfile.write(f"data: {json.dumps({**about, **part})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def _send(self, status: int, value: dict[str, Any]) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


def _reply(said: Generation, exact: bool) -> dict[str, Any]:
    calls = [
        {
            "index": number,
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        for number, (name, arguments) in enumerate(said.calls)
    ]
    message: dict[str, Any] = {"role": "assistant", "content": said.text}
    if calls:
        message["tool_calls"] = calls
    choice = {"index": 0, "message": message, "finish_reason": said.finish_reason}
    reply = {
        # Clients of other makers check that these are there.
        "id": f"chat-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [choice],
        "usage": {
            "prompt_tokens": said.prompt_tokens,
            "completion_tokens": said.completion_tokens,
            "total_tokens": said.prompt_tokens + said.completion_tokens,
        },
    }
    if exact and said.prompt_ids is not None and said.reply_ids is not None:
        choice["token_ids"] = list(said.reply_ids)
        reply["prompt_token_ids"] = list(said.prompt_ids)
    return reply
