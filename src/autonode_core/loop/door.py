"""A web address that answers like a model server, with whichever model is in use.

Put a capture.Gateway in front of it to record what it says. Like the gateway it has no login of
its own, so run it on a trusted network.
"""

import json
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from autonode_core.capture.observer import TASK
from autonode_core.loop.router import Router
from autonode_core.models import Decoding, EngineError, Generation
from autonode_core.models.engine import CHAT

MAXIMUM_BODY = 64 * 1024 * 1024


class Door(ThreadingHTTPServer):
    daemon_threads = True
    # Python's own 5 makes callers wait a second or more when many connect at once.
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], router: Router, decoding: Decoding) -> None:
        """decoding is the one that was tested. What callers ask for instead is ignored."""
        self.router, self.decoding = router, decoding
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: Door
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
        # Without a task nobody can say later how the request went, but it still gets an answer.
        unit = self.headers.get(TASK) or f"unlinked-{uuid.uuid4().hex}"
        try:
            said = self.server.router.engine_for(unit).generate(
                messages, tools, self.server.decoding
            )
        except EngineError as error:
            self._send(503, {"error": error.code})
            return
        if asked.get("stream"):
            self._stream(said)
        else:
            self._send(200, _reply(said))

    def _stream(self, said: Generation) -> None:
        """Everything in one part. The caller asked for the format, not for the speed."""
        reply = _reply(said)
        [choice] = reply["choices"]
        first = {"choices": [{"index": 0, "delta": choice["message"], "finish_reason": None}]}
        last = {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
        parts = first, {"choices": [last]}, {"choices": [], "usage": reply["usage"]}
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for part in parts:
            self.wfile.write(f"data: {json.dumps(part)}\n\n".encode())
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


def _reply(said: Generation) -> dict[str, Any]:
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
    return {
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": said.finish_reason}],
        "usage": {
            "prompt_tokens": said.prompt_tokens,
            "completion_tokens": said.completion_tokens,
            "total_tokens": said.prompt_tokens + said.completion_tokens,
        },
    }
