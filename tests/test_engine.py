"""The engine against a small server that can stream, stall and break."""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from autonode_core.models import (
    ChatServer,
    Decoding,
    EngineError,
    Generation,
    generate_batch,
    probe,
)

HELLO: Any = [{"role": "user", "content": "hi"}]
USAGE = {"prompt_tokens": 3, "completion_tokens": 2}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    received: list[tuple[str, dict[str, Any]]]
    chunks: list[Any]
    endless = False
    dropped: threading.Event
    routes: dict[str, Any]


class Handler(BaseHTTPRequestHandler):
    server: Server

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append((self.path, body))
        self.send_response(200)
        self.end_headers()
        if not body.get("stream"):
            answer = self.server.routes[self.path]
            self.wfile.write(json.dumps(answer(body) if callable(answer) else answer).encode())
            return
        for chunk in self.server.chunks:
            line = chunk if isinstance(chunk, str) else json.dumps(chunk)
            self.wfile.write(f"data: {line}\n\n".encode())
        try:
            while self.server.endless:
                self.wfile.write(f"data: {json.dumps(delta(content='more '))}\n\n".encode())
                time.sleep(0.01)
        except OSError:
            self.server.dropped.set()

    def log_message(self, *args: Any) -> None:
        pass


def delta(reason: str | None = None, **content: Any) -> dict[str, Any]:
    return {"choices": [{"delta": content, "finish_reason": reason}]}


def message(content: str = "", **extra: Any) -> dict[str, Any]:
    choice = {"message": {"content": content}, "finish_reason": "stop", **extra}
    return {"choices": [choice], "usage": USAGE}


@pytest.fixture
def server() -> Iterator[Server]:
    running = Server(("127.0.0.1", 0), Handler)
    running.received, running.chunks, running.routes = [], [], {}
    running.dropped = threading.Event()
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.shutdown()
    running.server_close()


def engine(server: Server) -> ChatServer:
    return ChatServer(f"http://127.0.0.1:{server.server_port}", "base", (7,), 5)


def test_a_streamed_reply_ends_with_the_whole_reply(server: Server) -> None:
    def call(**function: str) -> list[dict[str, Any]]:
        return [{"index": 0, "function": function}]

    server.chunks = [
        delta(content="Hel"),
        delta(content="lo"),
        delta(tool_calls=call(name="look", arguments="")),
        delta(tool_calls=call(arguments='{"a"')),
        delta(tool_calls=call(arguments=": 1}")),
        delta(reason="tool_calls"),
        {"choices": [], "usage": USAGE},
        "[DONE]",
    ]
    *pieces, last = engine(server).stream(HELLO, [], Decoding(max_tokens=9))
    assert pieces == ["Hel", "lo"]
    assert isinstance(last, Generation)
    assert (last.text, last.calls) == ("Hello", (("look", '{"a": 1}'),))
    assert (last.finish_reason, last.prompt_tokens, last.completion_tokens) == ("tool_calls", 3, 2)
    sent = server.received[0][1]
    assert sent["max_tokens"] == 9 and sent["stop_token_ids"] == [7]


@pytest.mark.parametrize(
    ("chunks", "code"),
    [
        ([delta(content="Hel")], "engine_unavailable"),
        ([delta(content="Hel"), "[DONE]"], "engine_unavailable"),
        ([{"error": {"message": "out of memory"}}], "engine_refused"),
        (["{broken"], "engine_reply_invalid"),
    ],
)
def test_a_cut_off_stream_is_never_taken_for_a_short_answer(
    server: Server, chunks: list[Any], code: str
) -> None:
    server.chunks = chunks
    with pytest.raises(EngineError) as caught:
        list(engine(server).stream(HELLO, [], Decoding()))
    assert caught.value.code == code


def test_closing_a_stream_stops_the_servers_work(server: Server) -> None:
    server.endless = True
    stream = engine(server).stream(HELLO, [], Decoding())
    assert next(stream) == "more "
    stream.close()  # type: ignore[attr-defined]
    assert server.dropped.wait(5)


def test_a_batch_keeps_its_order(server: Server) -> None:
    def echo(body: dict[str, Any]) -> dict[str, Any]:
        number = int(body["messages"][0]["content"])
        time.sleep(0.02 * (5 - number % 5))
        return message(str(number))

    server.routes["/v1/chat/completions"] = echo
    requests: Any = [([{"role": "user", "content": str(n)}], []) for n in range(20)]
    replies = generate_batch(engine(server), requests, Decoding(), parallel=8)
    assert [reply.text for reply in replies] == [str(n) for n in range(20)]


def test_switching_to_an_adapter_leaves_the_base_alone(server: Server) -> None:
    server.routes["/v1/chat/completions"] = lambda body: message(body["model"])
    base = engine(server)
    adapter = base.for_model("customer-a")
    said = [e.generate(HELLO, [], Decoding()).text for e in (base, adapter, base)]
    assert said == ["base", "customer-a", "base"]
    assert all(body["stop_token_ids"] == [7] for _, body in server.received)


def chat(body: dict[str, Any]) -> dict[str, Any]:
    """A server that can do everything the probes ask about."""
    if "tools" in body:
        function = {"name": "get_weather", "arguments": '{"city": "Kuwait City"}'}
        reply = message()
        reply["choices"][0]["message"]["tool_calls"] = [{"function": function}]
        return reply
    if "structured_outputs" in body:
        return message("violet")
    entry = {"logprob": -0.5}
    return {
        **message("x", token_ids=[8, 9], logprobs={"content": [entry] * 2}),
        "prompt_token_ids": [1],
    }


def test_probes_report_what_really_works(server: Server) -> None:
    server.routes = {"/v1/chat/completions": chat, "/tokenize": {"tokens": [1, 2, 3]}}
    found = probe(engine(server), "base", [1, 2, 3])
    assert len(found) == 5 and all(c.available for c in found.values()), found


def test_probes_are_not_fooled_by_a_server_that_ignores_them(server: Server) -> None:
    server.routes = {
        "/v1/chat/completions": message("Sunny, I think."),
        "/tokenize": {"tokens": [1, 2, 4]},
    }
    found = probe(engine(server), "base", [1, 2, 3])
    assert len(found) == 5 and not any(c.available for c in found.values()), found
