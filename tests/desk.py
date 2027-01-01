"""A small helpdesk that runs as a service of its own, with its own database, log and clock.

It shares no code with the simulator, so the two can be compared.
"""

import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from test_models import ScriptedModel

from autonode_core.environments import Case, Fault
from autonode_core.models import Decoding

# Half of it is how long a tool may take, which a busy computer needs.
STALL = 1.6


class _Base(BaseHTTPRequestHandler):
    server: Any

    def body(self) -> Any:
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def answer(self, status: int, value: Any) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


class Desk(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, cases: list[Case]) -> None:
        super().__init__(("127.0.0.1", 0), _DeskHandler)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.executescript(
            "CREATE TABLE people (id TEXT PRIMARY KEY, name TEXT, office TEXT, phone TEXT);"
            "CREATE TABLE orders (n INTEGER PRIMARY KEY, person TEXT, item TEXT);"
            "CREATE TABLE requests (id TEXT PRIMARY KEY, person TEXT, message TEXT, status TEXT);"
            "CREATE TABLE log (n INTEGER PRIMARY KEY, request TEXT, tool TEXT, arguments TEXT);"
        )
        # The first call of a tool for a request stalls, before or after it did its work.
        self.stalls: dict[tuple[str, str], Fault] = {}
        for case in cases:
            state: Any = case.initial_state
            for key, person in state["people"].items():
                if self.person(key) is not None:
                    continue
                self.db.execute(
                    "INSERT INTO people VALUES (?, ?, ?, ?)",
                    (key, person["name"], person["office"], person["phone"]),
                )
                for item in person["orders"]:
                    self.db.execute("INSERT INTO orders (person, item) VALUES (?, ?)", (key, item))
            for key, request in state["requests"].items():
                values = (key, request["person_id"], request["message"], request["status"])
                self.db.execute("INSERT INTO requests VALUES (?, ?, ?, ?)", values)
                self.stalls |= {(key, tool): fault for tool, fault in case.faults.items()}

    def person(self, key: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM people WHERE id = ?", (key,)).fetchone()
        if row is None:
            return None
        items = self.db.execute("SELECT item FROM orders WHERE person = ? ORDER BY n", (key,))
        return {
            "name": row[1],
            "office": row[2],
            "phone": row[3],
            "orders": [item for (item,) in items],
        }

    def request_row(self, key: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM requests WHERE id = ?", (key,)).fetchone()
        return row and {"person_id": row[1], "message": row[2], "status": row[3]}

    def run(self, request: str, tool: str, a: dict[str, Any]) -> tuple[int, Any]:
        with self.lock:
            missing = (404, {"error": f"no such entry: {a.get('person_id') or a['request_id']}"})
            if "person_id" in a and self.person(a["person_id"]) is None:
                return missing
            if "request_id" in a and self.request_row(a["request_id"]) is None:
                return missing
            result: Any
            match tool:
                case "look_up_request":
                    return 200, self.request_row(a["request_id"])
                case "look_up_record":
                    return 200, self.person(a["person_id"])
                case "update_record":
                    assert a["field"] in ("office", "phone")
                    self.db.execute(
                        f"UPDATE people SET {a['field']} = ? WHERE id = ?",
                        (a["value"], a["person_id"]),
                    )
                    result = {"updated": a["field"]}
                case "order_item":
                    values = (a["person_id"], a["item"])
                    self.db.execute("INSERT INTO orders (person, item) VALUES (?, ?)", values)
                    result = {"ordered": a["item"]}
                case "close_request":
                    if self.request_row(a["request_id"])["status"] != "open":  # type: ignore[index]
                        return 409, {"error": "the request is already closed"}
                    values = (a["resolution"], a["request_id"])
                    self.db.execute("UPDATE requests SET status = ? WHERE id = ?", values)
                    result = {"closed": a["request_id"]}
                case _:
                    return 404, {"error": "no such tool"}
            self.db.execute(
                "INSERT INTO log (request, tool, arguments) VALUES (?, ?, ?)",
                (request, tool, json.dumps(a)),
            )
            return 200, result


class _DeskHandler(_Base):
    def do_POST(self) -> None:
        body = self.body()
        request, tool = body["request"], self.path.strip("/")
        stall = self.server.stalls.pop((request, tool), None)
        if stall is Fault.TIMEOUT_BEFORE_EFFECT:
            time.sleep(STALL)
            return
        status, value = self.server.run(request, tool, body["arguments"])
        if stall is Fault.TIMEOUT_AFTER_EFFECT:
            time.sleep(STALL)
            return
        self.answer(status, value)


class ToolRefused(Exception):
    pass


def call_desk(url: str, request: str, tool: str, arguments: dict[str, Any]) -> Any:
    """What a customer's application does: it knows nothing of the capture."""
    data = json.dumps({"request": request, "arguments": arguments}).encode()
    asked = urllib.request.Request(f"{url}/{tool}", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(asked, timeout=STALL / 2) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ToolRefused(json.load(error)["error"]) from None
    except urllib.error.URLError as error:
        # How a time-out looks while still connecting.
        raise (error.reason if isinstance(error.reason, TimeoutError) else error) from None


class ModelServer(ThreadingHTTPServer):
    """Answers as a scripted agent would, in the format of a real model server."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, agent: Any) -> None:
        super().__init__(("127.0.0.1", 0), _ModelHandler)
        self.model = ScriptedModel(agent)
        self.received: list[tuple[dict[str, str], dict[str, Any]]] = []
        self.fail = 0
        self.cut_stream = False


class _ModelHandler(_Base):
    def do_GET(self) -> None:
        self.answer(200, {"path": self.path})

    def do_POST(self) -> None:
        body = self.body()
        self.server.received.append((dict(self.headers), body))
        if self.server.fail:
            self.answer(self.server.fail, {"error": "busy"})
            return
        said = self.server.model.generate(body["messages"], body.get("tools", []), Decoding())
        calls = [
            {"index": i, "id": "c", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(said.calls)
        ]
        usage = {"prompt_tokens": 5, "completion_tokens": 3}
        message = {"content": said.text, "tool_calls": calls, "reasoning_content": "hidden thought"}
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            parts: list[Any] = [
                {"choices": [{"delta": {"content": c}, "finish_reason": None}]} for c in said.text
            ]
            parts.append({"choices": [{"delta": {"tool_calls": calls}, "finish_reason": None}]})
            if not self.server.cut_stream:
                parts.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                parts.append({"choices": [], "usage": usage})
            for part in parts:
                self.wfile.write(f"data: {json.dumps(part)}\n\n".encode())
            if not self.server.cut_stream:
                self.wfile.write(b"data: [DONE]\n\n")
            return
        choice: dict[str, Any] = {"message": message, "finish_reason": "stop"}
        reply: dict[str, Any] = {"choices": [choice], "usage": usage}
        if body.get("return_token_ids"):
            choice["token_ids"], reply["prompt_token_ids"] = [7, 8, 9], [1, 2, 3, 4, 5]
        if body.get("logprobs"):
            choice["logprobs"] = {"content": [{"token": "x", "logprob": -0.5}] * 3}
        self.answer(200, reply)


@contextmanager
def running(server: ThreadingHTTPServer) -> Iterator[str]:
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
