"""The guard as a service between an agent and a customer's systems.

Run it where the agent cannot go around it: the systems must accept changes from this service only.
It makes no decision about who somebody is. The customer's login does, through the login function.
"""

import json
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from autonode_core.environments.simulator import ToolResult, ToolStatus
from autonode_core.errors import AutoNodeError, ContractError, PolicyViolation
from autonode_core.guard.gate import Gate
from autonode_core.guard.rules import Caller
from autonode_core.workflows.spec import TaskSpec

MAXIMUM_BODY = 1024 * 1024


class GuardServer(ThreadingHTTPServer):
    """POST /call with {"request_id", "tool", "arguments"} carries out one call. For approvers,
    GET /approvals lists what waits and POST /approvals with {"key", "approve"} decides."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        spec: TaskSpec,
        gate: Gate,
        login: Callable[[Mapping[str, str]], Caller | None],
    ) -> None:
        """login turns the headers of a request, such as a signed token, into the caller. It has to
        check them, and return None for anything it cannot verify."""
        gate.permissions.check(spec)
        self.spec, self.gate, self.login = spec, gate, login
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: GuardServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._serve(None)

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAXIMUM_BODY:
            self.close_connection = True
            self._send(413, {"error": "too_large"})
            return
        try:
            asked = json.loads(self.rfile.read(int(length)))
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            self._send(400, {"error": "not_an_object"})
            return
        self._serve(asked)

    def _serve(self, asked: dict[str, Any] | None) -> None:
        caller = self.server.login(dict(self.headers.items()))
        if caller is None:
            self._send(401, {"error": "unknown_caller"})
            return
        try:
            match self.path, asked:
                case "/call", dict():
                    self._send(200, self._call(caller, asked).model_dump(mode="json"))
                case "/approvals", None:
                    self._send(200, {"waiting": self._waiting(caller)})
                case "/approvals", dict():
                    key, approve = asked.get("key"), asked.get("approve")
                    if not isinstance(key, str) or not isinstance(approve, bool):
                        raise ContractError("invalid_answer", "name the key, and approve or not")
                    self.server.gate.answer(key, caller, approve)
                    self._send(200, {})
                case _:
                    self._send(404, {"error": "not_found"})
        except AutoNodeError as problem:
            denied = isinstance(problem, PolicyViolation)
            told = {"error": problem.code, "message": problem.message}
            self._send(403 if denied else 400, told)

    def _call(self, caller: Caller, asked: dict[str, Any]) -> ToolResult:
        request, tool = asked.get("request_id"), asked.get("tool")
        arguments = asked.get("arguments", {})
        if not (isinstance(request, str) and request and isinstance(tool, str)):
            raise ContractError("invalid_call", "name the request and the tool")
        if not isinstance(arguments, dict):
            raise ContractError("invalid_call", "the arguments have to be an object")
        try:
            self.server.spec.check_action(tool, arguments)
        except ContractError as invalid:
            return ToolResult(status=ToolStatus.INVALID, result=str(invalid))
        try:
            return self.server.gate.call(request, caller, tool, arguments)[0]
        except Exception:
            # Whatever happened, the agent must not take it for a refusal and think nothing was
            # done. The gate has noted that it does not know.
            return ToolResult(status=ToolStatus.TIMEOUT)

    def _waiting(self, caller: Caller) -> list[dict[str, Any]]:
        if not set(caller.roles) & set(self.server.gate.permissions.approvers):
            raise PolicyViolation("not_an_approver", "only approvers can see this")
        return [one.model_dump(mode="json") for one in self.server.gate.memory.waiting()]

    def _send(self, status: int, value: dict[str, Any]) -> None:
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass
