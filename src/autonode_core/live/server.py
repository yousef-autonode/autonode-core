"""Serves what a run is doing to the people who watch it, and nothing that changes anything.

It holds people's requests, so it opens on this computer only unless told otherwise, and only with
a code. What models write is data: it leaves here as JSON, never as part of a page.
"""

import json
import secrets
import threading
from collections.abc import Callable, Mapping
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from autonode_core.errors import ContractError
from autonode_core.live.view import View

_KINDS = {
    "html": "text/html",
    "css": "text/css",
    "js": "text/javascript",
    "woff2": "font/woff2",
    "txt": "text/plain",
}
_HERE = ("127.0.0.1", "localhost", "::1")
# A page's files, each with its type. All are part of Core, so nothing comes from the internet.
Files = Mapping[str, tuple[str, bytes]]


def page() -> Files:
    found = {}
    for file in files("autonode_core.live").joinpath("page").iterdir():
        found[file.name] = _KINDS[file.name.rsplit(".", 1)[-1]], file.read_bytes()
    return {**found, "": found["index.html"]}


class Watching(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        view: View,
        shown: Files | None = None,
        behind_https: bool = False,
        make_code: Callable[[], str] = lambda: secrets.token_urlsafe(24),
    ) -> None:
        """behind_https says that another server in front adds HTTPS. Without it nobody outside
        this computer gets in."""
        if address[0] not in _HERE and not behind_https:
            raise ContractError(
                "not_private", "other computers may only connect through a server with HTTPS"
            )
        self.view, self.secure = view, behind_https
        self.files = page() if shown is None else shown
        self.code, self.visit = make_code(), secrets.token_urlsafe(32)
        self._used, self._door = False, threading.Lock()
        super().__init__(address, _Handler)

    @property
    def link(self) -> str:
        """Lets in whoever opens it first, so it is for the person who started this only."""
        return f"http://127.0.0.1:{self.server_address[1]}/?code={self.code}"

    def admit(self, code: str) -> bool:
        """Only once. A link stays in a browser's history, and must not stay a key."""
        with self._door:
            right = not self._used and secrets.compare_digest(code.encode(), self.code.encode())
            self._used |= right
            return right


class _Handler(BaseHTTPRequestHandler):
    server: Watching

    def do_GET(self) -> None:
        asked = urlsplit(self.path)
        code = parse_qs(asked.query).get("code", [""])[0]
        if code and self._known():
            self._send(303, "text/plain", b"", {"Location": "/"})
            return
        if code and self.server.admit(code):
            secure = "; Secure" if self.server.secure else ""
            # The name holds the port, because all ports of one computer share their cookies.
            name = f"{self._cookie}={self.server.visit}"
            cookie = f"{name}; HttpOnly; SameSite=Strict; Path=/{secure}"
            self._send(303, "text/plain", b"", {"Location": "/", "Set-Cookie": cookie})
            return
        if not self._known():
            self._send(403, "text/plain", b"Open the link that was printed at the start.")
            return
        match asked.path.strip("/").split("/"):
            case ["runs"]:
                self._tell(self.server.view.runs())
            case ["runs", cycle]:
                found = self.server.view.run(unquote(cycle))
                self._tell(found, 200 if found else 404)
            case parts:
                shown = self.server.files.get("/".join(parts))
                if shown is None:
                    self._send(404, "text/plain", b"There is no such page.")
                else:
                    self._send(200, *shown)

    @property
    def _cookie(self) -> str:
        return f"watching{self.server.server_address[1]}"

    def _known(self) -> bool:
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get(self._cookie)
        return cookie is not None and secrets.compare_digest(
            cookie.value.encode(), self.server.visit.encode()
        )

    def _tell(self, found: Any, status: int = 200) -> None:
        self._send(status, "application/json", json.dumps(found).encode())

    def _send(
        self, status: int, kind: str, data: bytes, headers: Mapping[str, str] | None = None
    ) -> None:
        self.send_response(status)
        for name, value in {
            **(headers or {}),
            "Content-Type": f"{kind}; charset=utf-8" if kind.startswith("text/") else kind,
            "Content-Length": str(len(data)),
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; connect-src 'self'; "
            "script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
            "form-action 'none'; frame-ancestors 'none'; base-uri 'none'",
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        # The link with the code would be in it.
        pass
