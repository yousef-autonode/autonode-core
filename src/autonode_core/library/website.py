"""The pages on which experts answer questions and approvers check what was said.

Plain forms, which work in any browser and need nothing from the internet. Run it inside the
customer's network, behind a server that adds HTTPS.
"""

import secrets
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from html import escape
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from autonode_core.contracts.expertise import Change, Expertise, Form, Hindsight, Status
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.library.interview import Ask, Question, Talk, written
from autonode_core.library.interviews import Interviews, open_questions, settle
from autonode_core.library.people import People, Person
from autonode_core.library.shelf import declare, items
from autonode_core.store import Session
from autonode_core.store.standing import Item

MAXIMUM_BODY = 1024 * 1024
# After this long without a click, a person signs in again.
IDLE_SECONDS = 4 * 3600

_STYLE = """
body{font:17px/1.5 system-ui,sans-serif;max-width:44rem;margin:2rem auto;padding:0 1rem;
color:#1d1d1f;background:#fff}h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}
textarea,input[type=text],input[type=password]{width:100%;box-sizing:border-box;font:inherit;
padding:.5rem;border:1px solid #888;border-radius:6px}textarea{min-height:7rem}
button{font:inherit;padding:.5rem 1rem;border-radius:6px;border:1px solid #1d4ed8;
background:#1d4ed8;color:#fff;cursor:pointer;margin:.5rem .5rem 0 0}
button.quiet{background:#fff;color:#1d4ed8}label.pick{display:block;padding:.35rem 0}
.help{color:#555}.problem{color:#a30000;font-weight:600}
.card{border:1px solid #bbb;border-radius:8px;padding:.75rem 1rem;margin:1rem 0}
dt{font-weight:600;margin-top:.5rem}dd{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
"""

_FORMS = {
    Form.DECISION: "Decision",
    Form.RULE: "Rule",
    Form.EXCEPTION: "Exception",
    Form.COMPARISON: "Better and worse",
    Form.MISTAKE: "Mistake to avoid",
    Form.FACT: "Fact to look up",
    Form.OPEN_QUESTION: "Open question",
}
_STEPS = {
    "It is correct": Status.VERIFIED,
    "Approve it for use": Status.APPROVED,
    "I have doubts": Status.DISPUTED,
    "It is wrong": Status.WITHDRAWN,
}


@dataclass
class _Visit:
    person: Person
    # Sent with every form, so that no other website can act in this person's name.
    token: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    seen: float = field(default_factory=time.monotonic)


class Website(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        interviews: Interviews,
        people: People,
        approver: Callable[[str], Session],
        secure: bool = True,
    ) -> None:
        """approver opens the ledger for a person by name. secure=False is for trying it out
        without HTTPS on one computer."""
        self.interviews, self.people, self.approver = interviews, people, approver
        self.secure = secure
        self.visits: dict[str, _Visit] = {}
        self.lock = threading.RLock()
        super().__init__(address, _Handler)


class _Moved(Exception):
    """The next page to go to."""


class _Handler(BaseHTTPRequestHandler):
    server: Website

    def do_GET(self) -> None:
        self._serve({})

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAXIMUM_BODY:
            self.close_connection = True
            self.send_error(413)
            return
        body = self.rfile.read(int(length)).decode("utf-8", "replace")
        self._serve(parse_qs(body, keep_blank_values=True))

    def _serve(self, form: dict[str, list[str]]) -> None:
        path = urlsplit(self.path).path
        # Only for the list of visits. Conversations and the ledger look after themselves, so one
        # slow page does not hold up the others.
        with self.server.lock:
            visit = self._visit()
        try:
            if self.command == "POST" and path == "/enter":
                self._enter(_one(form, "code"))
            if visit is None:
                self._page(200 if path == "/" else 403, "Sign in", _SIGN_IN)
                return
            if self.command == "POST":
                if not secrets.compare_digest(_one(form, "token"), visit.token):
                    self._page(403, "Please try again", "<p>This page was too old.</p>")
                    return
                self._act(path, form, visit)
            else:
                self._show(path, visit)
        except _Moved as to:
            self._send(303, b"", {"Location": str(to)})
        except AutoNodeError as problem:
            told = escape(problem.message)
            back = escape(path if path.startswith("/talk/") else "/")
            text = f'<p class="problem">{told}</p><p><a href="{back}">Back</a></p>'
            self._page(409, "That did not work", text)

    def _visit(self) -> _Visit | None:
        now, visits = time.monotonic(), self.server.visits
        for name in [n for n, one in visits.items() if now - one.seen > IDLE_SECONDS]:
            del visits[name]
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get("visit")
        visit = visits.get(cookie.value) if cookie else None
        # Somebody who was removed, or got a new code, is out at once.
        if visit and self.server.people.all().get(visit.person.name) != visit.person:
            return None
        if visit:
            visit.seen = now
        return visit

    def _enter(self, code: str) -> None:
        person = self.server.people.find(code)
        if person is None:
            raise ContractError("unknown_code", "This code is not known. Please check it.")
        name = secrets.token_urlsafe(32)
        with self.server.lock:
            self.server.visits[name] = _Visit(person)
        secure = "; Secure" if self.server.secure else ""
        cookie = f"visit={name}; HttpOnly; SameSite=Strict; Path=/{secure}"
        self._send(303, b"", {"Location": "/", "Set-Cookie": cookie})

    # What a person does

    def _act(self, path: str, form: dict[str, list[str]], visit: _Visit) -> None:
        talks, who = self.server.interviews, visit.person.name
        match path.strip("/").split("/"):
            case ["leave"]:
                with self.server.lock:
                    for name in [n for n, one in self.server.visits.items() if one is visit]:
                        del self.server.visits[name]
            case ["new"]:
                request = _one(form, "request").strip() or None
                raise _Moved(f"/talk/{talks.about_a_decision(who, request)}")
            case ["second", name]:
                raise _Moved(f"/talk/{talks.second_opinion(who, name)}")
            case ["talk", name]:
                question = talks.ask(name, who)
                given: Any = form.get("answer", [])
                if question is None or question.ask is not Ask.SEVERAL:
                    given = _one(form, "answer")
                number = _one(form, "number")
                talks.answer(name, who, given, int(number) if number.isdigit() else -1)
                raise _Moved(f"/talk/{name}")
            case ["talk", name, "back"]:
                talks.back(name, who)
                raise _Moved(f"/talk/{name}")
            case ["talk", name, "finish"]:
                talks.finish(name, who)
                self._page(200, "Thank you", _THANKS)
                return
            case ["talk", name, "drop"]:
                talks.drop(name, who)
            case ["library", name]:
                status = _STEPS.get(_one(form, "step"))
                reason = _one(form, "reason").strip()
                if status is None or not reason:
                    raise ContractError("unreadable_answer", "Please say why, in a few words.")
                wrong = Change.WRONG if status is Status.WITHDRAWN else None
                declare(self._approver(visit), name, status, reason, wrong)
                raise _Moved("/library")
            case ["settle", name]:
                reason = _one(form, "reason").strip()
                if not reason:
                    raise ContractError("unreadable_answer", "Please say why, in a few words.")
                settle(self._approver(visit), name, form.get("holds", []), reason)
                raise _Moved("/library")
            case _:
                raise ContractError("no_such_page", "There is no such page.")
        raise _Moved("/")

    def _approver(self, visit: _Visit) -> Session:
        if not visit.person.approves:
            raise ContractError("role_denied", "Only approvers can do this.")
        return self.server.approver(visit.person.name)

    # What a person sees

    def _show(self, path: str, visit: _Visit) -> None:
        match path.strip("/").split("/"):
            case [""]:
                self._page(200, "Your expertise", self._home(visit))
            case ["talk", name]:
                self._page(200, "A few questions", self._talk(name, visit))
            case ["library"]:
                self._page(200, "Check what was said", self._library(visit))
            case _:
                self._page(404, "Not found", "<p>There is no such page.</p>")

    def _home(self, visit: _Visit) -> str:
        talks, who = self.server.interviews, visit.person.name
        parts = [
            f"<p>Hello {escape(who)}.</p><h2>Tell us about a decision</h2>"
            '<p class="help">It takes about fifteen questions. You can stop at any time and go '
            "on later.</p>",
            _form(
                visit,
                "/new",
                '<label>Number of the request, if you have one<input type="text" name="request">'
                "</label><button>Begin</button>",
            ),
        ]
        names = {
            Talk.DECISION: "A decision",
            Talk.SECOND_OPINION: "A second opinion",
            Talk.COMPARISON: "Compare two answers",
            Talk.CASE: "Decide a case",
        }
        if found := talks.open_talks(who):
            parts.append("<h2>Waiting for you</h2><ul>")
            parts += [
                f'<li><a href="/talk/{name}">{names[one.setup.talk]}</a>, '
                f"{'begun' if one.author else 'new'}</li>"
                for name, one in found.items()
            ]
            parts.append("</ul>")
        if others := talks.for_second_opinion(who):
            parts.append("<h2>Other experts decided these. What would you do?</h2>")
            parts += [
                _form(visit, f"/second/{one.record_id}", f"<button>Case {number}</button>")
                for number, one in enumerate(others[:10], 1)
            ]
        if visit.person.approves:
            parts.append('<h2>Library</h2><p><a href="/library">Check what was said</a></p>')
        parts.append(_form(visit, "/leave", '<button class="quiet">Sign out</button>'))
        return "".join(parts)

    def _talk(self, name: str, visit: _Visit) -> str:
        talks, who = self.server.interviews, visit.person.name
        question, number = talks.ask(name, who), talks.number(name, who)
        back = _form(visit, f"/talk/{name}/back", '<button class="quiet">Back</button>')
        leave = '<p><a href="/">Stop here and go on later</a></p>'
        if question is not None:
            asked = _form(
                visit,
                f"/talk/{name}",
                f'<input type="hidden" name="number" value="{number}">{_field(question)}'
                "<button>Next</button>",
            )
            return asked + (back if number else "") + leave
        found = talks.gathered(name, who)
        assert found is not None
        said = "".join(_card(one) for one in found.expertise)
        if found.hindsight:
            said += _later(found.hindsight)
        done = _form(visit, f"/talk/{name}/finish", "<button>Yes, save it</button>")
        return f"<h2>Is this what you meant?</h2>{said}{done}{back}{leave}"

    def _library(self, visit: _Visit) -> str:
        session, parts = self._approver(visit), list[str]()
        later: dict[str, list[Hindsight]] = {}
        for said in session.all(Hindsight):
            later.setdefault(said.expertise_id, []).append(said)
        reason = '<label>Why?<input type="text" name="reason" dir="auto" required></label>'
        for question, sides in open_questions(session):
            holds = "".join(
                f'<label class="pick"><input type="checkbox" name="holds" '
                f'value="{escape(one.record_id)}"> {escape(one.expertise.author)}: '
                f"{escape(one.expertise.statement)}</label>"
                for one in sides
            )
            parts.append(
                _card(
                    question.expertise,
                    _form(
                        visit,
                        f"/settle/{question.record_id}",
                        f"{holds}{reason}<button>Settle it</button>",
                    ),
                )
            )
        waiting = [
            one
            for one in items(session).values()
            if one.status in (Status.CAPTURED, Status.VERIFIED)
            and one.expertise.form is not Form.OPEN_QUESTION
        ]
        for one in waiting:
            parts.append(
                _card(
                    one.expertise,
                    "".join(map(_later, later.get(one.record_id, [])))
                    + _form(visit, f"/library/{one.record_id}", reason + _steps(one)),
                )
            )
        return "".join(parts or ["<p>Nothing is waiting.</p>"]) + '<p><a href="/">Back</a></p>'

    def _page(self, status: int, title: str, body: str) -> None:
        page = (
            '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{_STYLE}</style></head>"
            f"<body><h1>{escape(title)}</h1>{body}</body></html>"
        )
        self._send(status, page.encode(), {"Content-Type": "text/html; charset=utf-8"})

    def _send(self, status: int, data: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        for name, value in {
            **headers,
            "Content-Length": str(len(data)),
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


_SIGN_IN = (
    '<form method="post" action="/enter"><label>Your code<input type="password" name="code" '
    'autocomplete="current-password" required></label><button>Sign in</button></form>'
)
_THANKS = (
    "<p>Your answers are saved. An approver looks at them before they are used.</p>"
    '<p><a href="/">Back to the start</a></p>'
)


def _one(form: dict[str, list[str]], name: str) -> str:
    return form.get(name, [""])[0]


def _form(visit: _Visit, action: str, inside: str) -> str:
    return (
        f'<form method="post" action="{escape(action)}">'
        f'<input type="hidden" name="token" value="{visit.token}">{inside}</form>'
    )


def _facts(told: Sequence[tuple[str, str]]) -> str:
    rows = "".join(f"<dt>{escape(k)}</dt><dd dir='auto'>{escape(v)}</dd>" for k, v in told if v)
    return f"<dl>{rows}</dl>"


def _field(question: Question) -> str:
    shown = f'<div class="card">{_facts(question.shown)}</div>' if question.shown else ""
    extra = f'<p class="help">{escape(question.help)}</p>' if question.help else ""
    head = f"{shown}<h2>{escape(question.text)}</h2>{extra}"
    if question.ask in (Ask.ONE, Ask.SEVERAL):
        kind = "radio" if question.ask is Ask.ONE else "checkbox"
        return head + "".join(
            f'<label class="pick"><input type="{kind}" name="answer" value="{escape(one)}"> '
            f"{escape(one)}</label>"
            for one in question.choices
        )
    return (
        f'{head}<textarea name="answer" dir="auto" aria-label="Your answer" autofocus>'
        f"{escape(question.filled)}</textarea>"
    )


def _card(one: Expertise, more: str = "") -> str:
    changed = "\n".join(
        f"{c.fact}: {written(c.after)}. {c.decision}"
        + (f" Up to {written(c.until)}." if c.until is not None else "")
        + (" And for everything beyond." if c.holds_beyond else "")
        if c.changes_the_decision
        else f"{c.fact}: no difference"
        for c in one.changed
    )
    told = [
        (_FORMS[one.form], one.statement),
        ("Instead of", one.rejected),
        ("Because", one.reason),
        ("What settled it", "\n".join(one.evidence)),
        ("If the facts were different", changed),
        ("Except", "\n".join(one.exceptions)),
        ("The case", one.case),
        ("What was known", "\n".join(f"{k}: {written(v)}" for k, v in one.known.items())),
        ("Rests on", " ".join([one.basis.replace("_", " "), one.policy_version or ""]).strip()),
        ("Who may decide", one.authority),
        ("How sure", one.confidence.replace("_", " ")),
        ("May be used to", ", ".join(sorted(use.replace("_", " ") for use in one.uses))),
        ("Said by", one.author),
    ]
    return f'<div class="card">{_facts(told)}{more}</div>'


def _later(one: Hindsight) -> str:
    return _facts([("Came out later, never used to teach", one.result)])


def _steps(item: Item) -> str:
    offered = [Status.VERIFIED, Status.DISPUTED, Status.WITHDRAWN]
    if item.status is Status.VERIFIED:
        offered[0] = Status.APPROVED
    return "".join(
        f'<button name="step" value="{text}"{"" if status is offered[0] else " class=quiet"}>'
        f"{text}</button>"
        for text, status in _STEPS.items()
        if status in offered
    )
