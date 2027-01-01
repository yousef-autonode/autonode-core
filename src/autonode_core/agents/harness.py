"""Runs an agent that somebody else built on a case, without changing it.

The agent gets two addresses: one that answers like a model server, and one for its tools, behind
which is the simulator. What it asks the model is kept word for word. The attempt itself goes
through the same runner as every other, with the same guard, faults and limits.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import JsonValue

from autonode_core.contracts.base import digest_of
from autonode_core.environments import (
    Action,
    AttemptResult,
    AttemptStatus,
    Case,
    Finish,
    Limits,
    Reply,
    Simulator,
    ToolCall,
    ToolResult,
    View,
    run_attempt,
)
from autonode_core.environments.runner import Listener
from autonode_core.errors import ContractError
from autonode_core.models.agent import opening_messages, plain_text, tool_definitions
from autonode_core.models.chat_http import ChatHTTP, Refused
from autonode_core.models.engine import Decoding, Engine, Generation, Message
from autonode_core.workflows import TaskSpec

# What an agent may ask the model for each step it may take, before it is going in circles.
ASKED_PER_STEP = 5
# An agent that does not even start, such as a container that fails, is tried this often.
TRIES, BETWEEN_TRIES = 3, 1.0
# How long one of several tools waits for the one that came before it last time.
PATIENCE = 5.0


class Harness(Protocol):
    """An agent of the customer's own: its prompts, its tools' wording and its way of working."""

    # Changes whenever anything in it does. Live work has to name the same one.
    version: str
    # How long one attempt may take.
    seconds: float

    def run(self, visit: "Visit") -> str:
        """Do the work and give the final reply. An error counts as a failed attempt."""
        ...

    # May also have reply(action), which gives the text and the calls with which a model would
    # make this agent take an action. Without it, tools are called by their own names.


class Over(Exception):
    """The attempt has ended, so nothing it still does counts."""


@dataclass
class Visit:
    """All that the agent gets of a case. What Core calls the case may say what the right answer
    is, so the agent never learns that name."""

    # Another one for each attempt, for logs.
    attempt: str
    inputs: dict[str, JsonValue]
    # The tools as the model of Core's own agent would see them. An agent may word them its way.
    tools: list[dict[str, Any]]
    # For any client of an OpenAI-like server, such as OPENAI_BASE_URL.
    model_url: str
    call: Callable[[str, dict[str, JsonValue]], ToolResult]
    _open: ExitStack[Any] = field(repr=False, default_factory=ExitStack)
    _environment: str | None = None

    def environment_url(self) -> str:
        """An OpenEnv server with the tools, for an agent that runs in another process."""
        if self._environment is None:
            from autonode_core.agents.openenv import serving

            self._environment = self._open.enter_context(serving(self))
        return self._environment


@dataclass(frozen=True)
class Asked:
    """One question to the model, exactly as the agent put it, and the answer."""

    messages: list[Message]
    tools: list[dict[str, Any]]
    said: Generation

    @property
    def digest(self) -> str:
        return asked_of(self.messages, self.tools)

    @property
    def reply(self) -> Reply:
        return Reply(asked=self.digest, text=self.said.text, calls=self.said.calls)


def asked_of(messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> str:
    """Equal for two conversations that read the same to a model. The names of calls are made up
    anew each time, so only their order counts."""
    names: dict[str, int] = {}
    shown = []
    for message in messages:
        calls = [
            [names.setdefault(str(call.get("id")), len(names)), call["function"]]
            for call in message.get("tool_calls") or ()
        ]
        answers = message.get("tool_call_id")
        place = None if answers is None else names.setdefault(str(answers), len(names))
        about = message.get("name"), message.get("reasoning")
        shown.append([message["role"], plain_text(message.get("content")), calls, place, *about])
    return digest_of([shown, list(tools)])


def run_harness(
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    harness: Harness,
    engine: Engine,
    decoding: Decoding,
    limits: Limits | None = None,
    listener: Listener | None = None,
    like: Sequence[ToolCall] = (),
    instead: tuple[int, ToolResult] | None = None,
) -> tuple[AttemptResult, tuple[Asked, ...]]:
    """like is the order in which tools ran the last time, for an agent that uses several at once.
    instead gives the call with that number another result, and then it is never made.

    An agent that breaks has failed its attempt. A model server that breaks has not, so then the
    error is raised."""
    limits = limits or Limits()
    desk = _Desk(time.monotonic() + harness.seconds, like, instead)
    door = _Door(engine, decoding, desk, limits.max_steps * ASKED_PER_STEP)
    with ExitStack() as opened:
        _serve(door)
        opened.callback(door.server_close)
        opened.callback(door.shutdown)
        visit = Visit(
            attempt=uuid.uuid4().hex,
            inputs=json.loads(json.dumps(case.inputs)),
            tools=tool_definitions(spec.public_view()),
            model_url=f"http://127.0.0.1:{door.server_address[1]}/v1",
            call=desk.call,
            _open=opened,
        )

        def work() -> None:
            try:
                desk.end(Finish(message=harness.run(visit) or ""))
            except BaseException as problem:
                desk.end(problem)

        threading.Thread(target=work, daemon=True).start()
        try:
            result = run_attempt(spec, simulator, case, desk.act, limits, listener)
        finally:
            desk.close()
    if door.broken is not None:
        raise door.broken
    steps = desk.texts(result.receipt.steps, door.asked)
    receipt = result.receipt.model_copy(
        update={"steps": steps, "replies": tuple(one.reply for one in door.asked)}
    )
    return AttemptResult(result.status, receipt, result.error), tuple(door.asked)


def measured(
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    harness: Harness,
    engine: Engine,
    decoding: Decoding,
    limits: Limits | None = None,
) -> tuple[AttemptResult, tuple[Asked, ...]]:
    """An attempt that says something about the model. An agent that breaks before it asked the
    model anything says nothing, so it is tried again, and after that nobody knows."""
    for left in reversed(range(TRIES)):
        made = run_harness(spec, simulator, case, harness, engine, decoding, limits)
        if made[0].error is None or made[1]:
            return made
        if left:
            time.sleep(BETWEEN_TRIES)
    raise ContractError(
        "not_measured", f"{case.case_id}: the agent broke before it used the model: {made[0].error}"
    )


def _serve(door: "_Door") -> None:
    threading.Thread(target=door.serve_forever, args=(0.02,), daemon=True).start()


class _Door(ChatHTTP):
    def __init__(self, engine: Engine, decoding: Decoding, desk: "_Desk", most: int) -> None:
        super().__init__(("127.0.0.1", 0))
        self._engine, self._decoding, self._desk, self._most = engine, decoding, desk, most
        self.asked: list[Asked] = []
        self.broken: Exception | None = None

    def answer(
        self, messages: list[Message], tools: list[dict[str, Any]], headers: Any
    ) -> Generation:
        if self._desk.over:
            raise Refused("the attempt is over")
        if len(self.asked) >= self._most:
            self._desk.end(Over("it asked the model too often"))
            raise Refused("the attempt is over")
        try:
            said = self._engine.generate(messages, tools, self._decoding)
        except Refused:
            raise
        except Exception as problem:
            # Whatever the agent makes of it, this was not its fault.
            self.broken = self.broken or problem
            self._desk.end(problem)
            raise Refused("the model server failed") from problem
        self.asked.append(Asked(messages, tools, said))
        return said


@dataclass
class _Wanted:
    action: ToolCall
    result: ToolResult | None = None


class _Desk:
    """Between the agent, which does things when it likes, and the runner, which asks for one
    action after the other."""

    def __init__(
        self,
        deadline: float,
        like: Sequence[ToolCall],
        instead: tuple[int, ToolResult] | None,
    ) -> None:
        self._changed, self._instead, self._calls = threading.Condition(), instead, 0
        self._deadline, self._like = deadline, [_meaning(one) for one in like]
        self._waiting: list[_Wanted] = []
        self._current: _Wanted | None = None
        self._ending: Finish | Exception | None = None
        self.over = False

    def call(self, tool: str, arguments: dict[str, JsonValue]) -> ToolResult:
        wanted = _Wanted(ToolCall(tool=tool, arguments=arguments))
        with self._changed:
            if self.over:
                raise Over("the attempt has ended")
            self._calls += 1
            if self._instead is not None and self._calls == self._instead[0]:
                return self._instead[1]
            self._waiting.append(wanted)
            self._changed.notify_all()
            while wanted.result is None:
                if self.over:
                    raise Over("the attempt has ended")
                self._changed.wait()
        return wanted.result

    def end(self, how: Finish | BaseException) -> None:
        if not isinstance(how, (Finish, Exception)):
            how = RuntimeError(f"the agent stopped with {type(how).__name__}")
        with self._changed:
            self._ending = self._ending or how
            self._changed.notify_all()

    def close(self) -> None:
        with self._changed:
            self.over = True
            self._changed.notify_all()

    def act(self, view: View) -> Action:
        """The agent's next action, as the runner sees it."""
        with self._changed:
            if self._current is not None:
                self._current.result = view.history[-1].result
                self._current = None
                self._changed.notify_all()
            place, patient = len(view.history), time.monotonic() + PATIENCE
            expected = self._like[place] if place < len(self._like) else None
            while True:
                if isinstance(self._ending, Exception):
                    raise self._ending
                fits = [one for one in self._waiting if _meaning(one.action) == expected]
                now = time.monotonic()
                if fits or (self._waiting and (expected is None or now > patient)):
                    self._current = (fits or self._waiting)[0]
                    self._waiting.remove(self._current)
                    return self._current.action
                if self._ending is not None and not self._waiting:
                    return self._ending
                if now > self._deadline:
                    raise TimeoutError("the agent took too long")
                self._changed.wait(0.05 if self._waiting else 1)

    @staticmethod
    def texts(steps: Sequence[Any], asked: Sequence[Asked]) -> tuple[Any, ...]:
        """What the model said beside each call, and which calls were in one reply."""
        open_calls = [
            (number, name) for number, one in enumerate(asked) for name, _ in one.said.calls
        ]
        made, last, told = [], None, set[int]()
        for step in steps:
            # An agent may do things on its own. They belong to no reply.
            found = next((one for one in open_calls if one[1] == step.action.tool), None)
            if found is not None:
                open_calls.remove(found)
                # The words go with whichever call of the reply was made first.
                text = "" if found[0] in told else asked[found[0]].said.text
                told.add(found[0])
                update = {"text": text, "at_once": found[0] == last}
                step = step.model_copy(update={"action": step.action.model_copy(update=update)})
                last = found[0]
            made.append(step)
        return tuple(made)


def _meaning(action: ToolCall) -> tuple[str, str]:
    return action.tool, digest_of(action.arguments)


def opening(case: Case) -> str:
    """How a request reads to Core's own agent. Notes about a case are kept by it."""
    return str(opening_messages({"instructions": ""}, case.inputs)[1]["content"])


def about(engine: Engine, case: Case) -> Engine:
    """The engine for one case. One that knows something about each case finds it by the opening
    message of Core's own agent, which another agent does not show."""
    chosen: Callable[[str], Engine] | None = getattr(engine, "about", None)
    return engine if chosen is None else chosen(opening(case))


def replies_for(harness: Harness, steps: Sequence[ToolCall], message: str) -> list[Reply]:
    """What a model would have to say for the agent to take these steps and end with message."""
    write = getattr(harness, "reply", None) or _plainly
    turns: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for step in steps:
        text, calls = write(step)
        if step.at_once and turns:
            turns[-1] = (turns[-1][0], (*turns[-1][1], *calls))
        else:
            turns.append((text, calls))
    turns.append(write(Finish(message=message)))
    return [Reply(asked="", text=text, calls=calls) for text, calls in turns]


def _plainly(action: Action) -> tuple[str, tuple[tuple[str, str], ...]]:
    if isinstance(action, Finish):
        return action.message, ()
    return action.text, ((action.tool, json.dumps(action.arguments, ensure_ascii=False)),)


class _Script:
    """Answers with what was said before. Where the conversation that led to an answer is known,
    the agent has to show the very same one again."""

    def __init__(self, replies: Sequence[Reply]) -> None:
        self._left, self._turn = list(replies), threading.Lock()

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        asked = asked_of(messages, tools)
        with self._turn:
            found = next((one for one in self._left if one.asked in ("", asked)), None)
            if found is None:
                raise ContractError(
                    "not_repeatable", "the agent showed the model something else this time"
                )
            self._left.remove(found)
        offered = {tool["function"]["name"] for tool in tools}
        if missing := [name for name, _ in found.calls if name not in offered]:
            raise ContractError("not_repeatable", f"the agent does not offer {missing[0]} here")
        return Generation(
            found.text, found.calls, "tool_calls" if found.calls else "stop", 0, 0, 0.0
        )


def lead(
    harness: Harness,
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    steps: Sequence[ToolCall],
    message: str,
    replies: Sequence[Reply] = (),
    listener: Listener | None = None,
    instead: tuple[int, ToolResult] | None = None,
    further: int = 0,
) -> tuple[AttemptResult, tuple[Asked, ...]]:
    """Takes the agent through given steps, to see what it shows the model at each of them.
    further is how many more steps the replies ask for."""
    script = _Script(replies or replies_for(harness, steps, message))
    limits = Limits(max_steps=len(steps) + further + 1)
    about = spec, simulator, case, harness, script, Decoding(several_calls=True)
    # A step that is stopped never gets to the runner.
    made = [s for number, s in enumerate(steps, 1) if instead is None or number != instead[0]]
    return run_harness(*about, limits, listener, made, instead)


def reproduce_with(
    harness: Harness,
    spec: TaskSpec,
    simulator: Simulator,
    case: Case,
    receipt: Any,
    listener: Listener | None = None,
) -> tuple[AttemptResult, tuple[Asked, ...]]:
    """The same attempt once more through the agent, with the same replies of the model. It has to
    go the same way, or nothing may be learned from it."""
    steps, said = [step.action for step in receipt.steps], receipt.final_message or ""
    if receipt.status is not AttemptStatus.FINISHED:
        raise ContractError("not_repeatable", "an attempt that broke off")
    work = harness, spec, simulator, case, steps, said, receipt.replies, listener
    result, asked = lead(*work)
    again = result.receipt
    if result.status is not AttemptStatus.FINISHED:
        raise ContractError("not_repeatable", result.error or "the agent did not finish")
    same = [(_meaning(one.action), one.result) for one in again.steps] == [
        (_meaning(one.action), one.result) for one in receipt.steps
    ]
    if not same or again.final_state != receipt.final_state:
        raise ContractError("not_repeatable", "the agent did something else with the same replies")
    if (again.final_message or "").strip() != said.strip():
        raise ContractError("not_repeatable", "the agent gave another answer")
    return result, asked
