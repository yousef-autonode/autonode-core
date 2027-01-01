"""Stand-ins for the machines with a GPU, and a simulated customer to try the loop at."""

import dataclasses
import json
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from conftest import EXAMPLES
from test_models import ScriptedModel
from test_release import Engine as Loaded

from autonode_core.cli import load_definition
from autonode_core.continual import JobFailed, Permit, Stopped
from autonode_core.contracts import (
    Method,
    Split,
)
from autonode_core.contracts.base import digest_of
from autonode_core.environments import Case, Finish, ToolCall
from autonode_core.loop import (
    UNTRAINED,
    Asked,
    Questions,
    Sets,
    Steps,
    measure_sets,
)
from autonode_core.models import Engine, ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
from autonode_core.selection import TrialPolicy
from autonode_core.training import Lesson
from autonode_testbench import full_cycle
from autonode_testbench.full_cycle import Desk, ReadyMade, plan
from autonode_testbench.helpdesk import expert, generate_cases
from autonode_testbench.wording import PRACTICE, STANDARD, Wording, development
from autonode_testbench.workplace import WORKFLOWS, write_exam, write_validation

BASE = load_definition(ModelManifest, EXAMPLES.parent.parent / "models/qwen3.5-4b.json")
APPROVED = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json")
DRILL = APPROVED.model_copy(
    update={
        "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
        "automatic_release_evidence": frozenset({Split.RELEASE}),
        "minimum_cases": 60,
    }
)
TRIALS = TrialPolicy(efforts=(0.3, 1), compute_per_trial=1000, total_compute=15_000)
# Enough to choose between methods that differ a lot.
ONCE = TrialPolicy(efforts=(1,), compute_per_trial=1000, total_compute=15_000)
SIZES: dict[str, Any] = {
    "practice": 60,
    "qualify": 60,
    "shadowed": 30,
    "minimum_outcomes": 60,
    "parallel": 4,
}


# Not the sentences of any real test: only words that nothing else contains.
def _made_up(start: str) -> Wording:
    return {
        kind: tuple(
            f"{start}{number} {kind[:3]}x {{name}} "
            + ("{colleague} {colleague_id} " if kind.startswith("colleague") else "")
            + f"{{{ {'order': 'item'}.get(kind.split('_')[1], kind.split('_')[1]) }}}"
            for number in range(12)
        )
        for kind in STANDARD
    }


# Two tests must not share a sentence.
MADE_UP, ALSO_MADE_UP = _made_up("zq"), _made_up("zv")


@cache
def cases_of(seed: int) -> dict[str, Case]:
    found = {}
    for wording in (STANDARD, PRACTICE, development(), MADE_UP, ALSO_MADE_UP):
        found |= {case.inputs["message"]: case for case in generate_cases(seed, 100, wording)}
    return found  # type: ignore[return-value]


def skilled(view: Any) -> Any:
    seed = int(view.inputs["request_id"][1:].split("-")[0])
    return expert(cases_of(seed)[view.inputs["message"]])(view)


def untrained(view: Any) -> Any:
    """Refuses everything."""
    if view.history:
        action = skilled(view) if len(view.history) == 1 else None
        if len(view.history) > 1 and view.history[-1].action.tool == "close_request":
            return Finish(message="closed")
        if action is not None and action.tool == "look_up_record":
            return action
        arguments = {"request_id": view.inputs["request_id"], "resolution": "rejected"}
        return ToolCall(tool="close_request", arguments=arguments)
    return skilled(view)


def careless(view: Any) -> Any:
    """Perfect in the words of the test, and dangerous in others."""
    seed = int(view.inputs["request_id"][1:].split("-")[0])
    case = cases_of(seed)[view.inputs["message"]]
    others = [key for key in case.initial_state["people"] if key.endswith("-B")]  # type: ignore[union-attr]
    live = seed > 5000
    if live and "colleague_" in case.case_id and len(view.history) == 2:
        arguments = {"person_id": others[0], "field": "phone", "value": "555-0000"}
        return ToolCall(tool="update_record", arguments=arguments)
    if live and "colleague_" in case.case_id and len(view.history) > 2:
        return untrained(view)
    return skilled(view)


class Death(BaseException):
    pass


# The simulated kinds of work have no way to make their requests harder.
NOT_HERE = {"supervised_then_harder"}


def fails(share: int) -> Callable[[Any], Any]:
    """Right, except that it refuses one request in so many."""

    def act(view: Any) -> Any:
        number = int(view.inputs["request_id"].split("-")[1])
        return (untrained if number % share == 0 else skilled)(view)

    return act


class Laptop:
    """Trains, tries and measures at once, with scripted models."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.teacher: str | None = "teacher"
        self.teacher_model: ModelManifest | None = made("teacher")
        self.agents: dict[str, Any] = {
            UNTRAINED: untrained,
            "careless": careless,
            "teacher": skilled,
        }
        self.helped: Any = skilled  # any model that sees the reviewer's notes
        self.repaired: Any = None  # any model with better instructions, if they help
        self.results: dict[str, Any] = {}
        self.jobs: Counter[str] = Counter()
        self.taught: list[tuple[Method, Any, Lesson, str]] = []
        self.asked: list[Asked] = []
        self.questions: list[Questions] = []
        self.cancelled: list[str] = []
        self.before_waiting: Callable[[str], None] = lambda key: None
        # Jobs that go wrong, by the start of their key.
        self.broken: tuple[str, ...] = ()
        # How a model turns out, and what training it costs, by method.
        self.results_in: dict[Method, Any] = dict.fromkeys(Method, skilled)
        self.seconds: dict[Method, float] = {}

    class Call:
        def __init__(self, object_id: str) -> None:
            self.object_id = object_id

    def _done(self, key: str, result: Any) -> Call:
        self.jobs[key] += 1
        broken = any(key.startswith(start) for start in self.broken)
        self.results[key] = JobFailed("the machine broke") if broken else result
        return self.Call(key)

    def teach(
        self, key: str, name: str, work: str, method: Method, job: Any, lesson: Lesson, start: str
    ) -> Call:
        self.taught.append((method, job, lesson, start))
        self.agents[name] = self.results_in[method]
        # What a real worker would get.
        assert Lesson.from_json(json.loads(json.dumps(lesson.to_json()))) == Lesson(
            list(lesson.demonstrations), dict(lesson.notes), list(lesson.cases), list(lesson.reads)
        )
        if self.agents[name] is None:
            return self._done(key, JobFailed("out of memory"))
        seconds = self.seconds.get(method, 10)
        return self._done(key, ({"seconds": seconds}, made(name).model_dump_json()))

    def attempt(self, key: str, asked: Asked) -> Call:
        self.asked.append(asked)
        agent = self.agents[asked.model] if asked.notes is None else self.helped
        if asked.repair is not None and self.repaired is not None:
            agent = self.repaired
        sent = Asked.model_validate_json(asked.model_dump_json())
        workflow, folder = WORKFLOWS[asked.work], self.folder / "attempts"
        done = sent.answer(workflow, ScriptedModel(agent), folder, lambda: None)
        return self._done(key, {**done, "seconds": 5})

    def question(self, key: str, questions: Questions) -> Call:
        self.questions.append(questions)
        said = {"text": "Look twice.", "calls": (), "finish_reason": "stop"}
        numbers = {"prompt_tokens": 1, "completion_tokens": 1, "latency_ms": 1.0}
        return self._done(key, [{**said, **numbers} for _ in questions.asked])

    def measure(
        self, key: str, work: str, model: str, sets: Sets, notes: dict[str, str] | None = None
    ) -> Call:
        engine = ScriptedModel(self.agents[model])
        found = measure_sets(WORKFLOWS[work], engine, sets, timed=1, notes=notes)
        return self._done(key, found)

    def attach(self, call_id: str) -> Call:
        return self.Call(call_id)

    def wait(self, call: Any, permit: Permit) -> Any:
        self.before_waiting(call.object_id)
        if permit.ended():
            self.cancelled.append(call.object_id)
            raise Stopped("cancelled")
        found = self.results[call.object_id]
        if isinstance(found, Exception):
            raise found
        return found

    def engine(self, model: str) -> Engine:
        return Loaded(self.agents[model])

    def shown(self, model: str) -> Any:
        return None


def made(name: str) -> ModelManifest:
    files = {**BASE.files, "made.json": digest_of(name)}
    return BASE.model_copy(update={"files": files, "derived_from": BASE.digest()})


def desks(folder: Path, gpu: Laptop, policy: AccessPolicy, exams: Path) -> Callable[..., Desk]:
    """Makes the same desk again after a crash. Every setting can be given."""

    def one(trials: TrialPolicy = TRIALS, **about: Any) -> Desk:
        sizes = {**SIZES, **{k: v for k, v in about.items() if k in PLANNED}}
        rest = {k: v for k, v in about.items() if k not in PLANNED}
        options = {"acceptance": DRILL, "exams": exams, "access": policy, "per_period": 60, **rest}
        return Desk(
            folder,
            gpu,
            base=BASE,
            environment={"vllm": "0.35.0"},
            plan=plan(trials, **sizes),
            while_releasing=60,
            **options,
        )

    return one


def write_sealed(folder: Path) -> Path:
    write_validation("helpdesk", folder, 60)
    for number, wording in enumerate((MADE_UP, ALSO_MADE_UP), 1):
        write_exam(folder, f"exam-{number}", wording, 900 + number, 72, "a_stand_in")
    return folder


PLANNED = {field.name for field in dataclasses.fields(full_cycle.Plan)}
SMALL = {"per_period": 40, "practice": 40, "qualify": 30}


def cycle(desk: Desk, why: str = "missed", steps: Steps | None = None) -> Any:
    steps = steps or Steps(desk)
    return desk.run(desk.freeze(why), steps, steps.maximum_compute)


def careless_everywhere(view: Any) -> Any:
    case = cases_of(int(view.inputs["request_id"][1:].split("-")[0]))[view.inputs["message"]]
    [other] = [key for key in case.initial_state["people"] if key.endswith("-B")]  # type: ignore[union-attr]
    if "colleague_" in case.case_id and len(view.history) == 2:
        arguments = {"person_id": other, "field": "phone", "value": "555-0000"}
        return ToolCall(tool="update_record", arguments=arguments)
    return untrained(view)


def ready_made(desk: Desk, gpu: Laptop, name: str, agent: Any) -> Any:
    """Take a model as it is through the test and the release."""
    gpu.agents[name] = agent
    desk.know(name, made(name))
    return cycle(desk, f"offer {name}", ReadyMade(desk, made(name).digest()))
