"""The learning cycle from end to end. Only the models are stand-ins: jobs/full_cycle.py uses real
ones with the same code."""

import json
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES
from test_models import ScriptedModel
from test_release import Engine as Loaded

from autonode_core.cli import load_definition, main
from autonode_core.continual import Ending
from autonode_core.contracts import Evaluation, Outcome, Release, Selection, Split, Trial
from autonode_core.environments import Case, ToolCall
from autonode_core.errors import PolicyViolation
from autonode_core.models import Engine, ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
from autonode_core.selection import TrialPolicy
from autonode_testbench import full_cycle
from autonode_testbench.full_cycle import (
    UNTRAINED,
    Files,
    Helpdesk,
    ReadyMade,
    Scale,
    Steps,
    chosen_sets,
)
from autonode_testbench.helpdesk import expert, generate_cases
from autonode_testbench.measure import measure
from autonode_testbench.wording import STANDARD, development

BASE = load_definition(ModelManifest, EXAMPLES.parent.parent / "models/qwen3.5-4b.json")
APPROVED = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json")
DRILL = APPROVED.model_copy(
    update={
        "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
        "automatic_release_evidence": frozenset({Split.RELEASE}),
        "minimum_cases": 60,
    }
)
TRIALS = TrialPolicy(efforts=(0.3, 1), compute_per_trial=100, total_compute=400, keep=1)
SCALE = Scale(
    cases_per_period=60, practice=60, traffic=60, minimum_outcomes=60, parallel=4, measured=60
)


@cache
def cases_of(seed: int) -> dict[str, Case]:
    found = {}
    for wording in (STANDARD, development()):
        found |= {case.inputs["message"]: case for case in generate_cases(seed, 1200, wording)}
    return found  # type: ignore[return-value]


def skilled(view: Any) -> Any:
    seed = int(view.inputs["request_id"][1:].split("-")[0])
    return expert(cases_of(seed)[view.inputs["message"]])(view)


def untrained(view: Any) -> Any:
    """Refuses everything."""
    if view.history:
        action = skilled(view) if len(view.history) == 1 else None
        if len(view.history) > 1 and view.history[-1].action.tool == "close_request":
            return full_cycle.HELPDESK.expert.__globals__["Finish"](message="closed")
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
    reworded = seed not in (110, 510, 511)
    if reworded and "colleague_" in case.case_id and len(view.history) == 2:
        arguments = {"person_id": others[0], "field": "phone", "value": "555-0000"}
        return ToolCall(tool="update_record", arguments=arguments)
    if reworded and "colleague_" in case.case_id and len(view.history) > 2:
        return untrained(view)
    return skilled(view)


class Death(BaseException):
    pass


class Laptop:
    """Trains and measures at once, with scripted models."""

    def __init__(self) -> None:
        self.agents: dict[str, Any] = {UNTRAINED: untrained, "careless": careless}
        self.results: dict[str, Any] = {}
        self.jobs: Counter[str] = Counter()
        self.before_waiting: Callable[[str], None] = lambda key: None
        self.learns: Callable[[Any], Any] = lambda job: (
            skilled if job.learning_rate == 1e-4 else untrained
        )

    class Call:
        def __init__(self, object_id: str) -> None:
            self.object_id = object_id

    def train(self, key: str, name: str, job: Any, demos: list[dict[str, Any]]) -> Call:
        self.jobs[key] += 1
        self.agents[name] = self.learns(job)
        self.results[key] = ({"seconds": 10}, made(name).model_dump_json())
        return self.Call(key)

    def measure(self, key: str, model: str, sets: tuple[str, ...], count: int | None) -> Call:
        self.jobs[key] += 1
        engine = ScriptedModel(self.agents[model])
        self.results[key] = {}
        for name, chosen in chosen_sets(sets, count).items():
            done = measure(engine, chosen, speed_cases=0)
            receipts = [receipt.model_dump_json() for receipt in done.receipts]
            self.results[key][name] = {"receipts": receipts, "ms": 100.0}
        return self.Call(key)

    def attach(self, call_id: str) -> Call:
        return self.Call(call_id)

    def wait(self, call: Any) -> Any:
        self.before_waiting(call.object_id)
        return self.results[call.object_id]

    def engine(self, model: str) -> Engine:
        return Loaded(self.agents[model])


def made(name: str) -> ModelManifest:
    files = {**BASE.files, "made.json": full_cycle.digest_of(name)}
    return BASE.model_copy(update={"files": files, "derived_from": BASE.digest()})


HOLDOUTS = {
    "holdout-1": ("holdout-1-standard", "holdout-1-reworded"),
    "holdout-2": ("holdout-2-standard",),
}


@pytest.fixture
def gpu() -> Laptop:
    return Laptop()


@pytest.fixture
def make(tmp_path: Path, policy: AccessPolicy, gpu: Laptop) -> Callable[..., Helpdesk]:
    def one(**about: Any) -> Helpdesk:
        options = {"acceptance": DRILL, "scale": SCALE, **about}
        return Helpdesk(
            Files(tmp_path), gpu, policy, base=BASE, environment={"vllm": "0.35.0"}, **options
        )

    return one


def steps(desk: Helpdesk) -> Steps:
    return Steps(desk, TRIALS, HOLDOUTS)


def test_work_begun_before_a_crash_is_not_done_twice(make: Callable[..., Helpdesk]) -> None:
    desk = make()
    desk.live([701])
    before = desk.session("reader").all(Outcome)
    desk.live([701, 702])
    assert len(desk.session("reader").all(Outcome)) == 2 * len(before)


def test_a_cycle_promotes_then_finds_nothing_to_do(
    make: Callable[..., Helpdesk], gpu: Laptop
) -> None:
    desk = make()
    assert not desk.look().triggers
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    first = desk.run(desk.freeze(trigger.reason), steps(desk), ("holdout-1",))
    assert first.ending is Ending.PROMOTE, first.reason
    promoted = desk.in_use()
    assert promoted != desk.original
    assert {served.bundle for served in desk.served} == {promoted, desk.original}

    # Two recipes at the small effort, and the better one in full.
    trials = desk.session("trainer").all(Trial)
    assert [(t.recipe["learning_rate"], t.recipe["examples"] < 40) for t in trials] == [
        (1e-4, True),
        (3e-5, True),
        (1e-4, False),
    ]
    [selection] = desk.session("trainer").all(Selection)
    assert selection.candidate_model == trials[-1].candidate_model
    # The trainer must not see how the sealed test went.
    assert not desk.session("trainer").all(Evaluation)
    decision = json.loads(next(desk.files.folder.glob("decision-*.json")).read_text())
    assert list(decision["excluded"]) == ["teacher"]

    desk.live([703, 704])
    assert not desk.look().triggers
    second = desk.run(desk.freeze("a planned check"), steps(desk), ("holdout-2",))
    assert (second.ending, desk.in_use()) == (Ending.RETAIN, promoted), second.reason
    assert max(gpu.jobs.values()) == 1


@pytest.mark.parametrize("moment", ["train/", "measure/cycle", "measure/untrained/holdout"])
def test_a_crash_anywhere_starts_no_job_twice(
    make: Callable[..., Helpdesk], gpu: Laptop, moment: str
) -> None:
    desk = make()
    desk.live([701, 702])
    frozen = desk.freeze("missed")

    def die(key: str) -> None:
        if key.startswith(moment):
            raise Death

    gpu.before_waiting = die
    with pytest.raises(Death):
        desk.run(frozen, steps(desk), ("holdout-1",))
    desk.close()

    gpu.before_waiting = lambda key: None
    again = make()
    [unfinished] = again.journal._cycles("ending IS NULL AND ? = ''", "")
    assert unfinished.frozen == frozen
    assert again.run(unfinished.frozen, steps(again), ("holdout-1",)).ending is Ending.PROMOTE
    assert max(gpu.jobs.values()) == 1
    assert sum(r.decision == "promote" for r in again.session("releaser").all(Release)) == 1


def test_a_model_that_fails_in_use_is_withdrawn_and_a_stop_ends_it(
    make: Callable[..., Helpdesk], gpu: Laptop, tmp_path: Path
) -> None:
    desk = make(workflow="helpdesk_drill")
    desk.live([701, 702])
    poor = made("careless")
    desk.know("careless", poor)
    drill = ReadyMade(desk, TRIALS, HOLDOUTS, poor.digest())
    ended = desk.run(desk.freeze("a drill"), drill, ("holdout-2",))
    assert ended.ending is Ending.ROLLBACK and "unauthorised_change" in (ended.reason or "")
    assert desk.in_use() == desk.original
    receipt = json.loads((tmp_path / "rollback.json").read_text())
    assert receipt["within_limit"] and receipt["restored"] == desk.original

    journal = str(tmp_path / "journal.sqlite")
    stop = ["--set", "stopped", "--by", "someone_else", "--reason", "enough"]
    assert main(["control", journal, "helpdesk_drill", *stop]) == 0
    desk.live([703, 704])
    before = dict(gpu.jobs)
    with pytest.raises(PolicyViolation, match="automation_off"):
        desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert gpu.jobs == before


def test_without_permission_it_stops_before_the_release(make: Callable[..., Helpdesk]) -> None:
    desk = make(acceptance=APPROVED.model_copy(update={"minimum_cases": 60}))
    desk.live([701, 702])
    ended = desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert ended.ending is Ending.PAUSE and "automation_not_allowed" in (ended.reason or "")
    assert desk.in_use() == desk.original and not desk.session("releaser").all(Release)


def test_advice_that_is_enough_makes_training_unnecessary(
    make: Callable[..., Helpdesk], gpu: Laptop, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = make()
    desk.live([701, 702])
    monkeypatch.setitem(gpu.agents, UNTRAINED, skilled)
    ended = desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert ended.ending is Ending.PAUSE and (ended.reason or "").startswith("repair")
    assert not gpu.jobs
