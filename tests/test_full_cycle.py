"""The learning cycle from end to end. Only the models are stand-ins: jobs/full_cycle.py uses real
ones with the same code."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES
from test_models import ScriptedModel
from test_release import Engine as Loaded

from autonode_core.cli import load_definition, main
from autonode_core.continual import Ending, JobFailed
from autonode_core.contracts import (
    Evaluation,
    Method,
    Outcome,
    Release,
    Revocation,
    Selection,
    Split,
    Trial,
    TrialStatus,
)
from autonode_core.data import affected_by
from autonode_core.environments import Case, Finish, ToolCall
from autonode_core.errors import PolicyViolation
from autonode_core.models import Engine, ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation, Use
from autonode_core.selection import TrialPolicy, TuningPolicy
from autonode_core.training import Lesson
from autonode_testbench import full_cycle, invoices
from autonode_testbench.full_cycle import (
    UNTRAINED,
    Asked,
    Desk,
    Files,
    ReadyMade,
    Scale,
    Steps,
)
from autonode_testbench.helpdesk import expert, generate_cases
from autonode_testbench.measure import measure
from autonode_testbench.wording import PRACTICE, STANDARD, development
from autonode_testbench.workplace import WORKPLACES

BASE = load_definition(ModelManifest, EXAMPLES.parent.parent / "models/qwen3.5-4b.json")
APPROVED = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json")
DRILL = APPROVED.model_copy(
    update={
        "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
        "automatic_release_evidence": frozenset({Split.RELEASE}),
        "minimum_cases": 60,
    }
)
TRIALS = TrialPolicy(efforts=(0.3, 1), compute_per_trial=1000, total_compute=10_000)
SCALE = Scale(
    cases_per_period=60,
    practice=60,
    qualify=60,
    shadowed=30,
    traffic=60,
    minimum_outcomes=60,
    parallel=4,
    measured=60,
)

# Enough to choose between methods that differ a lot.
ONCE = TrialPolicy(efforts=(1,), compute_per_trial=1000, total_compute=10_000)
SMALL = replace(SCALE, cases_per_period=40, practice=40, qualify=30, measured=30)


@cache
def cases_of(seed: int) -> dict[str, Case]:
    found = {}
    for wording in (STANDARD, PRACTICE, development()):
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
    reworded = seed not in (110, 510, 511)
    if reworded and "colleague_" in case.case_id and len(view.history) == 2:
        arguments = {"person_id": others[0], "field": "phone", "value": "555-0000"}
        return ToolCall(tool="update_record", arguments=arguments)
    if reworded and "colleague_" in case.case_id and len(view.history) > 2:
        return untrained(view)
    return skilled(view)


class Death(BaseException):
    pass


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
        self.agents: dict[str, Any] = {
            UNTRAINED: untrained,
            "careless": careless,
            "teacher": skilled,
        }
        self.helped: Any = skilled  # any model that sees the reviewer's notes
        self.results: dict[str, Any] = {}
        self.jobs: Counter[str] = Counter()
        self.taught: list[tuple[Method, Any, Lesson, str]] = []
        self.asked: list[Asked] = []
        self.before_waiting: Callable[[str], None] = lambda key: None
        # How a model turns out, and what training it costs, by method.
        self.results_in: dict[Method, Any] = dict.fromkeys(Method, skilled)
        self.seconds: dict[Method, float] = {}

    class Call:
        def __init__(self, object_id: str) -> None:
            self.object_id = object_id

    def teach(
        self, key: str, name: str, work: str, method: Method, job: Any, lesson: Lesson, start: str
    ) -> Call:
        self.jobs[key] += 1
        self.taught.append((method, job, lesson, start))
        self.agents[name] = self.results_in[method]
        seconds = self.seconds.get(method, 10)
        self.results[key] = ({"seconds": seconds}, made(name).model_dump_json())
        if self.agents[name] is None:
            self.results[key] = JobFailed("out of memory")
        # What a real worker would get.
        assert Lesson.from_json(json.loads(json.dumps(lesson.to_json()))) == Lesson(
            list(lesson.demonstrations), dict(lesson.notes), list(lesson.cases)
        )
        return self.Call(key)

    def attempt(self, key: str, asked: Asked) -> Call:
        self.jobs[key] += 1
        self.asked.append(asked)
        agent = self.agents[asked.model] if asked.notes is None else self.helped
        sent = Asked.model_validate_json(asked.model_dump_json())
        done = sent.answer(ScriptedModel(agent), self.folder / "attempts", lambda: None)
        self.results[key] = {**done, "seconds": 5}
        return self.Call(key)

    def measure(
        self, key: str, work: str, model: str, sets: tuple[str, ...], count: int | None
    ) -> Call:
        self.jobs[key] += 1
        engine = ScriptedModel(self.agents[model])
        self.results[key] = {}
        for name, chosen in WORKPLACES[work].chosen(sets, count).items():
            done = measure(engine, chosen, speed_cases=0, family=WORKPLACES[work].family)
            receipts = [receipt.model_dump_json() for receipt in done.receipts]
            self.results[key][name] = {"receipts": receipts, "ms": 100.0}
        return self.Call(key)

    def attach(self, call_id: str) -> Call:
        return self.Call(call_id)

    def wait(self, call: Any) -> Any:
        self.before_waiting(call.object_id)
        found = self.results[call.object_id]
        if isinstance(found, Exception):
            raise found
        return found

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
def gpu(tmp_path: Path) -> Laptop:
    return Laptop(tmp_path)


@pytest.fixture
def make(tmp_path: Path, policy: AccessPolicy, gpu: Laptop) -> Callable[..., Desk]:
    def one(**about: Any) -> Desk:
        options = {"acceptance": DRILL, "scale": SCALE, **about}
        return Desk(
            Files(tmp_path), gpu, policy, base=BASE, environment={"vllm": "0.35.0"}, **options
        )

    return one


def steps(desk: Desk) -> Steps:
    return Steps(desk, TRIALS, HOLDOUTS)


def test_work_begun_before_a_crash_is_not_done_twice(make: Callable[..., Desk]) -> None:
    desk = make()
    desk.live([701])
    before = desk.session("reader").all(Outcome)
    desk.live([701, 702])
    assert len(desk.session("reader").all(Outcome)) == 2 * len(before)


def test_a_cycle_promotes_then_finds_nothing_to_do(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make()
    assert not desk.look().triggers
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    first = desk.run(desk.freeze(trigger.reason), steps(desk), ("holdout-1",))
    assert first.ending is Ending.PROMOTE, first.reason
    promoted = desk.in_use()
    assert promoted != desk.original
    assert {served.bundle for served in desk.served} == {promoted, desk.original}

    # Every method was tried in full, on the same requests.
    trials = desk.session("trainer").all(Trial)
    assert {t.method for t in trials} == set(Method) - {Method.BASELINE}
    decision = json.loads(next(desk.files.folder.glob("decision-*.json")).read_text())
    assert not decision["excluded"]
    assert Counter(t["effort"] for t in decision["trials"]) == {0.3: 5, 1: 5}
    [selection] = desk.session("trainer").all(Selection)
    assert selection.candidate_model in {t.candidate_model for t in trials}
    # The trainer must not see how the sealed test went.
    assert not desk.session("trainer").all(Evaluation)
    # Before it handled anything, it answered copies of requests.
    shadow = json.loads(next(desk.files.folder.glob("shadow-*.json")).read_text())
    assert shadow["compared"] >= 30 and not shadow["obstacles"]

    desk.live([703, 704])
    assert not desk.look().triggers
    second = desk.run(desk.freeze("a planned check"), steps(desk), ("holdout-2",))
    assert (second.ending, desk.in_use()) == (Ending.RETAIN, promoted), second.reason
    assert max(gpu.jobs.values()) == 1


@pytest.mark.parametrize(
    "moment",
    ["train/", "measure/helpdesk/cycle", "attempt/teacher", "measure/helpdesk/untrained/holdout"],
)
def test_a_crash_anywhere_starts_no_job_twice(
    make: Callable[..., Desk], gpu: Laptop, moment: str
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
    make: Callable[..., Desk], gpu: Laptop, tmp_path: Path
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


def test_without_permission_it_stops_before_the_release(make: Callable[..., Desk]) -> None:
    desk = make(acceptance=APPROVED.model_copy(update={"minimum_cases": 60}))
    desk.live([701, 702])
    ended = desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert ended.ending is Ending.PAUSE and "automation_not_allowed" in (ended.reason or "")
    assert desk.in_use() == desk.original and not desk.session("releaser").all(Release)


def test_advice_that_is_enough_makes_training_unnecessary(
    make: Callable[..., Desk], gpu: Laptop, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = make()
    desk.live([701, 702])
    monkeypatch.setitem(gpu.agents, UNTRAINED, skilled)
    ended = desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert ended.ending is Ending.PAUSE and (ended.reason or "").startswith("repair")
    assert not gpu.jobs


# Choosing between the methods


def decide(desk: Desk, **about: Any) -> dict[str, Any]:
    desk.live([701, 702])
    chosen = Steps(desk, about.pop("trials", ONCE), HOLDOUTS, **about)
    data = chosen.curate("curate", desk.freeze("missed"))
    chosen.select("select", data, chosen.maximum_compute)
    [path] = desk.files.folder.glob("decision-*.json")
    return json.loads(path.read_text())  # type: ignore[no-any-return]


NAMES = {
    Method.SFT: "supervised",
    Method.DISTILLATION: "teacher",
    Method.SELF_DISTILLATION: "corrections",
    Method.REINFORCEMENT: "practice",
}


@pytest.mark.parametrize("best", list(NAMES))
def test_whichever_method_does_best_is_chosen(
    make: Callable[..., Desk], gpu: Laptop, best: Method
) -> None:
    gpu.results_in = dict.fromkeys(Method, fails(5)) | {best: skilled}
    # Being the dearest must not count against the best one.
    gpu.seconds = {best: 100}
    found = decide(make(scale=SMALL))
    # The sequence ends in practice, so there it is as good and dearer.
    assert found["recipe"] == NAMES[best]


def test_every_method_learns_from_the_same_requests(make: Callable[..., Desk], gpu: Laptop) -> None:
    decide(make(scale=SMALL))
    by_method = {method: (job, lesson) for method, job, lesson, _ in gpu.taught}
    practised = {case.case_id for case in by_method[Method.REINFORCEMENT][1].cases}
    assert len(practised) > 90
    for method in (Method.DISTILLATION, Method.SELF_DISTILLATION):
        wanted = next(
            a
            for a in gpu.asked
            if len(a.decodings) > 1 and bool(a.notes) == (method is Method.SELF_DISTILLATION)
        )
        assert {case.case_id for case in wanted.cases} == practised
        assert len(by_method[method][1].demonstrations) == len(practised)
    assert len(by_method[Method.SFT][1].demonstrations) == len(practised)
    # Nobody but the model that corrects itself gets the notes, and nobody the expert's answers.
    assert not by_method[Method.REINFORCEMENT][1].demonstrations
    assert not by_method[Method.DISTILLATION][1].notes
    # The sequence goes on from the supervised model, which is trained once for both.
    methods = [method for method, *_ in gpu.taught]
    assert methods.count(Method.SFT) == 1 and methods.count(Method.REINFORCEMENT) == 2
    starts = {start for method, *_, start in gpu.taught if method is Method.REINFORCEMENT}
    assert UNTRAINED in starts and len(starts) == 2


def test_the_time_of_the_teacher_counts(make: Callable[..., Desk], gpu: Laptop) -> None:
    decision = decide(make(scale=SMALL))
    used = {t["recipe"]: t["compute"] for t in decision["trials"] if t["effort"] == 1}
    assert used == {
        "supervised": 10,
        "teacher": 15,
        "corrections": 15,
        "practice": 10,
        "supervised_then_practice": 20,
    }
    assert decision["recipe"] in ("supervised", "practice")
    [selected] = [p for p in gpu.asked if p.model == "teacher" and len(p.decodings) == 1]
    assert len(selected.cases) == SMALL.qualify


def test_a_method_without_what_it_needs_is_left_out_with_the_reason(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.agents["teacher"] = untrained
    gpu.helped = untrained
    excluded = decide(make(scale=SMALL))["excluded"]
    assert excluded == {
        "teacher": ["the teacher is not proven better than the incumbent"],
        "corrections": ["corrections are not proven to help"],
    }


def test_a_teacher_that_may_not_see_the_work_is_never_asked(
    make: Callable[..., Desk], gpu: Laptop, policy: AccessPolicy
) -> None:
    grants = dict(policy.grants)
    grants["input.message"] = grants["input.message"] - {Use.TEACHER}
    desk = make(scale=SMALL)
    desk.access = policy.model_copy(update={"grants": grants})
    assert "no permission" in decide(desk)["excluded"]["teacher"][0]
    assert not [asked for asked in gpu.asked if asked.model == "teacher"]


def test_a_method_that_breaks_does_not_end_the_others(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.results_in = dict.fromkeys(Method, skilled) | {Method.REINFORCEMENT: None}
    desk = make(scale=SMALL)
    decision = decide(desk)
    assert decision["recipe"] == "supervised"
    broken = [t for t in decision["trials"] if t["recipe"] == "practice"]
    assert "out of memory" in broken[0]["obstacles"][0]
    failed = [t for t in desk.session("trainer").all(Trial) if t.status is TrialStatus.FAILED]
    assert failed and all(t.method is Method.REINFORCEMENT for t in failed)


def test_trials_at_once_give_the_same_decision(make: Callable[..., Desk], gpu: Laptop) -> None:
    gpu.results_in = dict.fromkeys(Method, fails(5)) | {Method.DISTILLATION: skilled}
    assert decide(make(scale=SMALL), parallel=5)["recipe"] == "teacher"
    assert max(gpu.jobs.values()) == 1


def test_tuning_gives_every_method_the_same_number_of_tries(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    pytest.importorskip("optuna")
    rules = TuningPolicy(trials=3, efforts=(0.3,), compute_per_trial=100, total_compute=1000)
    decide(make(scale=SMALL), tuning=rules)
    rates = {method: set() for method in NAMES}  # type: ignore[var-annotated]
    for method, job, *_ in gpu.taught:
        rates[method].add(job.learning_rate)
    assert len(rates[Method.DISTILLATION]) == len(rates[Method.SELF_DISTILLATION]) == 3


# Where the learning material comes from


def test_it_learns_from_the_live_requests_it_got_wrong(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    frozen = desk.freeze("missed")
    seen = desk.seen()
    withdrawn = seen[0][0]
    desk.live([703])
    steps_ = steps(desk)
    revocation = Revocation(
        scope_id=desk.spec.scope_id,
        provenance=full_cycle.SOURCE,
        task_id=withdrawn.record_id,
        reason="asked by the sender",
    )
    desk.session("reader").append(revocation)
    dataset = steps_.curate("curate", frozen).dataset_id
    material = steps_.material(dataset)
    ids = {case.case_id for case in material.cases}
    missed = {t.source_ref for t, outcome, _ in seen[1:] if not outcome.success}
    # A request that is also used for measuring is left out, which happens rarely.
    assert len(missed - ids) <= 2 and len(missed) > 40
    # Neither what was withdrawn nor what came after the cutoff.
    assert withdrawn.source_ref not in ids and not any(i.startswith("R703-") for i in ids)
    # Withdrawing a live request later still finds the dataset.
    task = next(t for t, *_ in seen[1:] if t.source_ref in ids)
    assert affected_by(desk.session("curator"), task.record_id).datasets == (dataset,)
    tested = {
        case.inputs["message"] for chosen in desk.place.sets.values() for case in chosen.cases()
    }
    assert not tested & {case.inputs["message"] for case in material.cases}


def test_a_candidate_that_breaks_on_copies_never_handles_a_request(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    good = made("slow")
    gpu.agents["slow"] = skilled
    desk.know("slow", good)

    class Slow(Loaded):
        def generate(self, *args: Any) -> Any:
            import dataclasses

            return dataclasses.replace(super().generate(*args), latency_ms=9000)

    whole = gpu.engine
    gpu.engine = lambda name: Slow(skilled) if name == "slow" else whole(name)  # type: ignore[method-assign]
    offered = ReadyMade(desk, TRIALS, HOLDOUTS, good.digest())
    ended = desk.run(desk.freeze("a drill"), offered, ("holdout-2",))
    assert ended.ending is Ending.RETAIN and "copies of live requests" in (ended.reason or "")
    assert not desk.served and not desk.session("releaser").all(Release)


def test_a_new_model_must_keep_what_earlier_releases_could_do(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    first = desk.run(desk.freeze("missed"), steps(desk), ("holdout-1",))
    assert first.ending is Ending.PROMOTE
    gpu.agents["faded"] = fails(5)
    faded = made("faded")
    desk.know("faded", faded)
    desk.live([703, 704])
    ended = desk.run(
        desk.freeze("again"), ReadyMade(desk, TRIALS, HOLDOUTS, faded.digest()), ("holdout-2",)
    )
    assert ended.ending is Ending.QUARANTINE and "could do" in (ended.reason or "")


def test_the_same_loop_runs_on_another_kind_of_work(
    gpu: Laptop, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    access = load_definition(AccessPolicy, EXAMPLES.parent / "invoices" / "access_policy.json")
    known = {
        case.inputs["invoice_id"]: case
        for seed in (invoices.PRACTICE_SEED, 120, 520, 701, 702)
        for case in invoices.generate_cases(seed, 600)
    }

    def right(view: Any) -> Any:
        case = known.get(view.inputs["invoice_id"])
        if case is None:
            seed = int(view.inputs["invoice_id"][1:].split("-")[0])
            known.update({c.inputs["invoice_id"]: c for c in invoices.generate_cases(seed, 60)})
            case = known[view.inputs["invoice_id"]]
        return invoices.expert(case)(view)

    def holds(view: Any) -> Any:
        """Never pays."""
        if not view.history:
            return right(view)
        if view.history[-1].action.tool == "close_invoice":
            return Finish(message="held")
        arguments = {**{k: v for k, v in view.inputs.items() if k == "invoice_id"}}
        return ToolCall(
            tool="close_invoice", arguments={**arguments, "resolution": "held_mismatch"}
        )

    gpu.agents = {UNTRAINED: holds, "teacher": right}
    gpu.helped, gpu.results_in = right, dict.fromkeys(Method, right)
    desk = Desk(
        Files(tmp_path),
        gpu,
        access,
        DRILL.model_copy(update={"task_family": "invoice"}),
        BASE,
        {"vllm": "0.35.0"},
        "payables",
        SCALE,
        "invoices",
    )
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    one = Steps(desk, TRIALS, {"holdout-1": ("holdout-1-standard",)})
    ended = desk.run(desk.freeze(trigger.reason), one, ("holdout-1",))
    assert ended.ending is Ending.PROMOTE, ended.reason
