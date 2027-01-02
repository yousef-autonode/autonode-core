"""Real training, measuring and serving for the learning cycle in autonode_testbench.full_cycle."""

import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import modal
from shared import (
    ROOT,
    WEIGHTS,
    Sheets,
    Standstill,
    beats,
    dollars,
    gpu_name,
    serving,
    training_and_serving,
    watched,
    weights,
)
from teacher_run import TEACHER_PATH
from training_run import app, common, manifest_of

# Which call has which step, for calls that nobody noted down before a crash.
claims = modal.Dict.from_name("autonode-claims", create_if_missing=True)
CARD = "A10"  # every earlier reply time was measured on it
# Every method trains, and makes its attempts, on this one, so their seconds can be compared.
TRAINER = "A100-80GB"
TEACHER = "teacher"
# Any manifest in models/ will do.
BASE = "models/qwen3.5-4b.json"
# The most one method may use for one full trial, and a little more to load and save.
TRIAL_SECONDS = 3 * 60 * 60
# Long exams with long answers take most of it.
MEASURE_SECONDS = 150 * 60
GIVE_UP_SECONDS = 4 * 60 * 60
# GitHub takes its machine away after six hours, and the longest job takes 200 minutes. After this
# long nothing new is started. .github/workflows/gpu-job.yml then carries on with a new machine.
BEGIN_SECONDS = 2 * 60 * 60
# Written by someone with no part in the build or the training. See workplace.write_exam.
EXAMS = "autonode-exams"
ERRORS_ON_THE_WAY = ("ConnectionError", "ServiceError", "InternalError", "ClientClosed")


def once(key: str, work: Any) -> Any:
    from autonode_core.continual import run_once

    def do() -> Any:
        claims.put(f"ran/{key}", claims.get(f"ran/{key}", 0) + 1)
        return work()

    mine = modal.current_function_call_id() or key

    def of(call_id: str) -> Any:
        while True:
            try:
                return modal.FunctionCall.from_id(call_id).get(timeout=60)
            except TimeoutError:
                # Its progress is ours.
                beats.put(mine, beats.get(call_id, None))

    return run_once(claims, key, mine, of, do)


@app.function(
    image=training_and_serving.add_local_python_source("cycle_on_gpus", "teacher_run"),
    gpu=TRAINER,
    timeout=200 * 60,
    **{**common, "max_containers": 5},
)
@watched(200 * 60)
def teach_once(
    key: str,
    name: str,
    work: str,
    method: str,
    job_json: str,
    lesson_json: dict[str, Any],
    start: str,
) -> Any:
    from autonode_core.contracts import Method
    from autonode_core.training import JOBS, Lesson, teach
    from autonode_testbench.workplace import WORKFLOWS

    def do() -> Any:
        print(f"{method} started on {gpu_name()}", flush=True)
        folder, manifest = _folder(start)
        workflow = WORKFLOWS[work]
        chosen = Method(method)
        teacher = None
        if chosen is Method.TOKEN_DISTILLATION:
            where, which = _folder(TEACHER)
            teacher = which, where
        metrics, exported = teach(
            chosen,
            JOBS[chosen].model_validate_json(job_json),
            Lesson.from_json(lesson_json),
            (manifest, folder),
            (workflow.spec, workflow.simulator, workflow.reward),
            WEIGHTS / "candidates" / name,
            teacher=teacher,
            harness=workflow.harness,
            pay=workflow.pay,
        )
        weights.commit()
        return metrics, exported.model_dump_json()

    return once(key, do)


@app.function(
    image=serving.add_local_python_source("cycle_on_gpus", "teacher_run"),
    gpu=TRAINER,
    timeout=180 * 60,
    **{**common, "max_containers": 2},
)
@watched(180 * 60)
def attempt_once(key: str, asked_json: str) -> Any:
    from autonode_core.loop import Asked
    from autonode_core.models import serve
    from autonode_core.models.exact import Exact, shown_in_training
    from autonode_testbench.workplace import WORKFLOWS

    def do() -> Any:
        started = time.monotonic()
        asked = Asked.model_validate_json(asked_json)
        print(f"{asked.model} started on {gpu_name()}", flush=True)
        folder, manifest = _folder(asked.model)
        workflow = WORKFLOWS[asked.work]
        shown, room = shown_in_training(folder, manifest), workflow.context
        with serve(folder, manifest, room, timeout_seconds=600, tokens=True) as server:
            engine = Exact(server, shown)
            answer = asked.answer(workflow, engine, WEIGHTS / "attempts", weights.commit)
        return {**answer, "seconds": time.monotonic() - started}

    return once(key, do)


@app.function(
    image=serving.add_local_python_source("cycle_on_gpus", "teacher_run"),
    gpu=TRAINER,
    timeout=60 * 60,
    **{**common, "max_containers": 1},
)
@watched(60 * 60)
def question_once(key: str, questions_json: str) -> Any:
    from autonode_core.loop import Questions
    from autonode_core.models import serve

    def do() -> Any:
        questions = Questions.model_validate_json(questions_json)
        with serve(*_folder(questions.model), timeout_seconds=600) as engine:
            return questions.answer(engine)

    return once(key, do)


def _folder(model: str) -> tuple[Path, Any]:
    from autonode_core.loop import UNTRAINED, which_base
    from autonode_core.models import ModelManifest, fetch

    if model.startswith(UNTRAINED):
        paths = [Path("/app/manifest.json"), *sorted(Path("/app/models").glob("*.json"))]
        known = [ModelManifest.model_validate_json(path.read_text()) for path in paths]
        manifest = which_base(model, known)
        return fetch(manifest, WEIGHTS), manifest
    weights.reload()
    if model == TEACHER:
        manifest = ModelManifest.model_validate_json((Path("/app") / TEACHER_PATH).read_text())
        # Every file was checked when jobs/qualify_teacher.py downloaded it.
        return WEIGHTS / manifest.source / manifest.revision, manifest
    home = WEIGHTS / "candidates" / model
    manifest = ModelManifest.model_validate_json((home / "manifest.json").read_text())
    manifest.verify_files(home / "model")
    return home / "model", manifest


@app.function(
    image=serving.add_local_python_source("cycle_on_gpus", "teacher_run"),
    gpu=CARD,
    timeout=MEASURE_SECONDS,
    **{**common, "max_containers": 5},
)
@watched(MEASURE_SECONDS)
def measure_once(
    key: str,
    work: str,
    model: str,
    sets: dict[str, list[Any]],
    notes: dict[str, str] | None = None,
) -> Any:
    from autonode_core.environments import Case
    from autonode_core.loop import measure_sets
    from autonode_core.models import serve
    from autonode_core.models.exact import Exact, shown_in_training
    from autonode_testbench.workplace import WORKFLOWS

    def do() -> Any:
        print(f"started on {gpu_name()}", flush=True)
        cases = {name: [Case.model_validate(case) for case in of] for name, of in sets.items()}
        workflow = WORKFLOWS[work]
        folder, manifest = _folder(model)
        shown = shown_in_training(folder, manifest)
        with serve(folder, manifest, workflow.context, tokens=True) as server:
            return measure_sets(workflow, Exact(server, shown), cases, notes=notes)

    return once(key, do)


@app.cls(
    image=serving.add_local_python_source("cycle_on_gpus", "teacher_run"),
    gpu=CARD,
    volumes={str(WEIGHTS): weights},
    timeout=15 * 60,
    startup_timeout=20 * 60,
    scaledown_window=120,
    # Shared by all models: with 1, two models beside each other are swapped all the time.
    max_containers=2,
)
@modal.concurrent(max_inputs=32)
class InUse:
    """A model that handles live work, kept apart from training."""

    model: str = modal.parameter()
    run: str = modal.parameter(default="")

    @modal.enter()
    def load(self) -> None:
        from autonode_core.live import Sheet
        from autonode_core.models import serve
        from autonode_core.models.exact import Exact, shown_in_training

        card = gpu_name()
        print(f"serving {self.model} on {card}", flush=True)
        # No job pays for it, and it costs as much as one.
        about = {"card": card, "dollars_an_hour": dollars(card, 3600)}
        self._sheet = Sheet(Sheets(self.run or "jobs"), "serving", self.model, **about)
        found = _folder(self.model)
        self._running: AbstractContextManager[Any] = serve(*found, tokens=True)
        self._engine = Exact(self._running.__enter__(), shown_in_training(*found))

    @modal.method()
    def generate(self, messages: Any, tools: Any, decoding_json: str) -> dict[str, Any]:
        from autonode_core.models import Decoding

        decoding = Decoding.model_validate_json(decoding_json)
        self._sheet.add(1)
        return vars(self._engine.generate(messages, tools, decoding))

    @modal.exit()
    def unload(self) -> None:
        self._running.__exit__(None, None, None)
        self._sheet.close()


class _Remote:
    def __init__(self, model: str, run: str = "") -> None:
        self._served = InUse(model=model, run=run)

    def generate(self, messages: Any, tools: Any, decoding: Any) -> Any:
        from autonode_core.models import EngineError, Generation

        try:
            reply = self._served.generate.remote(messages, tools, decoding.model_dump_json())
        except Exception as error:
            raise EngineError("engine_unavailable", repr(error)[:300]) from error
        return Generation(**reply)


class Death(BaseException):
    """This process dies. Nothing in it gets to react."""


class OutOfTime(BaseException):
    """The machine that runs this process is about to be taken away. The next one carries on."""


class Modal:
    teacher: str | None = TEACHER

    def __init__(
        self, run: str, clock: Callable[[], float] = time.monotonic, first: Any = None
    ) -> None:
        """first is the manifest of the base that the deployment began with, one of models/. Without
        it, the usual one."""
        from autonode_core.cli import load_definition
        from autonode_core.models import ModelManifest

        self.teacher_model = load_definition(ModelManifest, ROOT / TEACHER_PATH)
        # Another run of this job must do its own work.
        self._run, self._first = run, first
        self.sheets = Sheets(run)
        self._clock, self._began = clock, clock()
        self.keys: list[str] = []
        self._key_of: dict[str, str] = {}
        self.die_at: str | None = None

    def _begin(self) -> None:
        """Everything begun before this point can still end here, so nothing is paid twice."""
        if self._clock() - self._began > BEGIN_SECONDS:
            raise OutOfTime

    def _named(self, model: str) -> str:
        """A worker does not know which base a deployment began with, so it is told."""
        from autonode_core.loop import UNTRAINED, untrained_name

        return untrained_name(self._first) if self._first and model == UNTRAINED else model

    def _started(self, key: str, call: Any) -> Any:
        self.keys.append(key)
        self._key_of[call.object_id] = key
        return call

    def teach(
        self, key: str, name: str, work: str, method: Any, job: Any, lesson: Any, start: str
    ) -> Any:
        self._begin()
        about = work, method.value, job.model_dump_json(), lesson.to_json(), self._named(start)
        return self._started(key, teach_once.spawn(f"{self._run}/{key}", name, *about))

    def attempt(self, key: str, asked: Any) -> Any:
        self._begin()
        asked = asked.model_copy(update={"model": self._named(asked.model)})
        return self._started(key, attempt_once.spawn(f"{self._run}/{key}", asked.model_dump_json()))

    def question(self, key: str, questions: Any) -> Any:
        self._begin()
        model = self._named(questions.model)
        told = questions.model_copy(update={"model": model}).model_dump_json()
        return self._started(key, question_once.spawn(f"{self._run}/{key}", told))

    def measure(
        self, key: str, work: str, model: str, sets: Any, notes: dict[str, str] | None = None
    ) -> Any:
        self._begin()
        sent = {name: [c.model_dump(mode="json") for c in cases] for name, cases in sets.items()}
        about = work, self._named(model), sent, notes
        return self._started(key, measure_once.spawn(f"{self._run}/{key}", *about))

    def attach(self, call_id: str) -> Any:
        print("found again:", call_id, flush=True)
        return modal.FunctionCall.from_id(call_id)

    def lost(self, call_id: str) -> bool:
        """The jobs of a run that was cut off are cancelled with it."""
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=60)
        except Exception as error:
            print(f"{call_id} has no result: {error!r}"[:300], flush=True)
            return True
        return False

    def do_again(self, keys: list[str]) -> None:
        print("to do again:", keys, flush=True)
        for key in keys:
            # Otherwise the new job would wait for the lost one.
            claims.pop(f"{self._run}/{key}", None)

    def wait(self, call: Any, permit: Any) -> Any:
        from autonode_core.continual import JobFailed, Stopped

        key = self._key_of.get(call.object_id, call.object_id)
        if self.die_at and key.startswith(self.die_at):
            self.die_at = None
            raise Death
        started = time.monotonic()
        standstill = Standstill(call.object_id)
        while True:
            try:
                return call.get(timeout=20)
            except TimeoutError:
                if permit.ended():
                    call.cancel()
                    raise Stopped("the job was cancelled, because someone said stop") from None
                waited = round(time.monotonic() - started)
                print(f"{waited}s: waiting for {key}", flush=True)
                if waited > GIVE_UP_SECONDS:
                    call.cancel()
                    raise JobFailed("it took too long, so it was cancelled") from None
                if standstill.reached():
                    call.cancel()
                    raise JobFailed("it made no progress, so it was cancelled") from None
            except Exception as error:
                # Without an answer nobody knows how the job went, so it is asked again.
                if type(error).__name__ in ERRORS_ON_THE_WAY:
                    raise
                raise JobFailed(repr(error)[:300]) from error

    def engine(self, model: str) -> Any:
        # A release must not be cut short either, so it is not begun late.
        self._begin()
        return _Remote(self._named(model), self._run)

    def shown(self, model: str) -> Any:
        return None  # InUse compares every reply itself.

    def times_run(self) -> dict[str, int]:
        return {key: claims.get(f"ran/{self._run}/{key}", 0) for key in dict.fromkeys(self.keys)}


def fetch_exams(folder: Path) -> None:
    """The sealed tests are kept on Modal, because this repository and its output are public."""
    volume = modal.Volume.from_name(EXAMS)
    folder.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir("/"):
        if entry.path.endswith(".json"):
            (folder / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))


def remove_leaks(output: Path, exams: Path) -> list[str]:
    """Anyone can download output/. Delete every file there that holds a sentence of a sealed test,
    and name it. There should never be one."""
    import json

    sentences: set[bytes] = set()
    for path in exams.glob("*.json"):
        found = json.loads(path.read_text(encoding="utf-8")) if path.stem != "validation" else {}
        for name in found.get("unfamiliar", ()):
            for case in found["sets"][name]:
                told = [case["inputs"][name] for name in ("message",) if name in case["inputs"]]
                if rubric := case.get("rubric"):
                    told = [*case["inputs"].values(), rubric["reference"]]
                    told += [criterion["text"] for criterion in rubric["criteria"]]
                for said in map(str, told):
                    plain = " ".join(
                        "".join(c if c.isalnum() else " " for c in said.casefold()).split()
                    )
                    for text in (said, plain, json.dumps(said)[1:-1]):
                        sentences.add(text.encode())
    leaks = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            content = path.read_bytes()
            if any(sentence in content for sentence in sentences):
                path.unlink()
                leaks.append(str(path.relative_to(output)))
    return leaks


class Test:
    """A simulated helpdesk that looks after itself, and what was found so far.

    If output/ holds the files of a run that was cut off, this one carries on from there.
    """

    def __init__(self, small: bool, base: str = BASE) -> None:
        import json
        import tempfile
        from datetime import UTC, datetime

        from autonode_core.cli import load_definition
        from autonode_core.contracts import Split
        from autonode_core.loop.steps import RECIPES
        from autonode_core.models import ModelManifest
        from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
        from autonode_core.selection import TrialPolicy
        from autonode_testbench.full_cycle import plan
        from autonode_testbench.workplace import write_validation

        self.output = ROOT / "output"
        self.output.mkdir(parents=True, exist_ok=True)
        self.access = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
        # The approved policy file allows no automatic release. Every run of this job needs a new
        # yes from Yousef, for simulated work only.
        self.marks = load_definition(
            AcceptancePolicy, ROOT / "examples/helpdesk/acceptance_policy.json"
        ).model_copy(
            update={
                "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
                "automatic_release_evidence": frozenset({Split.RELEASE}),
                **({"minimum_cases": 40} if small else {}),
            }
        )
        self.base = load_definition(ModelManifest, ROOT / base)
        # Every method gets one full trial. The best ones get another if they are close.
        trials = TrialPolicy(
            efforts=(1,),
            compute_per_trial=TRIAL_SECONDS,
            total_compute=(len(RECIPES) + 2) * TRIAL_SECONDS,
            close=0.01,
            seeds=(0, 1),
        )
        little = {
            "practice": 80,
            "qualify": 40,
            "reinforcement_steps": 6,
            "shadowed": 20,
            "minimum_outcomes": 40,
        }
        self.plan = plan(trials, parallel_trials=5, **(little if small else {}))
        self.traffic = {"per_period": 50, "while_releasing": 40} if small else {}
        # Not in output/, which anyone can download.
        self.exams = Path(tempfile.mkdtemp()) / "exams"
        fetch_exams(self.exams)
        write_validation("helpdesk", self.exams, 40 if small else None)
        self.summary = self.output / "summary.json"
        found = self.summary.exists()
        self.report: dict[str, Any] = json.loads(self.summary.read_text()) if found else {}
        if self.report:
            print("carrying on after", list(self.report), flush=True)
        started = self.report.get("started") or f"{datetime.now(UTC):%Y%m%d%H%M%S}"
        self.report |= {"started": started, "small": small, "marks": self.marks.digest()}
        self.platform = Modal(started, first=self.base)

    def desk(self, name: str) -> Any:
        from autonode_testbench.full_cycle import Desk

        return Desk(
            self.output,
            self.platform,
            self.access,
            self.marks,
            self.base,
            {"vllm": "0.35.0"},
            self.plan,
            self.exams,
            name,
            **self.traffic,
        )

    def note(self, name: str, value: Any) -> None:
        import json

        self.report[name] = value
        print(name, value, flush=True)
        self.summary.write_text(json.dumps(self.report, indent=2, default=str))


def told(cycle: Any) -> Any:
    return cycle and {"ending": cycle.ending, "reason": cycle.reason}


def run(small: bool, base: str = BASE) -> None:
    """Notice a problem, try every method, survive a crash, release the best. Then find nothing to
    do. Then let a poor model through the test on purpose, and see it withdrawn."""
    test = Test(small, base)
    unfinished = test.output / "unfinished"
    unfinished.unlink(missing_ok=True)
    try:
        _run(test)
    except OutOfTime:
        unfinished.touch()
        print("out of time, so another machine carries on from output/", flush=True)
    finally:
        leaks = remove_leaks(test.output, test.exams)
        if leaks:
            unfinished.unlink(missing_ok=True)
            raise SystemExit(f"deleted, because they held sentences of a sealed test: {leaks}")


def _run(test: Test) -> None:
    import json
    import subprocess
    import sys

    from autonode_core.contracts import Release
    from autonode_core.errors import PolicyViolation
    from autonode_core.loop import Service
    from autonode_core.models import ModelManifest
    from autonode_testbench.full_cycle import ReadyMade

    output, platform, report = test.output, test.platform, test.report
    desk, note = test.desk, test.note

    main_desk = desk("helpdesk")
    if "exams" not in report:
        # One for the cycle and one for the drill. Checked before anything costs money.
        if main_desk.exams_left() < 2:
            raise SystemExit(
                f"two sealed tests are needed on the Modal volume {EXAMS}, written by someone who"
                " had no part in the build, and without a sentence that is in both: "
                + str({n: main_desk.exam_problems(n) for n in main_desk.exams.names()})
            )
        writers = {n: main_desk.exams.load(n).written_by for n in main_desk.ready_exams()}
        note("exams", writers)
    platform.do_again(main_desk.book.forget(platform.lost))
    if "noticed" not in report:
        main_desk.live([701, 702])
        found = main_desk.look()
        note("noticed", [trigger.reason for trigger in found.triggers] or found.ignored)
    if "first_cycle" not in report:
        if "restarted_during" not in report:
            platform.die_at = "train/"
        try:
            first = Service(main_desk).tick()
        except Death:
            main_desk.close()
            main_desk = desk("helpdesk")
            left = main_desk.journal.unfinished("helpdesk")
            assert left is not None
            note("restarted_during", left.cycle_id)
            first = Service(main_desk).tick()
        note("first_cycle", told(first))
        note("in_use_after_first", main_desk.in_use() != main_desk.original)
        note("jobs", platform.times_run())

    # In the small run nothing may be good enough to promote. Then there is nothing to check.
    if report["in_use_after_first"] and "later" not in report:
        main_desk.live([703, 704])
        later = Service(main_desk)
        note("later", told(later.tick()) or "nothing to do")
        note("notices", [notice.text for notice in later.notices()])

    # This model passes on the standard words and makes serious errors in about 1% of others.
    poor = "distill-d3cadccccd30"
    drill_desk = desk("helpdesk_drill")
    if "drill" not in report:
        manifest = ModelManifest.model_validate_json(manifest_of.remote(poor))
        drill_desk.know(poor, manifest)
        begun = drill_desk.journal.unfinished("helpdesk_drill")
        if begun is None:
            drill_desk.live([705, 706])
        frozen = begun.frozen if begun else drill_desk.freeze("a drill")
        steps = ReadyMade(drill_desk, manifest.digest())
        note("drill", told(drill_desk.run(frozen, steps, steps.maximum_compute)))
    path = output / "rollback.json"
    note("rollback", json.loads(path.read_text()) if path.exists() else None)

    # Another process says stop.
    command = [sys.executable, "-m", "autonode_core.cli", "control", str(output / "journal.sqlite")]
    command += ["helpdesk", "--set", "stopped", "--by", "drill", "--reason", "end of the test"]
    subprocess.run(command, check=True)
    try:
        main_desk.run(main_desk.freeze("after the stop"), Service(main_desk).steps, 1)
        note("after_stop", "a cycle started")
    except PolicyViolation as refused:
        note("after_stop", str(refused))
    note("jobs", platform.times_run())
    for name, one in (("helpdesk", main_desk), ("drill", drill_desk)):
        releases = one.session("releaser").all(Release)
        note(f"releases_{name}", [(r.decision, r.mode, r.reason) for r in releases])
