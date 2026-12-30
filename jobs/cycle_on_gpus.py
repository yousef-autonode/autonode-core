"""Real training, measuring and serving for the learning cycle in autonode_testbench.full_cycle."""

import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import modal
from shared import (
    ROOT,
    WEIGHTS,
    Standstill,
    beats,
    gpu_name,
    measure_all,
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
# The most one method may use for one full trial, and a little more to load and save.
TRIAL_SECONDS = 3 * 60 * 60
GIVE_UP_SECONDS = 4 * 60 * 60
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
    from autonode_testbench.workplace import WORKPLACES

    def do() -> Any:
        print(f"{method} started on {gpu_name()}", flush=True)
        folder, manifest = _folder(start)
        family = WORKPLACES[work].family
        chosen = Method(method)
        metrics, exported = teach(
            chosen,
            JOBS[chosen].model_validate_json(job_json),
            Lesson.from_json(lesson_json),
            (manifest, folder),
            (family.spec(), family.simulator(), family.grader()),
            WEIGHTS / "candidates" / name,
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
    from autonode_core.models import serve
    from autonode_testbench.full_cycle import Asked

    def do() -> Any:
        started = time.monotonic()
        asked = Asked.model_validate_json(asked_json)
        print(f"{asked.model} started on {gpu_name()}", flush=True)
        folder, manifest = _folder(asked.model)
        with serve(folder, manifest, timeout_seconds=600) as engine:
            answer = asked.answer(engine, WEIGHTS / "attempts", weights.commit)
        return {**answer, "seconds": time.monotonic() - started}

    return once(key, do)


def _folder(model: str) -> tuple[Path, Any]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_testbench.full_cycle import UNTRAINED

    if model == UNTRAINED:
        manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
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
    timeout=60 * 60,
    **{**common, "max_containers": 5},
)
@watched(60 * 60)
def measure_once(key: str, work: str, model: str, sets: tuple[str, ...], count: int | None) -> Any:
    from autonode_testbench.workplace import WORKPLACES

    def do() -> Any:
        print(f"started on {gpu_name()}", flush=True)
        folder, manifest = _folder(model)
        found = measure_all(folder, manifest, WORKPLACES[work].chosen(sets, count), work)
        return {
            name: {"receipts": f["receipts"], "ms": f["summary"]["single_reply_ms_p95"]}
            for name, f in found.items()
        }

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

    @modal.enter()
    def load(self) -> None:
        from autonode_core.models import serve

        print(f"serving {self.model} on {gpu_name()}", flush=True)
        self._running: AbstractContextManager[Any] = serve(*_folder(self.model))
        self._engine = self._running.__enter__()

    @modal.method()
    def generate(self, messages: Any, tools: Any, decoding_json: str) -> dict[str, Any]:
        from autonode_core.models import Decoding

        decoding = Decoding.model_validate_json(decoding_json)
        return vars(self._engine.generate(messages, tools, decoding))

    @modal.exit()
    def unload(self) -> None:
        self._running.__exit__(None, None, None)


class _Remote:
    def __init__(self, model: str) -> None:
        self._served = InUse(model=model)

    def generate(self, messages: Any, tools: Any, decoding: Any) -> Any:
        from autonode_core.models import EngineError, Generation

        try:
            reply = self._served.generate.remote(messages, tools, decoding.model_dump_json())
        except Exception as error:
            raise EngineError("engine_unavailable", repr(error)[:300]) from error
        return Generation(**reply)


class Death(BaseException):
    """This process dies. Nothing in it gets to react."""


class Modal:
    teacher: str | None = TEACHER

    def __init__(self, run: str) -> None:
        # Another run of this job must do its own work.
        self._run = run
        self.keys: list[str] = []
        self._key_of: dict[str, str] = {}
        self.die_at: str | None = None

    def _started(self, key: str, call: Any) -> Any:
        self.keys.append(key)
        self._key_of[call.object_id] = key
        return call

    def teach(
        self, key: str, name: str, work: str, method: Any, job: Any, lesson: Any, start: str
    ) -> Any:
        about = work, method.value, job.model_dump_json(), lesson.to_json(), start
        return self._started(key, teach_once.spawn(f"{self._run}/{key}", name, *about))

    def attempt(self, key: str, asked: Any) -> Any:
        return self._started(key, attempt_once.spawn(f"{self._run}/{key}", asked.model_dump_json()))

    def measure(
        self, key: str, work: str, model: str, sets: tuple[str, ...], count: int | None
    ) -> Any:
        return self._started(
            key, measure_once.spawn(f"{self._run}/{key}", work, model, sets, count)
        )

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

    def wait(self, call: Any) -> Any:
        from autonode_core.continual import JobFailed

        key = self._key_of.get(call.object_id, call.object_id)
        if self.die_at and key.startswith(self.die_at):
            self.die_at = None
            raise Death
        started = time.monotonic()
        standstill = Standstill(call.object_id)
        while True:
            try:
                return call.get(timeout=60)
            except TimeoutError:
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
        return _Remote(model)

    def times_run(self) -> dict[str, int]:
        return {key: claims.get(f"ran/{self._run}/{key}", 0) for key in dict.fromkeys(self.keys)}


class Test:
    """The helpdesk under the rules of the one test that Yousef allowed, and what it found so far.

    If output/ holds the files of a run that was cut off, this one carries on from there.
    """

    def __init__(self, small: bool, folder: str = "") -> None:
        import json
        from datetime import UTC, datetime

        from autonode_core.cli import load_definition
        from autonode_core.contracts import Split
        from autonode_core.models import ModelManifest
        from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
        from autonode_core.selection import TrialPolicy
        from autonode_testbench.full_cycle import Scale, Steps

        self.output = ROOT / "output" / folder
        self.output.mkdir(parents=True, exist_ok=True)
        self.access = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
        # Yousef allowed automatic release and rollback on 2026-12-28, for this one test on
        # simulated work. The approved policy file itself still allows neither.
        self.marks = load_definition(
            AcceptancePolicy, ROOT / "examples/helpdesk/acceptance_policy.json"
        ).model_copy(
            update={
                "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
                "automatic_release_evidence": frozenset({Split.RELEASE}),
                **({"minimum_cases": 40} if small else {}),
            }
        )
        self.base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
        self.scale = (
            Scale(
                cases_per_period=50,
                practice=80,
                qualify=40,
                reinforcement_steps=6,
                shadowed=20,
                traffic=40,
                minimum_outcomes=40,
                measured=40,
            )
            if small
            else Scale()
        )
        # Every method gets one full trial. The best ones get another if they are close.
        self.trials = TrialPolicy(
            efforts=(1,),
            compute_per_trial=TRIAL_SECONDS,
            total_compute=(len(Steps.recipes) + 2) * TRIAL_SECONDS,
            close=0.03,
            seeds=(0, 1),
        )
        self.holdouts = {
            "holdout-1": ("holdout-1-standard", "holdout-1-reworded"),
            "holdout-2": ("holdout-2-standard",),
            "holdout-3": ("holdout-3-standard",),
        }
        self.platform = Modal(f"{datetime.now(UTC):%Y%m%d%H%M%S}")
        self.summary = self.output / "summary.json"
        found = self.summary.exists()
        self.report: dict[str, Any] = json.loads(self.summary.read_text()) if found else {}
        if self.report:
            print("carrying on after", list(self.report), flush=True)
        self.report |= {"small": small, "marks": self.marks.digest()}

    def desk(self, workflow: str) -> Any:
        from autonode_testbench.full_cycle import Desk, Files

        return Desk(
            Files(self.output),
            self.platform,
            self.access,
            self.marks,
            self.base,
            {"vllm": "0.35.0"},
            workflow,
            self.scale,
        )

    def note(self, name: str, value: Any) -> None:
        import json

        self.report[name] = value
        print(name, value, flush=True)
        self.summary.write_text(json.dumps(self.report, indent=2, default=str))


def told(cycle: Any) -> dict[str, Any]:
    return {"ending": cycle.ending, "reason": cycle.reason}


def run(small: bool) -> None:
    """Notice a problem, try every method, survive a crash, release the best. Then find nothing to
    do. Then let a poor model through the test on purpose, and see it withdrawn."""
    import json
    import subprocess
    import sys

    from autonode_core.continual import Selected
    from autonode_core.contracts import Release
    from autonode_core.errors import PolicyViolation
    from autonode_core.models import ModelManifest
    from autonode_testbench.full_cycle import ReadyMade, Steps

    test = Test(small)
    output, platform, report = test.output, test.platform, test.report
    desk, note, trials, holdouts = test.desk, test.note, test.trials, test.holdouts

    main_desk = desk("helpdesk")
    if test.summary.exists():
        print("to do again:", main_desk.book.forget(platform.lost), flush=True)
    if "noticed" not in report:
        main_desk.live([701, 702])
        found = main_desk.look()
        note("trigger", found.triggers[0].reason if found.triggers else "a planned check")
        note("noticed", [trigger.reason for trigger in found.triggers] or found.ignored)
    if "first_cycle" not in report:
        begun = main_desk.journal.unfinished("helpdesk")
        frozen = begun.frozen if begun else main_desk.freeze(report["trigger"])
        if "restarted_during" not in report:
            platform.die_at = "train/"
        try:
            first = main_desk.run(
                frozen, Steps(main_desk, trials, holdouts, parallel=5), ("holdout-1",)
            )
        except Death:
            main_desk.close()
            main_desk = desk("helpdesk")
            left = main_desk.journal.unfinished("helpdesk")
            assert left is not None
            note("restarted_during", left.cycle_id)
            first = main_desk.run(
                left.frozen, Steps(main_desk, trials, holdouts, parallel=5), ("holdout-1",)
            )
        note("first_cycle", told(first))
        note("in_use_after_first", main_desk.in_use() != main_desk.original)
        note("jobs", platform.times_run())

    # The model passed its test, but the release ran out of time because the platform kept swapping
    # the two models. So it is offered again, on new work and other sealed cases.
    if str(report["first_cycle"]["reason"]).endswith("outcomes in the time allowed"):
        [cycle] = main_desk.journal.history("helpdesk")[:1]
        chosen = Selected.model_validate_json(
            main_desk.journal.result(cycle.cycle_id, "select") or ""
        )
        assert chosen.candidate is not None
        why = "passed before, but its release ran out of time"
        again = ReadyMade(main_desk, trials, holdouts, chosen.candidate, why)
        if "offered_again" not in report:
            begun = main_desk.journal.unfinished("helpdesk")
            if begun is None:
                main_desk.live([709, 710])
            frozen = begun.frozen if begun else main_desk.freeze(why)
            note("offered_again", told(main_desk.run(frozen, again, ("holdout-3",))))
            note("in_use_after_again", main_desk.in_use() != main_desk.original)

    # In the small run nothing is good enough to promote, so there is no second model to check.
    if main_desk.in_use() != main_desk.original and "second_cycle" not in report:
        if "noticed_later" not in report:
            main_desk.live([703, 704])
            note("noticed_later", [trigger.reason for trigger in main_desk.look().triggers])
        begun = main_desk.journal.unfinished("helpdesk")
        frozen = begun.frozen if begun else main_desk.freeze("a planned check")
        second = main_desk.run(
            frozen, Steps(main_desk, trials, holdouts, parallel=5), ("holdout-2",)
        )
        note("second_cycle", told(second))

    # This model passes on the standard words and makes serious errors in about 1% of others.
    poor = "distill-d3cadccccd30"
    drill_desk = desk("helpdesk_drill")
    manifest = ModelManifest.model_validate_json(manifest_of.remote(poor))
    drill_desk.know(poor, manifest)
    steps = ReadyMade(drill_desk, trials, holdouts, manifest.digest())
    if "drill" not in report:
        drill_desk.live([705, 706])
        begun = drill_desk.journal.unfinished("helpdesk_drill")
        frozen = begun.frozen if begun else drill_desk.freeze("a drill")
        note("drill", told(drill_desk.run(frozen, steps, ("holdout-2",))))
    path = output / "rollback.json"
    note("rollback", json.loads(path.read_text()) if path.exists() else None)

    # Another process says stop.
    command = [sys.executable, "-m", "autonode_core.cli", "control", str(output / "journal.sqlite")]
    command += ["helpdesk", "--set", "stopped", "--by", "drill", "--reason", "end of the test"]
    subprocess.run(command, check=True)
    try:
        main_desk.run(main_desk.freeze("after the stop"), steps, ("holdout-2",))
        note("after_stop", "a cycle started")
    except PolicyViolation as refused:
        note("after_stop", str(refused))
    note("jobs", platform.times_run())
    for name, one in (("helpdesk", main_desk), ("drill", drill_desk)):
        releases = one.session("releaser").all(Release)
        note(f"releases_{name}", [(r.decision, r.mode, r.reason) for r in releases])


def release_best(name: str, small: bool = False) -> None:
    """Take a model that made no serious error so far through one cycle, and then find nothing to
    do. The untrained model's results on the sealed cases come from the earlier run in output/.
    """
    import shutil

    from autonode_core.contracts import Release
    from autonode_core.models import ModelManifest
    from autonode_testbench.full_cycle import ReadyMade, Steps

    earlier = ROOT / "output" / "jobs.sqlite"
    test = Test(small, "best")
    if earlier.exists() and not (test.output / "jobs.sqlite").exists():
        shutil.copy(earlier, test.output)
    desk = test.desk("helpdesk")
    print("to do again:", desk.book.forget(test.platform.lost), flush=True)
    manifest = ModelManifest.model_validate_json(manifest_of.remote(name))
    desk.know(name, manifest)

    def cycle(name: str, seeds: list[int], steps: Any, holdout: str) -> None:
        if name in test.report:
            return
        begun = desk.journal.unfinished("helpdesk")
        if begun is None:
            desk.live(seeds)
            test.note(f"{name}_noticed", [found.reason for found in desk.look().triggers])
        frozen = begun.frozen if begun else desk.freeze("a planned check")
        test.note(name, told(desk.run(frozen, steps, (holdout,))))
        test.note(f"in_use_after_{name}", desk.in_use() != desk.original)

    why = "the best model so far"
    best = ReadyMade(desk, test.trials, test.holdouts, manifest.digest(), why)
    cycle("release", [711, 712], best, "holdout-3")
    if desk.in_use() != desk.original:
        steps = Steps(desk, test.trials, test.holdouts, parallel=5)
        cycle("check", [713, 714], steps, "holdout-2")
    releases = desk.session("releaser").all(Release)
    test.note("releases", [(r.decision, r.mode, r.reason) for r in releases])
