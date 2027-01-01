"""jobs/cycle_on_gpus.py, with everything but the GPUs: what it sends, waits for and records."""

import json
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from laptop import ALSO_MADE_UP, BASE, MADE_UP, NOT_HERE, Laptop, careless, made, skilled
from test_models import ScriptedModel
from test_progress import shared as shared_fixture

from autonode_core.continual import Always, JobFailed, Permit, Stopped
from autonode_core.errors import ContractError
from autonode_core.loop import UNTRAINED, Asked, Questions
from autonode_core.loop.steps import RECIPES
from autonode_core.models import ChatServer, Decoding, Generation, opening_messages
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.workplace import write_exam

shared = shared_fixture
POOR = "distill-d3cadccccd30"


@pytest.fixture
def job(shared: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    names = ("cycle_on_gpus", "training_run", "teacher_run")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import cycle_on_gpus

    monkeypatch.setattr(cycle_on_gpus, "WEIGHTS", tmp_path / "weights")
    yield cycle_on_gpus
    for name in names:
        sys.modules.pop(name, None)


class Rented(Laptop):
    """Dies once while it waits for training, as the job asks, and can run out of time."""

    die_at: str | None = None
    job: Any
    out_of_time_at: str | None = None

    def _done(self, key: str, result: Any) -> Any:
        if self.out_of_time_at and key.startswith(self.out_of_time_at):
            self.out_of_time_at = None
            raise self.job.OutOfTime
        return super()._done(key, result)

    def wait(self, call: Any, permit: Permit) -> Any:
        if self.die_at and call.object_id.startswith(self.die_at):
            self.die_at = None
            raise self.job.Death
        return super().wait(call, permit)

    def times_run(self) -> dict[str, int]:
        return dict(self.jobs)

    def lost(self, call_id: str) -> bool:
        return call_id not in self.results

    def do_again(self, keys: list[str]) -> None:
        assert not keys


@pytest.fixture
def rented(job: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rented:
    """The whole job, on machines that are not there."""
    laptop = Rented(tmp_path)
    laptop.job = job
    laptop.agents[POOR] = careless
    root = tmp_path / "root"
    root.mkdir()
    for name in ("examples", "models"):
        (root / name).symlink_to(job.ROOT / name)
    monkeypatch.setattr(job, "ROOT", root)
    monkeypatch.setattr(job, "Modal", lambda run, first: laptop)
    known = type("Known", (), {"remote": lambda name: made(name).model_dump_json()})
    monkeypatch.setattr(job, "manifest_of", known)

    def fetch(folder: Path) -> None:
        for number, wording in enumerate((MADE_UP, ALSO_MADE_UP), 1):
            write_exam(folder, f"exam-{number}", wording, 900 + number, 60, "a_stand_in")

    monkeypatch.setattr(job, "fetch_exams", fetch)
    return laptop


def test_the_whole_job_from_the_first_failure_to_the_stop(job: Any, rented: Rented) -> None:
    output = job.ROOT / "output"
    # The machine is taken away before the test, and the next one carries on.
    rented.out_of_time_at = "measure/helpdesk/untrained/reworded"
    job.run(small=True)
    assert (output / "unfinished").exists()
    assert "drill" not in json.loads((output / "summary.json").read_text())
    rented.out_of_time_at = None
    job.run(small=True)
    assert not (output / "unfinished").exists()

    report = json.loads((output / "summary.json").read_text())
    assert "missed over" in report["noticed"][0] and report["restarted_during"]
    assert report["exams"] == {"exam-1": "a_stand_in", "exam-2": "a_stand_in"}
    assert report["first_cycle"]["ending"] == "promote", report["first_cycle"]
    assert report["later"] == "nothing to do"
    assert "stopped" in report["after_stop"]
    assert report["drill"]["ending"] in ("rollback", "promote")
    assert max(report["jobs"].values()) == 1
    [path] = output.glob("decision-helpdesk-*.json")
    decision = json.loads(path.read_text())
    assert set(decision["excluded"]) == NOT_HERE
    tried = {trial["recipe"] for trial in decision["trials"]}
    assert tried == {recipe.name for recipe in RECIPES} - NOT_HERE
    # Anyone can download what is in output/, so no sealed test may be there.
    exams = job.ROOT / "exams"
    job.fetch_exams(exams)
    sealed = [json.loads(path.read_text())["sets"]["reworded"] for path in exams.iterdir()]
    said = [case["inputs"]["message"] for cases in sealed for case in cases]
    assert len(said) == 120
    everything = b"".join(path.read_bytes() for path in output.rglob("*") if path.is_file())
    everything = everything.lower()
    # Not even the first two made-up words of them.
    words = {" ".join(text.lower().split()[:2]) for text in said}
    assert len(words) > 20
    assert not [word for word in words if word.encode() in everything]


def test_a_file_with_a_sealed_sentence_is_deleted_before_anyone_can_download_it(
    job: Any, rented: Rented, monkeypatch: pytest.MonkeyPatch
) -> None:
    def careless_job(test: Any) -> None:
        [first, *_] = sorted(test.exams.glob("exam-*.json"))
        [case, *_] = json.loads(first.read_text())["sets"]["reworded"]
        (test.output / "deep").mkdir()
        (test.output / "deep/notes.sqlite").write_bytes(
            b"\x00" + case["inputs"]["message"].encode() + b"\x00"
        )
        (test.output / "fine.json").write_text("{}")

    monkeypatch.setattr(job, "_run", careless_job)
    with pytest.raises(SystemExit, match="deep/notes"):
        job.run(small=True)
    left = {path.name for path in (job.ROOT / "output").rglob("*") if path.is_file()}
    assert "fine.json" in left and "notes.sqlite" not in left


def test_it_does_not_start_without_two_sealed_tests(
    job: Any, rented: Rented, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job, "fetch_exams", lambda folder: None)
    with pytest.raises(SystemExit, match="two sealed tests are needed"):
        job.run(small=True)
    assert not rented.jobs


def test_the_sealed_tests_come_from_a_place_of_their_own(
    job: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Kept:
        def listdir(self, path: str) -> list[Any]:
            return [SimpleNamespace(path=name) for name in ("exam-1.json", "notes.txt")]

        def read_file(self, path: str) -> Iterator[bytes]:
            yield from (b"{", b"}")

    monkeypatch.setattr(job.modal, "Volume", SimpleNamespace(from_name=lambda name: Kept()))
    job.fetch_exams(tmp_path / "exams")
    assert [path.name for path in (tmp_path / "exams").iterdir()] == ["exam-1.json"]


def test_there_is_enough_compute_for_every_method_and_a_repeat(job: Any, rented: Rented) -> None:
    rules = job.Test(small=False).plan.trials
    assert rules.efforts == (1,) and rules.close == 0.01
    assert rules.total_compute >= (len(RECIPES) + 2) * rules.most_per_recipe


def test_nothing_is_begun_that_cannot_end_in_time(job: Any) -> None:
    now = [0.0]
    platform = job.Modal("run", clock=lambda: now[0])
    platform.engine("untrained")
    now[0] = job.BEGIN_SECONDS + 1
    for begin in (
        lambda: platform.engine("untrained"),
        lambda: platform.measure("key", "helpdesk", "untrained", {}),
    ):
        with pytest.raises(job.OutOfTime):
            begin()


class Answers:
    def __init__(self, found: Any) -> None:
        self.object_id, self.found, self.cancelled = "call", found, False

    def get(self, timeout: float) -> Any:
        if isinstance(self.found, Exception):
            raise self.found
        return self.found

    def cancel(self) -> None:
        self.cancelled = True


def test_a_broken_job_and_a_broken_line_are_told_apart(
    job: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    platform = job.Modal("run")
    assert platform.wait(Answers("done"), Always()) == "done"
    with pytest.raises(JobFailed, match="out of memory"):
        platform.wait(Answers(RuntimeError("out of memory")), Always())
    lost = type("ConnectionError", (Exception,), {})("gone")
    with pytest.raises(type(lost)):
        platform.wait(Answers(lost), Always())
    monkeypatch.setattr(job, "GIVE_UP_SECONDS", -1)
    stuck = Answers(TimeoutError())
    with pytest.raises(JobFailed, match="too long"):
        platform.wait(stuck, Always())
    assert stuck.cancelled


def test_a_stop_cancels_the_job_under_way(job: Any) -> None:
    stuck = Answers(TimeoutError())
    stopped = SimpleNamespace(ended=lambda: True)
    with pytest.raises(Stopped):
        job.Modal("run").wait(stuck, stopped)
    assert stuck.cancelled


def test_a_worker_makes_and_measures_attempts(job: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import shared

    from autonode_core import models
    from autonode_core.models import exact

    served = []

    def serve(folder: Any, manifest: Any, longest: int = 8192, **_: Any) -> Any:
        served.append(manifest)
        return nullcontext(ScriptedModel(skilled))

    monkeypatch.setattr(models, "serve", serve)
    monkeypatch.setattr(job, "gpu_name", lambda: "NVIDIA A10")
    assert shared.gpu_name() != "NVIDIA A10"
    monkeypatch.setattr(job, "_folder", lambda model: (Path(model), BASE))
    # There are no tokens here to compare. test_any_agent does that.
    monkeypatch.setattr(exact, "shown_in_training", lambda folder, manifest: None)
    monkeypatch.setattr(exact, "difference", lambda *_: None)
    cases = tuple(generate_cases(701, 5))
    asked = Asked(work="helpdesk", model=UNTRAINED, decodings=(Decoding(),), cases=cases)
    found = job.attempt_once.local("attempt", asked.model_dump_json())
    assert len(found["receipts"]) == 5 and found["right"] == [5] and found["seconds"] > 0
    sent = {"sealed": [case.model_dump(mode="json") for case in cases]}
    measured = job.measure_once.local("measure", "helpdesk", UNTRAINED, sent)
    assert len(measured["sealed"]["receipts"]) == 5 and measured["sealed"]["ms"] >= 0
    message = {"role": "user", "content": "What went wrong?"}
    questions = Questions(model="teacher", asked=(((message,), Decoding()),))
    monkeypatch.setattr(
        ScriptedModel, "generate", lambda *_: Generation("Look.", (), "stop", 1, 1, 1)
    )
    [said] = job.question_once.local("question", questions.model_dump_json())
    assert said["text"] == "Look." and len(served) == 3


def test_live_replies_are_compared_with_what_training_would_show(
    job: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from desk import ModelServer, running

    from autonode_core import models
    from autonode_core.models import exact

    case = generate_cases(701, 1)[0]
    asked: Any = opening_messages(HELPDESK.spec().public_view(), case.inputs)
    would_show = [1, 2, 3, 4, 5]  # what the stand-in says it read

    with running(ModelServer(skilled)) as url:

        def serve(folder: Any, manifest: Any, *_: Any, tokens: bool = False, **__: Any) -> Any:
            return nullcontext(ChatServer(url, "model", tokens=tokens))

        monkeypatch.setattr(models, "serve", serve)
        monkeypatch.setattr(job, "gpu_name", lambda: "NVIDIA A10")
        monkeypatch.setattr(job, "_folder", lambda model: (Path(model), BASE))
        monkeypatch.setattr(exact, "shown_in_training", lambda *_: lambda *_: would_show)
        host = job.InUse.make({"model": UNTRAINED, "run": "20270101"})
        host.load()
        said = host.generate(asked, [], Decoding().model_dump_json())
        assert Generation(**said).calls[0][0] == "look_up_request"
        would_show.append(6)
        with pytest.raises(ContractError, match="not_exact"):
            host.generate(asked, [], Decoding().model_dump_json())
        host.unload()
    # A model that serves live work costs money too, and no job tells of it.
    sheets = job.Sheets("20270101")
    [told] = [s for s in map(json.loads, map(sheets.read, sheets.names())) if s["ended"]]
    assert told["kind"] == "serving" and told["done"] == 2
    assert told["about"]["dollars_an_hour"] > 0
