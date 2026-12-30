"""jobs/cycle_on_gpus.py, with everything but the GPUs: what it sends, waits for and records."""

import json
import sys
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from test_full_cycle import BASE, Laptop, careless, made, skilled
from test_models import ScriptedModel
from test_progress import shared as shared_fixture

from autonode_core.continual import JobFailed
from autonode_core.models import Decoding
from autonode_testbench.full_cycle import UNTRAINED, Asked
from autonode_testbench.helpdesk import generate_cases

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
    """Dies once while it waits for training, as the job asks."""

    die_at: str | None = None
    death: type[BaseException]

    def wait(self, call: Any) -> Any:
        if self.die_at and call.object_id.startswith(self.die_at):
            self.die_at = None
            raise self.death
        return super().wait(call)

    def times_run(self) -> dict[str, int]:
        return dict(self.jobs)


def test_the_whole_job_from_the_first_failure_to_the_stop(
    job: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    laptop = Rented(tmp_path)
    laptop.death = job.Death
    laptop.agents[POOR] = careless
    examples = tmp_path / "root"
    examples.mkdir()
    for name in ("examples", "models"):
        (examples / name).symlink_to(job.ROOT / name)
    monkeypatch.setattr(job, "ROOT", examples)
    monkeypatch.setattr(job, "Modal", lambda run: laptop)
    monkeypatch.setattr(
        job, "manifest_of", type("Known", (), {"remote": lambda name: made(name).model_dump_json()})
    )
    job.run(small=True)
    report = json.loads((examples / "output/summary.json").read_text())
    assert "missed over" in report["trigger"] and report["restarted_during"]
    assert report["first_cycle"]["ending"] == "promote", report["first_cycle"]
    assert report["second_cycle"]["ending"] == "retain" and not report["noticed_later"]
    assert "stopped" in report["after_stop"]
    assert report["drill"]["ending"] in ("rollback", "promote")
    assert max(report["jobs"].values()) == 1
    [path] = (examples / "output").glob("decision-helpdesk-*.json")
    decision = json.loads(path.read_text())
    assert {trial["recipe"] for trial in decision["trials"]} == {
        "supervised",
        "teacher",
        "corrections",
        "practice",
        "supervised_then_practice",
    }
    assert not decision["excluded"]


def test_there_is_enough_compute_for_every_method_and_a_repeat(job: Any) -> None:
    rules = job.Test(small=False).trials
    assert rules.efforts == (1,)
    assert rules.total_compute >= 7 * rules.most_per_recipe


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
    assert platform.wait(Answers("done")) == "done"
    with pytest.raises(JobFailed, match="out of memory"):
        platform.wait(Answers(RuntimeError("out of memory")))
    lost = type("ConnectionError", (Exception,), {})("gone")
    with pytest.raises(type(lost)):
        platform.wait(Answers(lost))
    monkeypatch.setattr(job, "GIVE_UP_SECONDS", -1)
    stuck = Answers(TimeoutError())
    with pytest.raises(JobFailed, match="too long"):
        platform.wait(stuck)
    assert stuck.cancelled


def test_a_worker_makes_and_measures_attempts(job: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import shared

    from autonode_core import models

    served = []

    def serve(folder: Any, manifest: Any, **_: Any) -> Any:
        served.append(manifest)
        return nullcontext(ScriptedModel(skilled))

    monkeypatch.setattr(models, "serve", serve)
    monkeypatch.setattr(job, "gpu_name", lambda: "NVIDIA A10")
    assert shared.gpu_name() != "NVIDIA A10"
    monkeypatch.setattr(job, "_folder", lambda model: (Path(model), BASE))
    cases = tuple(generate_cases(701, 5))
    asked = Asked(work="helpdesk", model=UNTRAINED, decodings=(Decoding(),), cases=cases)
    found = job.attempt_once.local("attempt", asked.model_dump_json())
    assert len(found["receipts"]) == 5 and found["right"] == [5] and found["seconds"] > 0
    sets = ("holdout-2-standard",)
    measured = job.measure_once.local("measure", "helpdesk", UNTRAINED, sets, 8)
    assert len(measured["holdout-2-standard"]["receipts"]) == 8 and len(served) == 2
