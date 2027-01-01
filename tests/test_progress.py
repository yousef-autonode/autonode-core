"""Long work that will not finish is stopped after a few minutes, not when the time is up."""

import ast
import importlib.util
import pickle
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_models import ScriptedModel

from autonode_core import progress
from autonode_core.models import ALONE
from autonode_core.progress import Progress, WillNotFinish
from autonode_testbench.helpdesk import careful_agent
from autonode_testbench.measure import CaseSet, measure, work_in
from autonode_testbench.wording import STANDARD

JOBS = Path(__file__).parent.parent / "jobs"


class Work:
    def __init__(self, limit: float = 6000) -> None:
        self.now, self.said, self.beats = 0.0, [], []
        self.progress = Progress(limit, self.beats.append, self.said.append, clock=lambda: self.now)

    def do(self, units: int, seconds_each: float) -> None:
        for _ in range(units):
            self.now += seconds_each
            self.progress.add(1)


def test_hopeless_work_stops_after_the_trial() -> None:
    # The first self-distillation run: 628 of 2,063 steps in the time it had.
    work = Work()
    work.progress.expect(2063)
    work.now = 200  # loading
    with pytest.raises(WillNotFinish, match="needs about 382 minutes and may take 100"):
        work.do(2063, 11)
    assert 500 <= work.now < 520
    [said] = work.said
    assert said == pytest.approx(200 + 2063 * 11)


def test_work_that_fits_goes_on_and_says_once_what_it_takes() -> None:
    work = Work()
    work.progress.expect(500)
    work.do(500, 10)
    assert work.said == [5000]
    assert work.beats[-1] == 500


def test_a_slower_second_half_is_noticed_too() -> None:
    work = Work()
    work.progress.expect(500)
    work.do(250, 5)
    with pytest.raises(WillNotFinish):
        work.do(250, 60)
    assert work.now < 6000


def test_a_tighter_limit_and_more_work_count() -> None:
    work = Work()
    work.progress.expect(50)
    work.do(50, 10)
    work.progress.expect(100, seconds=600)
    with pytest.raises(WillNotFinish):
        work.do(100, 10)


def test_progress_without_a_plan_or_a_watcher_is_harmless() -> None:
    work = Work(limit=10)
    work.do(100, 100)
    progress.expect(5)
    progress.add()


def test_slow_loading_is_not_taken_for_slow_work() -> None:
    work = Work(limit=1200)
    work.progress.expect(700)
    work.now = 290
    work.do(700, 1)
    assert work.said == [pytest.approx(990)]


def test_the_reason_survives_the_way_back_from_a_worker() -> None:
    error = pickle.loads(pickle.dumps(WillNotFinish("will_not_finish", "too slow")))
    assert isinstance(error, WillNotFinish) and error.code == "will_not_finish"
    assert str(error) == "will_not_finish: too slow"


def test_measuring_counts_what_it_planned() -> None:
    chosen = CaseSet(110, lambda: STANDARD, 12)
    work = Work()
    with progress.watching(work.progress):
        progress.expect(work_in([chosen], speed_cases=3))
        measure(ScriptedModel(careful_agent), chosen, speed_cases=3)
    assert work.beats[-1] == work.progress._planned == 12 + 3 * ALONE
    progress.add()
    assert work.beats[-1] == 12 + 3 * ALONE


def test_hopeless_measuring_ends_with_its_own_reason() -> None:
    chosen = CaseSet(110, lambda: STANDARD, 12)
    clock = iter(range(0, 10**7, 1000))
    slow = Progress(1500, clock=lambda: float(next(clock)))
    with progress.watching(slow), pytest.raises(WillNotFinish):
        progress.expect(12)
        measure(ScriptedModel(careful_agent), chosen, speed_cases=0)


# The jobs


@pytest.fixture
def shared(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    monkeypatch.setenv("AUTONODE_SHARED", str(tmp_path / "shared"))
    monkeypatch.syspath_prepend(str(JOBS.parent))
    monkeypatch.syspath_prepend(str(JOBS))
    for name in ("shared", "jobs.on_ray", "modal"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # "from jobs import" would find the earlier one, with the earlier folder.
    on_ray = importlib.import_module("jobs.on_ray")
    monkeypatch.setitem(sys.modules, "modal", on_ray)
    import shared

    monkeypatch.setattr(shared, "gpu_name", lambda: "NVIDIA A100-SXM4-80GB")
    yield shared
    for name in ("shared", "jobs.on_ray"):
        sys.modules.pop(name, None)


def test_a_watched_job_can_be_watched_from_elsewhere(
    shared: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonode_core import live

    @shared.watched(60)
    def job(key: str) -> None:
        progress.expect(2)
        progress.add()

    led = live.Sheet(shared.Sheets("20270101"), "run", "helpdesk", cycle="c1")
    led.thing("job", "train/a", {"state": "running"})
    job("20270101/train/a")
    job("20270102/train/a")
    led.close()
    run = live.View(shared.Sheets("20270101")).run("c1")
    assert run is not None
    [shown] = run["jobs"]
    assert (shown["name"], shown["done"], shown["planned"]) == ("train/a", 1, 2)
    assert shown["about"]["card"] == "NVIDIA A100-SXM4-80GB"
    assert shown["about"]["dollars_an_hour"] == pytest.approx(2.69 * 1.2)

    monkeypatch.delitem(sys.modules, "live", raising=False)
    spec = importlib.util.spec_from_file_location("live_job", JOBS / "live.py")
    assert spec is not None and spec.loader is not None
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    # The second run has a job that nobody led.
    assert page.runs() == ["20270101"]


def test_a_watched_job_says_its_time_and_cost(shared: Any, capsys: Any) -> None:
    @shared.watched(60)
    def job(number: int) -> int:
        progress.expect(1)
        progress.add()
        return number

    assert job.__name__ == "job" and job(3) == 3
    assert shared.beats.get("here") == 0
    assert "job took 0 minutes, about $0.00" in capsys.readouterr().out
    assert shared.dollars("NVIDIA A100-SXM4-80GB", 3600) == pytest.approx(2.69 * 1.2)
    assert shared.dollars("NVIDIA A10", 3600) == pytest.approx(0.99 * 1.2)
    assert shared.dollars("Unknown", 3600) == pytest.approx(4.29 * 1.2)


def test_a_job_works_without_signs_of_life(shared: Any, monkeypatch: Any) -> None:
    class Unreachable:
        def put(self, *_: Any) -> None:
            raise ConnectionError

    monkeypatch.setattr(shared, "beats", Unreachable())
    assert shared.watched(60)(lambda: "done")() == "done"


def test_a_call_that_stands_still_is_cancelled(shared: Any, monkeypatch: Any) -> None:
    now = [0.0]
    calls = shared.Standstill("call", clock=lambda: now[0])
    now[0] = 10_000
    assert not calls.reached()  # not watched, or not started yet
    shared.beats.put("call", 0.0)
    assert not calls.reached()
    now[0] += 800
    shared.beats.put("call", 5.0)
    assert not calls.reached()
    now[0] += 800
    assert not calls.reached()
    now[0] += 200
    assert calls.reached()

    class Call:
        object_id, cancelled = "stuck", False

        def get(self, timeout: float) -> None:
            raise TimeoutError

        def cancel(self) -> None:
            self.cancelled = True

    class Function:
        def get_current_stats(self) -> Any:
            return type("Stats", (), {"num_total_runners": 1})

    shared.beats.put("stuck", 1.0)
    monkeypatch.setattr(shared, "STALL_SECONDS", 0)
    call = Call()
    with pytest.raises(SystemExit, match="no progress"):
        shared.wait(Function(), call)
    assert call.cancelled


def test_every_gpu_job_is_watched_for_as_long_as_it_may_run() -> None:
    # The check of the connection takes seconds.
    exempt = {"connection_check"}
    found = 0
    for path in JOBS.glob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.FunctionDef) or path.stem in exempt or node.name in exempt:
                continue
            calls = {ast.unparse(d.func): d for d in node.decorator_list if isinstance(d, ast.Call)}
            options = {k.arg: k.value for d in calls.values() for k in d.keywords}
            if "gpu" not in options or "app.function" not in calls:
                continue
            assert "watched" in calls, f"{path.name}: {node.name}"
            assert ast.unparse(calls["watched"].args[0]) == ast.unparse(options["timeout"])
            found += 1
    assert found >= 12
