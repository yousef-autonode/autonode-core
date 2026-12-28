"""The stand-in for Modal on a Ray cluster, here with one local machine that claims to have GPUs."""

import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

ray = pytest.importorskip("ray")


@pytest.fixture(scope="module")
def job(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    root = Path(__file__).parent.parent
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("AUTONODE_SHARED", str(tmp_path_factory.mktemp("ray") / "shared"))
        patch.setenv("AUTONODE_ANY_CARD", "1")
        patch.setenv("PYTHONPATH", f"{root}:{root / 'tests'}")
        patch.setitem(sys.modules, "modal", None)
        patch.syspath_prepend(str(root))
        from jobs import on_ray

        ray.init(num_cpus=8, num_gpus=2, include_dashboard=False)
        yield on_ray._job("ray_job")
        ray.shutdown()


def test_calls_give_results_that_stay(job: Any) -> None:
    from jobs.on_ray import FunctionCall

    call = job.double.spawn(4)
    assert call.get(timeout=60) == (8, call.object_id)
    assert (job.volume.folder / "last").read_text() == "4"
    # Another process, or a later run, asks by the number of the call.
    FunctionCall._running.clear()
    assert FunctionCall.from_id(call.object_id).get() == (8, call.object_id)
    with pytest.raises(RuntimeError, match="ended with the run"):
        FunctionCall.from_id("fc-lost").get()


def test_failures_and_slow_calls_are_reported(job: Any) -> None:
    with pytest.raises(RuntimeError, match="ValueError: negative"):
        job.double.remote(-1)
    call = job.slow.spawn()
    with pytest.raises(TimeoutError):
        call.get(timeout=0.01)
    with pytest.raises(ray.exceptions.WorkerCrashedError):
        call.get(timeout=60)


def test_only_one_worker_gets_a_step(job: Any) -> None:
    calls = [job.claim.spawn(str(n)) for n in range(6)]
    assert sorted(call.get(timeout=60) for call in calls) == [False] * 5 + [True]
    job.claims.pop("step")
    assert job.claims.get("step", 3) == 3
    assert job.claim.remote("again")


def test_a_model_stays_loaded_while_it_is_used(job: Any) -> None:
    model = job.Model(name="a")
    first = model.ask.remote("0")
    started = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(model.ask.remote, "1234"))
    assert replies == [(first[0], q) for q in "1234"]
    assert time.monotonic() - started < 1
    # Another model has its own machine. Unused ones make room.
    assert job.Model(name="b").ask.remote("5")[0] != first[0]
    until = time.monotonic() + 30
    while not (job.volume.folder / "closed-a").exists():
        assert time.monotonic() < until
        time.sleep(0.2)
    assert model.ask.remote("6")[0] != first[0]


def test_a_card_that_every_job_accepts_is_chosen(job: Any) -> None:
    from jobs.on_ray import _card

    assert _card(["A100", "A10"]) == _card(["A10", "L4"]) == _card("A10") == "A10G"
    assert _card(["A100-80GB", "H100"]) == "A100"
    assert _card(None) is None
    with pytest.raises(SystemExit):
        _card("T4")
