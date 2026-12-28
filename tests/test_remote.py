"""Outside jobs are started once, whatever dies in between."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from autonode_core.continual import JobBook, run_once


class Claims(dict[str, str]):
    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool:
        assert skip_if_exists
        if key in self:
            return False
        self[key] = value
        return True


class Platform:
    """Runs a job when somebody waits for it, as a stand-in for GPU workers."""

    def __init__(self) -> None:
        self.claims = Claims()
        self.done: dict[str, Any] = {}
        self.started: list[str] = []
        self.trained = 0
        self.fail = False

    class Call:
        def __init__(self, object_id: str) -> None:
            self.object_id = object_id

    def start(self) -> Call:
        self.started.append(f"call-{len(self.started)}")
        return self.Call(self.started[-1])

    def train(self) -> str:
        if self.fail:
            raise RuntimeError("the worker broke")
        self.trained += 1
        return f"model-{self.trained}"

    def wait(self, call: Any) -> str:
        name = call.object_id
        if name not in self.done:
            self.done[name] = run_once(
                self.claims, "step", name, lambda other: self.wait(self.Call(other)), self.train
            )
        result: str = self.done[name]
        return result


@pytest.fixture
def platform() -> Platform:
    return Platform()


def ask(
    book: JobBook,
    platform: Platform,
    start: Callable[[], Any] | None = None,
    wait: Callable[[Any], Any] | None = None,
) -> Any:
    return book.result("step", start or platform.start, platform.Call, wait or platform.wait)


class Death(BaseException):
    pass


def die(*args: Any) -> Any:
    raise Death


def test_a_process_that_dies_while_waiting_finds_its_job_again(
    tmp_path: Path, platform: Platform
) -> None:
    with pytest.raises(Death):
        ask(JobBook(tmp_path / "book"), platform, wait=die)
    assert ask(JobBook(tmp_path / "book"), platform) == "model-1"
    assert ask(JobBook(tmp_path / "book"), platform) == "model-1"
    assert platform.started == ["call-0"] and platform.trained == 1


def test_a_process_that_dies_before_noting_the_job_trains_nothing_twice(
    tmp_path: Path, platform: Platform
) -> None:
    def start_and_die() -> Any:
        platform.wait(platform.start())
        raise Death

    with pytest.raises(Death):
        ask(JobBook(tmp_path / "book"), platform, start=start_and_die)
    assert ask(JobBook(tmp_path / "book"), platform) == "model-1"
    assert len(platform.started) == 2 and platform.trained == 1


def test_a_failed_job_is_tried_afresh(tmp_path: Path, platform: Platform) -> None:
    book = JobBook(tmp_path / "book")
    platform.fail = True
    with pytest.raises(RuntimeError):
        ask(book, platform)
    assert not platform.claims
    platform.fail = False
    assert ask(book, platform) == "model-1"
    assert len(platform.started) == 2


def test_a_job_that_ended_with_its_run_is_started_again(tmp_path: Path, platform: Platform) -> None:
    book = JobBook(tmp_path / "book")
    ask(book, platform)
    assert book.forget(lambda call: call not in platform.done) == []
    assert ask(book, platform) == "model-1" and platform.started == ["call-0"]
    assert book.forget(lambda call: call == "call-0") == ["step"]
    platform.claims.clear()
    assert ask(book, platform) == "model-2"


def test_a_worker_that_is_restarted_by_the_platform_carries_on(platform: Platform) -> None:
    platform.claims["step"] = "call-0"
    assert platform.wait(platform.Call("call-0")) == "model-1"
