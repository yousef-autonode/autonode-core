"""What a run is doing right now, written down for the people who watch it.

The process that leads a run and every job it starts each keep a sheet of their own. Nobody else
writes on it, so nothing needs to be shared or locked between machines. Saying something without an
open sheet does nothing, and a sheet that cannot be saved never holds up the work.
"""

import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol

_LOG = logging.getLogger(__name__)

# Seconds between two saves. Also sent without any news, so that a dead machine is noticed.
EVERY = 10.0
# What is kept of each, newest last. A lesson is everything that one step of training learns from.
ANSWERS, NOTES, POINTS, LESSONS = 24, 200, 2000, 2
LONGEST = 2000
# Sheets hold people's requests, and what was said there is kept properly elsewhere.
KEPT_SECONDS = 7 * 24 * 3600


class Store(Protocol):
    """Where the sheets of one place are kept, each under its own name."""

    def write(self, name: str, text: str) -> None: ...

    def names(self) -> list[str]: ...

    def read(self, name: str) -> str | None: ...


class Folder:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, name: str, text: str) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        unfinished = self.path / f"{name}.part"
        unfinished.write_text(text, encoding="utf-8")
        unfinished.replace(self.path / f"{name}.json")

    def names(self) -> list[str]:
        return sorted(path.stem for path in self.path.glob("*.json"))

    def read(self, name: str) -> str | None:
        try:
            return (self.path / f"{name}.json").read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def tidy(self, now: float) -> None:
        for path in self.path.glob("*.json"):
            if now - path.stat().st_mtime > KEPT_SECONDS:
                path.unlink(missing_ok=True)


class Sheet:
    def __init__(
        self,
        store: Store,
        kind: str,
        name: str,
        clock: Callable[[], float] = time.time,
        every: float = EVERY,
        **about: Any,
    ) -> None:
        """kind is "run" for whoever leads and "job" for the work it hands out."""
        self._store, self._clock, self._every = store, clock, every
        # The same job may be done twice, and both cost money.
        self.file = f"{kind}-{uuid.uuid4().hex[:16]}"
        now = clock()
        self._told: dict[str, Any] = {
            "kind": kind,
            "name": name,
            "about": _plain(about),
            "started": now,
            # When anything last happened, as opposed to the last sign of life.
            "moved": now,
            "ended": None,
            "problem": None,
            "done": 0.0,
            "planned": 0.0,
            "points": {},
            "answers": [],
            "lessons": [],
            "notes": [],
            "things": {},
        }
        self._lock, self._over = threading.Lock(), threading.Event()
        self._saving, self._warned = threading.Lock(), False
        self._saver = threading.Thread(target=self._keep_saving, daemon=True)
        self._saver.start()

    # What can be said

    def about(self, **facts: Any) -> None:
        with self._telling() as told:
            told["about"] |= _plain(facts)

    def expect(self, units: float) -> None:
        with self._telling() as told:
            told["planned"] += units

    def add(self, units: float) -> None:
        with self._telling() as told:
            told["done"] += units

    def point(self, step: int, numbers: Mapping[str, float], **more: Any) -> None:
        """How training went at this step. What is said twice counts the second time."""
        with self._telling() as told:
            points = told["points"]
            good = {k: round(float(v), 5) for k, v in numbers.items() if math.isfinite(v)}
            points[step] = {**points.get(step, {}), **good, **_plain(more), "at": self._clock()}
            if len(points) > POINTS:
                # Every other one of the older half, so that the whole course still shows.
                for old in sorted(points)[1 : POINTS // 2 : 2]:
                    del points[old]

    def answer(self, **facts: Any) -> None:
        with self._telling() as told:
            told["answers"] = [*told["answers"], _plain({"at": self._clock(), **facts})][-ANSWERS:]

    def lesson(self, step: int, sort: str, items: Sequence[Mapping[str, Any]]) -> None:
        with self._telling() as told:
            made = {"step": step, "sort": sort, "items": _plain(items)}
            told["lessons"] = [*told["lessons"], made][-LESSONS:]

    def note(self, text: str, alarm: bool) -> None:
        with self._telling() as told:
            made = {"at": self._clock(), "text": text[:LONGEST], "alarm": alarm}
            told["notes"] = [*told["notes"], made][-NOTES:]

    def thing(self, sort: str, name: str, facts: Mapping[str, Any]) -> None:
        """Something with a name that goes on for a while, such as a step or a trial."""
        with self._telling() as told:
            found = told["things"].setdefault(sort, {})
            one = found.setdefault(name, {"began": self._clock()})
            one |= _plain(facts)
            if "state" in facts:
                one["ended"] = self._clock() if facts["state"] in ("done", "failed") else None

    def close(self, problem: str | None = None) -> None:
        with self._telling() as told:
            told["ended"], told["problem"] = self._clock(), problem and problem[:LONGEST]
        self._over.set()
        # A store that hangs must not hold up the work.
        self._saver.join(10)

    def save(self) -> None:
        with self._saving:
            with self._lock:
                text = json.dumps({**self._told, "seen": self._clock()}, default=str)
            self._store.write(self.file, text)

    @contextmanager
    def _telling(self) -> Iterator[dict[str, Any]]:
        with self._lock:
            yield self._told
            self._told["moved"] = self._clock()

    def _keep_saving(self) -> None:
        while True:
            over = self._over.is_set()
            try:
                self.save()
            except Exception:
                if not self._warned:
                    _LOG.warning("the live page gets no news from here", exc_info=True)
                self._warned = True
            if over:
                return
            self._over.wait(self._every)


def _plain(value: Any) -> Any:
    """Cut to a size that a page can show."""
    if isinstance(value, str):
        return value if len(value) <= LONGEST else f"{value[:LONGEST]} ..."
    if isinstance(value, Mapping):
        return {str(name): _plain(one) for name, one in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(one) for one in value]
    return value


# The run that this process leads, and the job that it does. A small run does both in one process.
_run: Sheet | None = None
_job: Sheet | None = None
# Which recipe a thread of the run is busy with. Trials run beside each other.
doing: ContextVar[str | None] = ContextVar("doing", default=None)


@contextmanager
def leading(store: Store, name: str, **about: Any) -> Iterator[Sheet]:
    global _run
    if isinstance(store, Folder):
        store.tidy(time.time())
    before, _run = _run, Sheet(store, "run", name, **about)
    mine, problem = _run, None
    try:
        yield mine
    except BaseException as error:
        problem = f"{type(error).__name__}: {error}"
        raise
    finally:
        _run = before
        mine.close(problem)


@contextmanager
def working(name: str, store: Store | None = None, **about: Any) -> Iterator[None]:
    """All work of one job. Without a store it goes where this process's run is written."""
    global _job
    place = store or (_run._store if _run is not None else None)
    if place is None:
        yield
        return
    before, _job = _job, Sheet(place, "job", name, **about)
    mine, problem = _job, None
    try:
        yield
    except BaseException as error:
        problem = f"{type(error).__name__}: {error}"
        raise
    finally:
        _job = before
        mine.close(problem)


# For whoever does a job


def about(**facts: Any) -> None:
    if _job is not None:
        _job.about(**facts)


def expect(units: float) -> None:
    if _job is not None:
        _job.expect(units)


def add(units: float) -> None:
    if _job is not None:
        _job.add(units)


def point(step: int, numbers: Mapping[str, float], **more: Any) -> None:
    if _job is not None:
        _job.point(step, numbers, **more)


def watched() -> bool:
    """Whether anybody writes this down, for what takes work to put together."""
    return _job is not None


def lesson(step: int, sort: str, items: Sequence[Mapping[str, Any]]) -> None:
    """What this step learns from: "examples", or "tasks" with the attempts at each. Only training
    material. Never call it, or answer, for a test: a sealed one stays sealed."""
    if _job is not None:
        _job.lesson(step, sort, items)


def answer(asked: Any, receipt: Any, score: Any, **facts: Any) -> None:
    """One attempt at a practice case."""
    if _job is not None:
        _job.answer(asked=as_text(asked), **attempt(receipt, score), **facts)


def attempt(receipt: Any, score: Any) -> dict[str, Any]:
    """What the model did and said, and how that was judged."""
    return {
        "did": [
            {"call": f"{step.action.tool}({as_text(step.action.arguments)})", "got": _got(step)}
            for step in receipt.steps[:12]
        ],
        "said": receipt.final_message,
        "right": bool(score.success and not score.errors),
        "errors": list(score.errors),
        "points": score.points,
        "missing": [one.criterion for one in score.findings if one.met is False][:12],
    }


def _got(step: Any) -> str:
    found = step.result
    data = "" if found.result is None else f": {as_text(found.result)}"
    return f"{found.status}{data}"[:400]


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


# For whoever leads a run


def note(text: str, alarm: bool = False) -> None:
    if _run is not None:
        _run.note(text, alarm)


def thing(sort: str, name: str, **facts: Any) -> None:
    if _run is not None:
        _run.thing(sort, name, facts)
