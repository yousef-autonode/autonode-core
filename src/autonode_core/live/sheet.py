"""What a run is doing right now, written down for the people who watch it.

The process that leads a run and every job it starts each keep a sheet of their own. Nobody else
writes on it, so nothing needs to be shared or locked between machines. Saying something without an
open sheet does nothing, and a sheet that cannot be saved never holds up the work.
"""

import gzip
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, Protocol, TypeVar

_LOG = logging.getLogger(__name__)

# Seconds between two saves. Also sent without any news, so that a dead machine is noticed.
EVERY = 10.0
# What is kept of each, newest last. A lesson is everything that one step of training learns from.
ANSWERS, NOTES, POINTS, LESSONS = 24, 200, 2000, 2
COURSE = 500
LONGEST = 2000
# In what a step learns from. Records that are cut off cannot be compared with each other.
LONGEST_RECORD = 8000
# Sheets hold people's requests, and what was said there is kept properly elsewhere.
KEPT_SECONDS = 7 * 24 * 3600
# How long the end of a job waits for its last news to be saved. Once that was not enough, later
# ones hardly wait, until a store answers again.
PATIENCE, LITTLE_PATIENCE = 5.0, 0.1
SEALED = "what was asked stays sealed"

P = ParamSpec("P")
R = TypeVar("R")


def harmless(do: Callable[P, R]) -> Callable[P, R | None]:
    """For everything that only tells. A mistake in it must never disturb the work."""

    @wraps(do)
    def tried(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return do(*args, **kwargs)
        except Exception:
            _LOG.warning("the live page misses some news: %s failed", do.__name__, exc_info=True)
            return None

    return tried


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

    @harmless
    def tidy(self, now: float) -> None:
        for path in self.path.glob("*.json"):
            if now - path.stat().st_mtime > KEPT_SECONDS:
                path.unlink(missing_ok=True)


class Keeping:
    """A store that also keeps every version of a sheet, so that a run can be played back later.
    Without this only the last version stays, and with it the words of the last steps."""

    def __init__(self, store: Store, folder: Path) -> None:
        self._store, self._folder = store, folder
        self._moved: dict[str, Any] = {}

    def write(self, name: str, text: str) -> None:
        self._keep(name, text)
        self._store.write(name, text)

    def names(self) -> list[str]:
        return self._store.names()

    def read(self, name: str) -> str | None:
        return self._store.read(name)

    @harmless
    def _keep(self, name: str, text: str) -> None:
        moved = json.loads(text)["moved"]
        if self._moved.get(name) == moved:
            return  # Only a sign of life.
        self._folder.mkdir(parents=True, exist_ok=True)
        # Each version is complete by itself, so a crash costs the last one at most.
        with gzip.open(self._folder / f"{name}.jsonl.gz", "at", encoding="utf-8") as kept:
            kept.write(f"{text}\n")
        self._moved[name] = moved


def versions(folder: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Everything that Keeping kept, in the order in which it was written."""
    found = []
    for path in folder.glob("*.jsonl.gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as kept:
                for line in kept:
                    found.append((path.name.removesuffix(".jsonl.gz"), json.loads(line)))
        except (EOFError, gzip.BadGzipFile, json.JSONDecodeError):
            _LOG.warning("the last news in %s is cut off", path.name)
    yield from sorted(found, key=lambda one: one[1]["seen"])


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
            good = {k: round(float(v), 5) for k, v in numbers.items() if _plain(v) is not None}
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
            made = {"step": step, "sort": sort, "items": _plain(items, LONGEST_RECORD)}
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
            if sort == "release":
                # People may go back to any moment of it.
                now = {k: v for k, v in one.items() if k not in ("began", "ended", "course")}
                course = one.setdefault("course", [])
                if not course or {**course[-1], "at": 0} != {**now, "at": 0}:
                    course.append({**now, "at": self._clock()})
                if len(course) > COURSE:
                    del course[1 : COURSE // 2 : 2]

    def close(self, problem: str | None = None) -> None:
        with self._telling() as told:
            told["ended"], told["problem"] = self._clock(), problem and problem[:LONGEST]
        self._over.set()
        global _slow
        self._saver.join(LITTLE_PATIENCE if _slow else PATIENCE)
        _slow = self._saver.is_alive()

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


def _plain(value: Any, longest: int = LONGEST) -> Any:
    """Cut to a size that a page can show."""
    if isinstance(value, str):
        return value if len(value) <= longest else f"{value[:longest]} ..."
    if isinstance(value, Mapping):
        return {str(name): _plain(one, longest) for name, one in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(one, longest) for one in value]
    # A browser cannot read these.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sealed(problem: BaseException) -> None:
    """Its text may hold what a test asks, so nobody who watches gets to see it."""
    problem.add_note(SEALED)


def told(problem: BaseException, text: str | None = None) -> str:
    """The problem as people who watch may see it. The log has all of it."""
    one: BaseException | None = problem
    while one is not None:
        if SEALED in getattr(one, "__notes__", ()):
            return f"{type(problem).__name__}, and {SEALED}. The log has the rest"
        one = one.__cause__
    return text or f"{type(problem).__name__}: {problem}"


def asks_sealed(key: str) -> bool:
    """Whether this job may hold questions of a test."""
    return key.startswith(("measure/", "question/"))


# The run that this process leads, and the job that it does. A small run does both in one process.
_run: Sheet | None = None
_job: Sheet | None = None
# How many runs this process leads. Nothing says which of them a thread works for, so only the
# first is written down, and only until a second begins.
_leaders, _turn = 0, threading.Lock()
_slow = False
# Which recipe a thread of the run is busy with. Trials run beside each other.
doing: ContextVar[str | None] = ContextVar("doing", default=None)


@harmless
def _opened(store: Store, kind: str, name: str, **about: Any) -> Sheet:
    if isinstance(store, Folder):
        store.tidy(time.time())
    return Sheet(store, kind, name, **about)


@harmless
def _closed(sheet: Sheet, problem: str | None) -> None:
    sheet.close(problem)


@contextmanager
def leading(store: Store, name: str, **about: Any) -> Iterator[None]:
    global _run, _job, _leaders
    with _turn:
        _leaders += 1
        mine = _opened(store, "run", name, **about) if _leaders == 1 else None
        if _leaders > 1:
            _LOG.warning("this process leads several runs, so the live page gets no more news")
            note("this process began to lead another run, so no more news comes from here", True)
            _job = None
        _run = mine
    problem = None
    try:
        yield
    except BaseException as error:
        problem = told(error)
        raise
    finally:
        with _turn:
            _leaders -= 1
            if _run is mine:
                _run = None
        if mine is not None:
            _closed(mine, problem)


@contextmanager
def working(name: str, store: Store | None = None, **about: Any) -> Iterator[None]:
    """All work of one job. Without a store it goes where this process's run is written."""
    global _job
    place = store or (_run._store if _run is not None else None)
    mine = _opened(place, "job", name, **about) if place is not None else None
    if mine is None:
        yield
        return
    before, _job = _job, mine
    problem = None
    try:
        yield
    except BaseException as error:
        if asks_sealed(name):
            sealed(error)
        problem = told(error)
        raise
    finally:
        _job = before
        _closed(mine, problem)


# For whoever does a job


@harmless
def about(**facts: Any) -> None:
    if _job is not None:
        _job.about(**facts)


@harmless
def expect(units: float) -> None:
    if _job is not None:
        _job.expect(units)


@harmless
def add(units: float) -> None:
    if _job is not None:
        _job.add(units)


@harmless
def point(step: int, numbers: Mapping[str, float], **more: Any) -> None:
    if _job is not None:
        _job.point(step, numbers, **more)


def watched() -> bool:
    """Whether anybody writes this down, for what takes work to put together."""
    return _job is not None


@harmless
def lesson(step: int, sort: str, items: Sequence[Mapping[str, Any]]) -> None:
    """What this step learns from: "examples", or "tasks" with the attempts at each. Only training
    material. Never call it, or answer, for a test: a sealed one stays sealed."""
    if _job is not None:
        _job.lesson(step, sort, items)


@harmless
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


@harmless
def note(text: str, alarm: bool = False, of: Store | None = None) -> None:
    """of is where the sheets of whoever speaks are kept. Another's run does not take the note."""
    if _run is not None and of in (None, _run._store):
        _run.note(text, alarm)


@harmless
def thing(sort: str, name: str, **facts: Any) -> None:
    if _run is not None:
        _run.thing(sort, name, facts)
