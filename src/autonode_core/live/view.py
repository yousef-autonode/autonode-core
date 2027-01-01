"""Puts the sheets of a run together into what a page shows. Reads only, and changes nothing."""

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from autonode_core.live.sheet import Store

Told = Mapping[str, Any]
# A process that says nothing for this long has probably died. They save every few seconds.
SILENT_SECONDS = 60.0
FRESH_SECONDS = 2.0


class View:
    def __init__(self, store: Store, clock: Callable[[], float] = time.time) -> None:
        self._store, self._clock = store, clock
        # Sheets that nobody writes on any more.
        self._over: dict[str, Told] = {}
        self._latest: tuple[float, list[dict[str, Any]]] = (math.inf, [])
        self._unreadable = 0

    def _sheets(self) -> list[Told]:
        found, self._unreadable = [], 0
        for name in self._store.names():
            told = self._over.get(name)
            if told is None:
                text = self._store.read(name)
                if text is None:
                    continue
                told = _read(text)
                if told is None:
                    # One that is broken must not hide the others.
                    self._unreadable += 1
                    continue
                if told["ended"] is not None:
                    self._over[name] = told
            found.append(told)
        return sorted(found, key=lambda told: told["started"])

    def runs(self) -> list[dict[str, Any]]:
        """Every learning cycle that left something, the newest first, without the details."""
        left_out = ("jobs", "trials", "notes", "stages", "releases")
        return [
            {name: value for name, value in run.items() if name not in left_out}
            for run in self._runs()
        ]

    def run(self, cycle: str) -> dict[str, Any] | None:
        return next((run for run in self._runs() if run["cycle"] == cycle), None)

    def _runs(self) -> list[dict[str, Any]]:
        now = self._clock()
        made, found = self._latest
        # However many people watch, the sheets are fetched only once.
        if not made <= now < made + FRESH_SECONDS:
            found = self._put_together(now)
            self._latest = now, found
        return found

    def _put_together(self, now: float) -> list[dict[str, Any]]:
        sheets = self._sheets()
        leaders: dict[str, list[Told]] = {}
        for told in sheets:
            if told["kind"] == "run":
                leaders.setdefault(told["about"]["cycle"], []).append(told)
        rest = [told for told in sheets if told["kind"] != "run"]
        unreadable = self._unreadable
        runs = [{**_run(led, rest, now), "unreadable": unreadable} for led in leaders.values()]
        return sorted(runs, key=lambda run: -run["began"])


_PARTS = {"kind", "name", "about", "started", "moved", "seen", "ended", "problem", "done"}
_PARTS |= {"planned", "points", "answers", "lessons", "notes", "things"}


def _read(text: str) -> Told | None:
    try:
        # Python writes NaN, which a browser cannot read.
        told = json.loads(text, parse_constant=lambda _: None)
    except ValueError:
        return None
    if not isinstance(told, dict) or not told.keys() >= _PARTS:
        return None
    return None if told["kind"] == "run" and "cycle" not in told["about"] else told


def _run(led: list[Told], rest: Iterable[Told], now: float) -> dict[str, Any]:
    """led are the sheets of everyone who led this cycle, one after the other."""
    first, last = led[0], led[-1]
    things = _merged(led)
    asked = things.get("job", {})
    until = last["ended"] or now
    jobs = []
    for told in rest:
        # A model that serves live work belongs to no job, so the time has to tell.
        last_sign = told["ended"] or told["seen"]
        beside = told["kind"] == "serving" and told["started"] <= until
        beside = beside and last_sign >= first["started"]
        mine = told["name"] in asked and first["started"] - 1 <= told["started"] <= until + 1
        if beside or mine:
            about = {k: v for k, v in asked.get(told["name"], {}).items() if k not in _TIMES}
            # Of one that began before this run or outlives it, only the time of this run counts.
            within = (first["started"], until) if beside else (told["started"], last_sign)
            jobs.append({**_job(told, within), **about, **_state(told, now)})
    waiting = {name for name, one in asked.items() if one["state"] == "running"}
    begun = {job["name"] for job in jobs if job["state"] == "running"}
    end = things.get("cycle", {}).get("end", {})
    return {
        "cycle": first["about"]["cycle"],
        "name": first["name"],
        "trigger": first["about"].get("trigger"),
        "base": first["about"].get("base"),
        "limit": first["about"].get("limit"),
        "marks": first["about"].get("marks", {}),
        "journal": first["about"].get("journal"),
        "began": first["started"],
        **_state(last, now),
        "ending": end.get("ending"),
        "reason": end.get("reason"),
        "stage": next((n for n, s in things.get("step", {}).items() if s["ended"] is None), None),
        "dollars": sum(job["dollars"] for job in jobs),
        # Nobody knows how long a machine went on that no longer says anything.
        "at_least": any(job["state"] == "silent" for job in jobs),
        "stages": _listed(things.get("step", {})),
        "trials": _listed(things.get("trial", {})),
        "releases": _listed(things.get("release", {})),
        # Asked for, but no machine has begun.
        "waiting": sorted(waiting - begun),
        "now": now,
        "jobs": jobs,
        "notes": [note for told in led for note in told["notes"]],
        "problems": [job["problem"] for job in jobs if job["problem"]],
    }


_TIMES = ("began", "ended", "state", "problem")


def _merged(led: list[Told]) -> dict[str, dict[str, dict[str, Any]]]:
    found: dict[str, dict[str, dict[str, Any]]] = {}
    for told in led:
        for sort, things in told["things"].items():
            kept = found.setdefault(sort, {})
            for name, facts in things.items():
                earlier = kept.get(name)
                if earlier is not None and facts.get("kept"):
                    # Only remembered by the one that carried on.
                    continue
                began = earlier["began"] if earlier else facts["began"]
                kept[name] = {**(earlier or {}), **facts, "began": began}
                if earlier and "course" in facts:
                    kept[name]["course"] = [*earlier.get("course", ()), *facts["course"]]
    return found


def _listed(things: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        ({"name": name, **facts} for name, facts in things.items()), key=lambda one: one["began"]
    )


def _state(told: Told, now: float) -> dict[str, Any]:
    if told["ended"] is not None:
        state = "failed" if told["problem"] else "done"
    else:
        state = "silent" if now - told["seen"] > SILENT_SECONDS else "running"
    return {
        "state": state,
        "ended": told["ended"],
        "problem": told["problem"],
        "seen": told["seen"],
        # Alive is not the same as getting anywhere.
        "moved": told["moved"],
    }


def _job(told: Told, within: tuple[float, float]) -> dict[str, Any]:
    began = max(told["started"], within[0])
    seconds = max(0.0, min(told["ended"] or told["seen"], within[1]) - began)
    done, planned = told["done"], told["planned"]
    about = told["about"]
    return {
        "name": told["name"],
        "kind": told["name"].split("/")[0] if told["kind"] == "job" else told["kind"],
        "began": began,
        "seconds": seconds,
        # Zero on a computer of one's own.
        "dollars": seconds / 3600 * about.get("dollars_an_hour", 0.0),
        "done": done,
        "planned": planned,
        "about": about,
        "points": [{"step": int(n), **p} for n, p in sorted(_steps(told), key=lambda x: x[0])],
        "answers": told["answers"],
        "lessons": told["lessons"],
    }


def _steps(told: Told) -> list[tuple[int, dict[str, float]]]:
    return [(int(step), numbers) for step, numbers in told["points"].items()]
