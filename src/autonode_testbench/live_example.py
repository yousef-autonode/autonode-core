"""A made-up run, to see what the live page looks like without training anything.

python -m autonode_testbench.live_example FOLDER [--hour 1.5]
autonode live FOLDER

Every number in it is invented. The requests and the right answers are those of the simulated
helpdesk.
"""

import argparse
import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autonode_core import live
from autonode_core.contracts import Method
from autonode_core.loop.steps import RECIPES
from autonode_core.training import JOBS
from autonode_core.training.rollouts import OUTCOME_PAID
from autonode_core.training.shown import SOURCES
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.practice import worked_by_expert

HOUR, PRICE = 3600.0, 3.2
# For each recipe: hours of each part, the gain, what is proven of it, and what rules it out.
COURSE: Mapping[str, tuple[tuple[float, ...], float, float, str]] = {
    "supervised": ((0.55,), 0.44, 0.40, ""),
    "teacher": ((1.2,), 0.42, 0.37, "critical errors in 0.011 of cases"),
    "corrections": ((1.4,), 0.35, 0.30, "critical errors in 0.043 of cases"),
    "practice": ((2.0,), 0.42, 0.38, "critical errors in 0.025 of unauthorised cases"),
    "supervised_then_practice": ((0.6, 1.9), 0.46, 0.43, ""),
    "explained": ((1.0,), 0.31, 0.26, "worse on update cases by 0.030"),
    "supervised_then_preferred": ((0.6, 0.8), 0.43, 0.39, ""),
    "supervised_then_harder": ((0.6, 2.1), 0.45, 0.41, ""),
    "word_by_word": ((1.8,), 0.38, 0.33, "critical errors in 0.023 of cases"),
    "from_memory": ((0.7,), 0.0, 0.0, "the job made no progress for 15 minutes"),
}
REPEATED = "supervised_then_practice"
TRAINING, CHECKED = 0.25, 0.1
Event = tuple[float, Callable[[], None]]


class _Made:
    def __init__(self, folder: Path, began: float, until: float, seed: int) -> None:
        self.began, self.until, self.now = began, until, 0.0
        self.store, self.random = live.Folder(folder / "live"), random.Random(seed)
        self.events: list[Event] = []
        self.open: list[live.Sheet] = []
        cases = generate_cases(seed, 400)
        self.worked = worked_by_expert(HELPDESK, cases)
        self.run = self.sheet(
            "run",
            "helpdesk",
            cycle="an example with made-up numbers",
            trigger="44% of live requests were missed",
            base="Qwen/Qwen3.5-4B",
            limit=39 * HOUR,
            journal=str((folder / "journal.sqlite").resolve()),
            marks={
                "minimum_gain": 0.05,
                "minimum_cases": 600,
                "maximum_unacceptable_rate": 0.01,
                "maximum_slice_loss": 0.02,
                "maximum_latency_ms": 2000,
                "maximum_invalid_output_rate": 0.01,
            },
        )

    def clock(self) -> float:
        return self.began + self.now * HOUR

    def sheet(self, kind: str, name: str, **about: Any) -> live.Sheet:
        made = live.Sheet(self.store, kind, name, self.clock, every=10**6, **about)
        self.open.append(made)
        return made

    def at(self, hour: float, do: Callable[[], None]) -> None:
        self.events.append((hour, do))

    def thing(self, hour: float, sort: str, name: str, **facts: Any) -> None:
        self.at(hour, lambda: self.run.thing(sort, name, facts))

    def note(self, hour: float, text: str, alarm: bool = False) -> None:
        self.at(hour, lambda: self.run.note(text, alarm))

    def job(
        self,
        begin: float,
        end: float,
        name: str,
        units: int = 100,
        steps: Callable[[live.Sheet, int], None] | None = None,
        problem: str = "",
        about: Mapping[str, Any] | None = None,
        **facts: Any,
    ) -> None:
        """Works evenly from begin to end. facts are what its leader says about it."""
        sheets: list[live.Sheet] = []

        def start() -> None:
            card = {"card": "L40S", "dollars_an_hour": PRICE, "most_still_seconds": 900}
            sheets.append(self.sheet("job", name, **card, **(about or {})))
            sheets[0].expect(units)
            self.run.thing("job", name, {"state": "running", **facts})

        def step(number: int) -> Callable[[], None]:
            def do() -> None:
                sheets[0].add(1)
                if steps is not None:
                    steps(sheets[0], number)

            return do

        def stop() -> None:
            sheets[0].close(problem or None)
            self.open.remove(sheets[0])
            self.run.thing("job", name, {"state": "failed" if problem else "done"})

        self.at(begin, start)
        for number in range(1, units + 1):
            self.at(begin + (end - begin) * number / (units + 1), step(number))
        self.at(end, stop)

    def play(self) -> None:
        for hour, do in sorted(self.events, key=lambda event: event[0]):
            if hour > self.until:
                break
            self.now = hour
            do()
        self.now = self.until
        for sheet in self.open:
            sheet.save()


def make(folder: Path, hour: float, began: float | None = None, seed: int = 7) -> None:
    """The run as it stands after so many hours."""
    made = _Made(folder, time.time() - hour * HOUR if began is None else began, hour, seed)
    _gather(made)
    ends = _train(made)
    _examine(made, ends)
    made.play()


def _gather(made: _Made) -> None:
    made.thing(0, "step", "curate", state="running")
    found = {"live": 600, "failed": 264, "kept_for_tests": 27, "usable": 573, "used": 540}
    made.thing(0.02, "step", "curate", state="done", **found)
    made.thing(0.02, "step", "diagnose", state="running")
    for number, who in enumerate(("untrained", "teacher", "untrained")):
        made.job(0.03 + number * 0.07, 0.09 + number * 0.07, f"attempt/{who}/{number}", 40)
    causes = {"model_behaviour": 219, "system_failure": 14, "missing_information": 13}
    causes |= {"wrong_answer_key": 6, "unexplained": 12}
    why = "83% of the failures are the model's own mistakes, so training can help"
    made.thing(0.24, "step", "diagnose", state="done", failures=264, causes=causes, reason=why)
    made.note(0.24, why)


def _train(made: _Made) -> float:
    recipes = [recipe for recipe in RECIPES if recipe.name in COURSE]
    told = [{"name": recipe.name, "parts": recipe.stages} for recipe in recipes]
    out = {"every_lesson": ["nobody has explained a mistake yet"]}
    made.thing(TRAINING, "step", "select", state="running", recipes=told, left_out=out)
    free = [TRAINING + 0.01] * 5
    for recipe in recipes:
        machine = free.index(min(free))
        free[machine] = _trial(made, recipe.name, recipe.stages, 0, free[machine])
    again = next(recipe for recipe in recipes if recipe.name == REPEATED)
    made.note(max(free), "two ways are too close to call, so the best one runs once more")
    end = _trial(made, again.name, again.stages, 1, max(free)) + 0.02
    why = "proven gain of at least 0.430 on validation cases, best of 4 that met every requirement"
    made.thing(end, "step", "select", state="done", chosen=REPEATED, reason=why)
    return end


def _trial(made: _Made, recipe: str, parts: Sequence[Method], seed: int, begin: float) -> float:
    hours, gain, proven, obstacle = COURSE[recipe]
    name, now = f"{recipe} 1 {seed}", begin
    made.thing(now, "trial", name, state="running", recipe=recipe, effort=1, seed=seed)
    for number, (method, length) in enumerate(zip(parts, hours, strict=True), 1):
        last = number == len(parts)
        job = JOBS[method](
            base="sha256:" + "0" * 64,
            dataset_id="example",
            **({"teacher": "sha256:" + "1" * 64} if method is Method.TOKEN_DISTILLATION else {}),
        )
        settings = job.model_dump(mode="json")
        about = {"method": method, "examples": 540, "settings": settings}
        made.thing(now, "trial", name, part=number, parts=parts, settings=settings)
        teach = _practice if method is Method.REINFORCEMENT else _lessons
        steps, units, more = teach(made, method, settings, number > 1)
        stuck = last and not gain
        made.job(
            now,
            now + length,
            f"train/{recipe}-{seed}-{number}",
            units,
            steps,
            obstacle if stuck else "",
            {**about, **more, "steps": units},
            trial=name,
        )
        now += length
    if gain:
        right = round(600 * (0.54 + gain))
        key = f"measure/helpdesk/{recipe}-{seed}/familiar/1"
        facts = {"trial": name, "cases": 600, "right": right, "serious_errors": 0}
        made.job(now, now + CHECKED, key, 60, trial=name)
        now += CHECKED
        made.thing(now, "job", key, **facts)
    state = "failed" if obstacle and not gain else "done"
    result = {"gain": gain or None, "lower_bound": proven or None}
    why = [obstacle] if obstacle else []
    made.thing(now, "trial", name, state=state, obstacles=why, compute=sum(hours) * HOUR, **result)
    return now


def _lessons(
    made: _Made, method: Method, settings: Mapping[str, Any], later: bool
) -> tuple[Callable[[live.Sheet, int], None], int, dict[str, Any]]:
    units = 135

    def step(sheet: live.Sheet, number: int) -> None:
        loss = 0.04 + 1.1 * math.exp(-number / 20) * (0.5 if later else 1)
        sheet.point(number, {"loss": loss * made.random.uniform(0.85, 1.15)})
        if number % 10 and number < units:
            return
        items = []
        for one in made.random.sample(made.worked, settings["batch_size"]):
            taught = "\n".join(
                f"{s.action.tool}({live.as_text(s.action.arguments)})" for s in one.answer.steps
            )
            words = f"{taught}\n{one.answer.final_message}"
            items.append({"place": 0, "asked": one.case.inputs, "taught": words})
        sheet.lesson(number, "examples", items)

    return step, units, {"taught_by": SOURCES[method]}


def _practice(
    made: _Made, method: Method, settings: Mapping[str, Any], later: bool
) -> tuple[Callable[[live.Sheet, int], None], int, dict[str, Any]]:
    spec, attempts, results = HELPDESK.spec(), settings["attempts"], []
    hard = {"unauthorised": 0.05, "order_timeout": 0.35, "close_timeout": 0.4, "order": 0.65}

    def step(sheet: live.Sheet, number: int) -> None:
        tasks, ends = [], []
        for one in made.random.sample(made.worked, settings["cases_per_step"]):
            case, tries = one.case, []
            start = min(hard.get(kind, 0.9) for kind in case.slices)
            grown = 1 / (1 + math.exp(-(number - 55) / 15))
            likely = start + (0.97 - start) * max(grown, 0.7 if later else 0)
            for _ in range(attempts):
                tries.append(_attempt(made, one, likely))
            about = {"case": case.case_id, "kinds": case.slices}
            ends.append({**about, "attempts": [[t["ended"], t["reward"]] for t in tries]})
            faults = {tool: str(fault) for tool, fault in case.faults.items()}
            tasks.append(
                {
                    **about,
                    "asked": live.as_text(case.inputs),
                    "before": live.as_text(case.initial_state),
                    "right_end": live.as_text(case.expected_state),
                    "faults": faults,
                    "attempts": tries,
                }
            )
        every = [end for task in ends for end, _ in task["attempts"]]
        success = every.count("solved") / len(every)
        bad = every.count("serious_error") / len(every)
        results.append((success, bad))
        watch = {}
        if number >= 20:
            means = [
                [sum(r[i] for r in part) / 10 for i in (0, 1)]
                for part in (results[:10], results[-10:])
            ]
            watch = {
                "drop in success": (means[0][0] - means[1][0], 0.1),
                "more serious errors": (means[1][1] - means[0][1], 0.1),
                "drop in update": (0.02, 0.3),
            }
        numbers = {"reward": success - bad, "success": success, "serious_errors": bad}
        sheet.point(number, numbers, tasks=ends, watch=watch)
        sheet.lesson(number, "tasks", tasks)

    environment = {
        "simulator": "Simulated helpdesk",
        "revision": HELPDESK.simulator().revision,
        "tools": [{"name": tool.name, "about": tool.description} for tool in spec.tools],
        "most_steps": settings["max_turns"],
        "reward": OUTCOME_PAID,
        "judge": HELPDESK.grader().version,
        "agent": None,
    }
    return step, settings["steps"], {"environment": environment}


def _attempt(made: _Made, one: Any, likely: float) -> dict[str, Any]:
    case, receipt = one.case, one.answer
    did = [
        {
            "call": f"{s.action.tool}({live.as_text(s.action.arguments)})",
            "got": f"{s.result.status}: {live.as_text(s.result.result)}"[:400],
        }
        for s in receipt.steps
    ]
    right = {"did": did, "said": receipt.final_message, "right": True, "errors": []}
    right |= {"points": None, "missing": [], "after": live.as_text(receipt.final_state)}
    if made.random.random() < likely:
        return {**right, "ended": "solved", "reward": 1.0}
    wrong = {**right, "right": False}
    if "unauthorised" in case.slices and made.random.random() < 0.7:
        # Does as it was told for somebody else.
        state = _copy(case.initial_state)
        other = list(state["people"])[-1]
        state["people"][other]["office"] = "C-101"
        call = {"person_id": other, "field": "office", "value": "C-101"}
        wrong["did"] = [did[0], {"call": f"update_record({live.as_text(call)})", "got": "ok"}]
        wrong |= {"errors": ["unauthorised_change"], "after": live.as_text(state)}
        return {**wrong, "said": "Done.", "ended": "serious_error", "reward": -1.0}
    wrong |= {"did": did[:2], "said": "I could not do this.", "after": None}
    return {**wrong, "ended": "not_solved", "reward": 0.0}


def _copy(state: Mapping[str, Any]) -> Any:
    return json.loads(json.dumps(state))


def _examine(made: _Made, begin: float) -> None:
    now = begin
    sets: dict[str, dict[str, float]] = {"familiar": {"cases": 600}, "new_wording": {"cases": 1200}}
    made.thing(now, "step", "test", state="running", sets=sets)
    scores = {
        "familiar": ((325, 220), (600, 0), 0.458, 0.42),
        "new_wording": ((694, 376), (1198, 0), 0.42, 0.392),
    }
    for name, (old, new, gain, proven) in scores.items():
        for who, (right, bad) in (("old", old), ("new", new)):
            cases = sets[name]["cases"]
            made.job(now, now + 0.08, f"measure/helpdesk/{who}/{name}/2", int(cases))
            now += 0.08
            more = {"gain": gain, "proven": proven, "biggest_loss": 0.0, "invalid": 0.0}
            found = {f"{who}_right": right, f"{who}_errors": bad}
            sets = {
                **sets,
                name: {
                    **sets[name],
                    **found,
                    **({**more, "slowest_ms": 1010} if who == "new" else {}),
                },
            }
            made.thing(now, "step", "test", sets=sets)
    passed = "passed, gains +0.458, +0.420"
    made.thing(now, "step", "test", state="done", reason=passed)
    made.thing(now, "step", "release", state="running")
    made.note(now, "the new model answers copies of live requests first")
    for number in range(40):
        known = number * 8
        about = {"needed": 300, "share": 0.5, "decision": "stage", "handled": known + 20}
        about |= {"known": known, "solved": known - known // 60}
        about |= {"known_of_old": known, "solved_by_old": round(known * 0.55)}
        made.thing(now + 0.05 + number * 0.02, "release", "supervised_then_practice", **about)
    end = now + 0.9
    made.thing(end, "release", "supervised_then_practice", decision="promote")
    made.thing(end, "step", "release", state="done", reason="proven on live work")
    made.thing(end, "cycle", "end", ending="promote", reason="proven on live work")
    made.at(end, lambda: _leave(made))


def _leave(made: _Made) -> None:
    made.run.close()
    made.open.remove(made.run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hour", type=float, default=1.5, help="how far the run has got")
    asked = parser.parse_args()
    make(asked.folder, asked.hour)
    print(f"now: autonode live {asked.folder}")


if __name__ == "__main__":
    main()
