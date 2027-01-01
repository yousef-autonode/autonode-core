"""The page itself, and the made-up run that shows it."""

import json
import re
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from autonode_core.live import Folder, View
from autonode_core.live.server import page
from autonode_testbench.live_example import make

PAGE = Path(str(files("autonode_core.live").joinpath("page")))


def shown(folder: Path, hour: float) -> dict[str, Any]:
    make(folder, hour)
    view = View(Folder(folder / "live"))
    [run] = view.runs()
    found = view.run(run["cycle"])
    assert found is not None
    return found


def test_the_page_brings_everything_itself_and_writes_only_text() -> None:
    found = page()
    html = found[""][1].decode()
    for name in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert name in found
    for name, (kind, data) in found.items():
        if not kind.startswith("text/") or name.endswith(".txt"):
            continue
        text = data.decode()
        assert not re.search(r"https?://|//cdn|@import", text), name
        # Anything a model wrote could otherwise run here. Nor would the browser allow it.
        assert not re.search(r"innerHTML|outerHTML|insertAdjacent|document\.write|eval\(", text)
        assert " style=" not in text and "<script>" not in text


def test_the_made_up_run_goes_through_every_stage(tmp_path: Path) -> None:
    stages = {0.01: "curate", 0.1: "diagnose", 1.5: "select", 7.35: "test", 7.9: "release"}
    for hour, stage in stages.items():
        run = shown(tmp_path / str(hour), hour)
        assert run["stage"] == stage and run["state"] == "running"
    done = shown(tmp_path / "end", 9.0)
    assert done["ending"] == "promote" and done["state"] == "done" and done["dollars"] > 50


LOOK = """
import * as data from "%s";
import { readFileSync } from "node:fs";
const run = JSON.parse(readFileSync(0, "utf8"));
const at = (hours) => data.asOf(run, run.began + hours * 3600);
const told = (way) => [way.name, data.result(way)];
const ways = (then) => Object.fromEntries(data.ways(then).map(told));
const then = at(1.5);
const job = data.liveliest(data.ways(then)).job;
const task = { before: '{"a": {"b": 1, "c": 2}}', right_end: '{"a": {"b": 3, "c": 2}}' };
console.log(JSON.stringify({
  early: [data.shownStage(at(0.01)), data.stageOf(at(0.01), "curate").live ?? null],
  stage: data.shownStage(then), ending: then.ending, dollars: then.dollars,
  then: ways(then), now: ways(run), practice: data.practice(job), steps: job.points.length,
  diary: data.diary(then).map((one) => one.text),
  records: data.records(task, { after: null }),
  long: data.records({ ...task, before: '{"a": ...' }, { after: null }),
  readable: [data.readable('{"id": 1, "message": "<b>hi</b>"}'), data.readable("plain")],
  plain: data.plain("critical errors in 0.011 of close_timeout cases"),
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_any_earlier_moment_shows_only_what_was_known_then(tmp_path: Path) -> None:
    whole, early = shown(tmp_path / "whole", 9.0), shown(tmp_path / "early", 1.5)
    code = LOOK % (PAGE / "data.js").as_uri()
    command = ["node", "--input-type=module", "-e", code]
    said = subprocess.run(command, input=json.dumps(whole), capture_output=True, text=True)
    assert said.returncode == 0, said.stderr
    found = json.loads(said.stdout)
    assert found["early"] == ["curate", None]
    assert found["stage"] == "select" and found["ending"] is None
    # As it was told at the time.
    assert found["dollars"] == pytest.approx(early["dollars"], rel=0.01)
    assert found["then"]["supervised"] == "44 points better, at least 40"
    assert found["then"]["supervised_then_harder"] == "Waiting"
    assert "Chosen" not in "".join(found["then"].values())
    assert found["now"]["supervised_then_practice"].startswith("Chosen")
    assert found["now"]["teacher"] == "Ruled out: serious errors in 1.1% of cases"
    assert not any("Exam" in text for text in found["diary"])
    practice = found["practice"]
    assert len(practice["steps"]) == found["steps"] and practice["planned"] == 150
    assert all(sum(step["count"].values()) == step["of"] == 32 for step in practice["steps"])
    assert all(len(curve["shares"]) == found["steps"] for curve in practice["curves"])
    [moved] = found["records"]["moved"]
    assert (moved["was"], moved["is"], moved["should"], moved["wrong"]) == ("1", "1", "3", True)
    assert found["records"]["same"] == 1 and found["long"] is None
    assert found["readable"] == ["<b>hi</b>", "plain"]
    assert found["plain"] == "Serious errors in 1.1% of close timeout cases"
