"""What people can see of a run while it goes on."""

import json
import threading
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonode_core import live, progress
from autonode_core.errors import ContractError
from autonode_core.live import Folder, Sheet, View, Watching


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def sheet(place: Path, clock: Clock, kind: str, name: str, **about: Any) -> Sheet:
    return Sheet(Folder(place), kind, name, clock, every=0.01, **about)


def test_a_run_shows_its_stages_trials_jobs_and_what_they_cost(tmp_path: Path) -> None:
    clock = Clock()
    led = sheet(tmp_path, clock, "run", "desk", cycle="c1", trigger="too many failures", limit=9)
    led.thing("step", "select", {"state": "running"})
    led.thing("trial", "practice 1 0", {"state": "running", "recipe": "practice"})
    for name in ("train/a", "train/b"):
        led.thing("job", name, {"state": "running", "trial": "practice 1 0"})
    job = sheet(tmp_path, clock, "job", "train/a", dollars_an_hour=3.6)
    job.expect(10)
    job.add(4)
    job.point(1, {"loss": 0.5, "odd": float("nan")})
    job.point(1, {"reward": 0.25}, watch={"drop in success": (0.0, 0.1)})
    clock.now += 100
    job.close()
    led.close()

    view = View(Folder(tmp_path), clock)
    [short] = view.runs()
    assert short["cycle"] == "c1" and short["stage"] == "select" and "jobs" not in short
    run = view.run("c1")
    assert run is not None and view.run("c2") is None
    assert run["waiting"] == ["train/a", "train/b"] or run["waiting"] == ["train/b"]
    [shown] = run["jobs"]
    assert (shown["done"], shown["planned"], shown["trial"]) == (4, 10, "practice 1 0")
    assert shown["points"] == [
        {
            "step": 1,
            "at": 1000,
            "loss": 0.5,
            "reward": 0.25,
            "watch": {"drop in success": [0.0, 0.1]},
        }
    ]
    assert shown["state"] == "done" and run["dollars"] == pytest.approx(0.1)


def test_a_job_done_twice_is_paid_twice(tmp_path: Path) -> None:
    clock = Clock()
    led = sheet(tmp_path, clock, "run", "desk", cycle="c1")
    led.thing("job", "train/a", {"state": "running"})
    for problem in ("the machine was lost", None):
        job = sheet(tmp_path, clock, "job", "train/a", dollars_an_hour=3600)
        clock.now += 1
        job.close(problem)
    other = sheet(tmp_path, clock, "job", "train/of-another-run", dollars_an_hour=3600)
    other.close()
    serving = sheet(tmp_path, clock, "serving", "model", dollars_an_hour=3600)
    clock.now += 1
    serving.close()
    led.close()
    run = View(Folder(tmp_path), clock).run("c1")
    assert run is not None and run["dollars"] == 3
    assert [job["state"] for job in run["jobs"]] == ["failed", "done", "done"]
    assert run["problems"] == ["the machine was lost"]


def test_a_dead_machine_and_one_that_stands_still_look_different(tmp_path: Path) -> None:
    clock = Clock()
    led = sheet(tmp_path, clock, "run", "desk", cycle="c1")
    led.close()
    [file] = Folder(tmp_path).names()
    told = json.loads(Folder(tmp_path).read(file) or "")
    clock.now += 500
    for seen, state in ((1000.0, "silent"), (1499.0, "running")):
        Folder(tmp_path).write(file, json.dumps({**told, "ended": None, "seen": seen}))
        [run] = View(Folder(tmp_path), clock).runs()
        assert run["state"] == state and run["moved"] == 1000


def test_another_machine_carries_on_and_it_stays_one_run(tmp_path: Path) -> None:
    clock = Clock()
    first = sheet(tmp_path, clock, "run", "desk", cycle="c1")
    first.thing("step", "curate", {"state": "done", "live": 50})
    first.thing("step", "select", {"state": "running"})
    clock.now += 10
    first.close("OutOfTime: ")
    second = sheet(tmp_path, clock, "run", "desk", cycle="c1")
    clock.now += 10
    second.thing("step", "curate", {"state": "done", "kept": True})
    second.thing("step", "select", {"state": "done"})
    second.thing("cycle", "end", {"ending": "promote", "reason": "better"})
    second.close()
    run = View(Folder(tmp_path), clock).run("c1")
    assert run is not None and run["began"] == 1000 and run["ending"] == "promote"
    curate, select = run["stages"]
    assert curate["live"] == 50 and curate["ended"] == 1000
    assert (select["began"], select["ended"]) == (1000, 1020)


def test_a_broken_store_never_disturbs_the_work(tmp_path: Path) -> None:
    class Broken(Folder):
        def write(self, name: str, text: str) -> None:
            raise OSError("no space left")

    with live.leading(Broken(tmp_path), "desk", cycle="c1"), live.working("train/a"):
        progress.expect(2)
        progress.add()
        live.note("hello")
    # Nobody listens, and that is fine too.
    progress.add()
    live.note("hello")
    live.point(1, {"loss": 1})


def test_a_failure_is_shown_and_passed_on(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="broke"):
        with live.leading(Folder(tmp_path), "desk", cycle="c1"):
            with live.working("train/a"):
                raise ValueError("it broke")
    [run] = View(Folder(tmp_path)).runs()
    assert run["state"] == "failed" and run["problem"] == "ValueError: it broke"


def test_long_runs_keep_their_whole_course_and_long_texts_are_cut(tmp_path: Path) -> None:
    clock = Clock()
    job = sheet(tmp_path, clock, "job", "train/a")
    for step in range(5000):
        job.point(step, {"loss": 1})
    step = SimpleNamespace(
        action=SimpleNamespace(tool="look", arguments={"id": 1}),
        result=SimpleNamespace(status="ok", result={"name": "x" * 9000}),
    )
    score = SimpleNamespace(success=True, errors=("leak",), points=None, findings=())
    job.close()
    with live.leading(Folder(tmp_path), "desk", cycle="c1"), live.working("attempt/b"):
        for _ in range(100):
            receipt = SimpleNamespace(steps=(step,), final_message="y" * 9000)
            live.answer({"message": "hi"}, receipt, score, step=3)
    told = [json.loads(Folder(tmp_path).read(n) or "") for n in Folder(tmp_path).names()]
    trained = next(one for one in told if one["name"] == "train/a")
    assert len(trained["points"]) <= 2000
    assert {"0", "4999"} <= set(trained["points"]) and len(json.dumps(trained)) < 200_000
    tried = next(one for one in told if one["name"] == "attempt/b")["answers"]
    assert (
        len(tried) == 24 and len(tried[0]["said"]) < 2100 and len(tried[0]["did"][0]["got"]) < 500
    )
    assert tried[0]["right"] is False and tried[0]["asked"] == '{"message": "hi"}'


def asked(server: Watching, path: str, cookie: str = "", method: str = "GET") -> Any:
    line = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    line.request(method, path, headers={"Cookie": cookie} if cookie else {})
    reply = line.getresponse()
    return reply.status, dict(reply.getheaders()), reply.read()


def test_only_someone_with_the_code_sees_anything(tmp_path: Path) -> None:
    with live.leading(Folder(tmp_path), "desk", cycle="c1"):
        live.note("<script>alert(1)</script>", alarm=True)
    server = Watching(
        ("127.0.0.1", 0), View(Folder(tmp_path)), {"": ("text/html", b"<p>the page</p>")}
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for path in ("/", "/runs", "/runs/c1", "/?code=wrong", "/nothing"):
            status, _, said = asked(server, path)
            assert status == 403 and b"c1" not in said and b"page" not in said
        status, headers, _ = asked(server, f"/?code={server.code}")
        cookie = headers["Set-Cookie"]
        assert status == 303 and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        cookie = cookie.split(";")[0]
        assert asked(server, "/", cookie)[2] == b"<p>the page</p>"
        status, headers, said = asked(server, "/runs/c1", cookie)
        assert json.loads(said)["notes"][0]["text"] == "<script>alert(1)</script>"
        assert headers["Content-Type"] == "application/json"
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert asked(server, "/runs/c2", cookie)[0] == 404
        assert asked(server, "/runs", cookie, "POST")[0] == 501
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ContractError, match="HTTPS"):
        Watching(("0.0.0.0", 0), View(Folder(tmp_path)))
